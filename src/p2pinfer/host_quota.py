"""Quotas de l'hôte : CPU, RAM, VRAM et arrêt local en quatre étapes (CDC §5.3, §5.4, §5.5).

Un quota n'existe que si son application et ses limites sont documentées (§5.5) : la table
:func:`capabilities` les décrit par OS, ``docs/quotas.md`` les détaille. Aucun repli silencieux
(§0.4) : un quota demandé mais non applicable sur l'OS courant lève ``E_UNSUPPORTED``.

* **Windows** : Job Object (ctypes, sans dépendance). Plafond de mémoire engagée du job
  (``JOB_OBJECT_LIMIT_JOB_MEMORY``), plafond CPU dur (``JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP``)
  complété d'une affinité du job sur ``ceil(% × cœurs)`` processeurs logiques (voir
  :func:`windows_cpu_affinity`), ``KILL_ON_JOB_CLOSE``. Le processus est créé suspendu, rattaché au job puis repris : aucun
  code ne s'exécute hors du job.
* **Linux** : sous-cgroup v2 d'un cgroup délégué (``systemd-run --user --scope -p Delegate=yes``).
  ``memory.max``, ``memory.swap.max = 0``, ``memory.oom.group = 1``, ``cpu.max`` ; le PID est
  placé dans le cgroup avant ``exec`` ; arrêt par ``cgroup.kill``.
* **VRAM** : pas de quota matériel par processus sur GPU grand public. :class:`VramGuard` borne
  les admissions (baux, ``host_budget`` avec réserve d'affichage), peut borner l'allocateur
  PyTorch, sonde la pression toutes les secondes et refuse les nouveaux travaux sous pression.
  Les paramètres TDR de l'hôte ne sont jamais lus ni modifiés (§5.5).

Ce module n'importe ni torch ni numpy au chargement : il sert aussi sur un hôte sans GPU.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from p2pinfer.admission import Lease, LeaseState, ResourceBudget
from p2pinfer.errors import AdmissionError, ErrorCode, P2PError
from p2pinfer.memory import MAX_BYTES, MIB, display_reserve, host_budget

MIN_RAM_BYTES = 16 * MIB          # en dessous, un interpréteur Python ne démarre pas
MIN_VRAM_BYTES = MIB
CPU_PERCENT_MIN = 0.01            # granularité Windows : 1/100 de %
CPU_PERCENT_MAX = 100.0
CGROUP_CPU_PERIOD_US = 100_000
CGROUP_CPU_MIN_QUOTA_US = 1_000   # minimum noyau de cpu.max
DEFAULT_PROBE_PERIOD_S = 1.0      # télémétrie à 1 s (§5.4)
DEFAULT_HYSTERESIS_BYTES = 256 * MIB
# Contexte CUDA + workspace cuBLAS imputés au commit du job sous WDDM : 0,58 Go mesurés pour un
# contexte nu (bench/results/t046_quotas_windows11_rtx5090.json), arrondis avec marge à 1 Gio.
CUDA_CONTEXT_MARGIN_BYTES = 1024 * MIB

SUPPORTED_PLATFORMS = ("windows", "linux")


def _err(code: ErrorCode, msg: str) -> AdmissionError:
    return AdmissionError(code, msg)


def current_platform() -> str:
    """``windows``, ``linux``, ``darwin`` ou le nom brut de ``sys.platform``."""
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    return sys.platform


# ---------------------------------------------------------------------------------------------
# Spécification des quotas
# ---------------------------------------------------------------------------------------------


def _opt_bytes(name: str, value: object, lo: int) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise _err(ErrorCode.E_MALFORMED, f"{name} doit être un entier d'octets")
    if not lo <= value <= MAX_BYTES:
        raise _err(ErrorCode.E_LIMIT, f"{name}={value} hors de [{lo}, {MAX_BYTES}]")
    return value


def _opt_percent(value: object) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _err(ErrorCode.E_MALFORMED, "cpu_percent doit être numérique")
    if isinstance(value, float) and not math.isfinite(value):
        raise _err(ErrorCode.E_MALFORMED, "cpu_percent non fini")
    if not CPU_PERCENT_MIN <= value <= CPU_PERCENT_MAX:
        raise _err(ErrorCode.E_LIMIT, f"cpu_percent={value} hors de [{CPU_PERCENT_MIN}, {CPU_PERCENT_MAX}]")
    return float(value)


@dataclass(frozen=True)
class QuotaSpec:
    """Quotas d'un worker. ``None`` : pas de plafond pour cette ressource.

    ``cpu_percent`` : part de la machine entière (tous cœurs logiques), dans ``[0,01 ; 100]``.
    ``ram_bytes`` : mémoire engagée (Windows) ou résidente + cache (Linux) du worker et de ses
    descendants. ``vram_bytes`` : quota VRAM logique, appliqué par :class:`VramGuard`.
    """

    cpu_percent: Optional[float] = None
    ram_bytes: Optional[int] = None
    vram_bytes: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "cpu_percent", _opt_percent(self.cpu_percent))
        object.__setattr__(self, "ram_bytes", _opt_bytes("ram_bytes", self.ram_bytes, MIN_RAM_BYTES))
        object.__setattr__(self, "vram_bytes", _opt_bytes("vram_bytes", self.vram_bytes, MIN_VRAM_BYTES))

    @property
    def os_limits(self) -> bool:
        """Vrai si un plafond appliqué par l'OS (CPU ou RAM) est demandé."""
        return self.cpu_percent is not None or self.ram_bytes is not None

    def to_dict(self) -> dict[str, Any]:
        return {"cpu_percent": self.cpu_percent, "ram_bytes": self.ram_bytes,
                "vram_bytes": self.vram_bytes}


def windows_cpu_rate(cpu_percent: float) -> int:
    """``CpuRate`` d'un Job Object : centièmes de % de la machine entière, dans [1, 10000]."""
    pct = _opt_percent(cpu_percent)
    assert pct is not None
    return max(1, min(10_000, round(pct * 100)))


WINDOWS_AFFINITY_MAX_CORES = 64  # un masque d'affinité de job ne couvre qu'un groupe de processeurs


def windows_cpu_affinity(cpu_percent: float, logical_cores: int,
                         core_masks: Sequence[int] = ()) -> Optional[int]:
    """Masque d'affinité du job pour un plafond CPU Windows, ou ``None`` si inutile.

    Le plafond dur seul (``CPU_RATE_CONTROL_HARD_CAP``) alterne des phases à 100 % et des phases
    bloquées d'environ 0,3 s chacune (mesuré, voir ``docs/quotas.md``) : sur une fenêtre de 2 s,
    la part dépasse le plafond de plusieurs points. Restreindre le job à ``k = ceil(% × cœurs / 100)``
    processeurs logiques borne la part instantanée à ``k / cœurs`` ; le plafond dur reste actif pour
    la fraction au-dessus. ``None`` quand ``k`` couvre tous les cœurs. ``core_masks`` (un masque par
    cœur physique) sert à prendre un processeur logique par cœur avant les jumeaux SMT, en partant
    des cœurs les plus hauts (le processeur 0 reçoit davantage d'interruptions) ; une topologie
    absente ou incohérente revient à un processeur par cœur. Au-delà de 64 processeurs logiques
    (plusieurs groupes), refus explicite ``E_UNSUPPORTED`` : l'appelant ne doit pas confondre ce cas
    avec « affinité inutile ».
    """
    pct = _opt_percent(cpu_percent)
    assert pct is not None
    if isinstance(logical_cores, bool) or not isinstance(logical_cores, int) or logical_cores < 1:
        raise _err(ErrorCode.E_LIMIT, "nombre de cœurs logiques invalide")
    k = max(1, math.ceil(round(pct * logical_cores / 100, 9)))
    if k >= logical_cores:
        return None
    if logical_cores > WINDOWS_AFFINITY_MAX_CORES:
        raise _err(ErrorCode.E_UNSUPPORTED, f"affinité de job limitée à {WINDOWS_AFFINITY_MAX_CORES} "
                                            f"processeurs logiques ({logical_cores} présents)")
    full = (1 << logical_cores) - 1
    masks = [m for m in core_masks if isinstance(m, int) and not isinstance(m, bool) and m > 0]
    union, disjoint = 0, True
    for m in masks:
        disjoint &= not (union & m)
        union |= m
    if not masks or not disjoint or union != full:
        masks = [1 << i for i in range(logical_cores)]
    cores = [[b for b in range(logical_cores) if m >> b & 1] for m in sorted(masks, key=lambda m: -m)]
    picked: list[int] = []
    depth = 0
    while len(picked) < k:
        picked += [bits[depth] for bits in cores if depth < len(bits)][:k - len(picked)]
        depth += 1
    return sum(1 << b for b in picked)


def cgroup_cpu_max(cpu_percent: float, logical_cores: int,
                   period_us: int = CGROUP_CPU_PERIOD_US) -> str:
    """Valeur de ``cpu.max`` (``quota période``) pour une part de la machine entière."""
    pct = _opt_percent(cpu_percent)
    assert pct is not None
    if isinstance(logical_cores, bool) or not isinstance(logical_cores, int) or not 1 <= logical_cores <= 65536:
        raise _err(ErrorCode.E_LIMIT, "nombre de cœurs logiques invalide")
    if not 1_000 <= period_us <= 1_000_000:
        raise _err(ErrorCode.E_LIMIT, "période cpu.max hors de [1 ms, 1 s]")
    quota = math.ceil(pct / 100 * logical_cores * period_us)
    if quota < CGROUP_CPU_MIN_QUOTA_US:
        # Jamais de relèvement au minimum noyau (plafond plus lâche que demandé, §0.4) : on allonge
        # la période pour garder le ratio, sinon refus explicite.
        period_us = 1_000_000
        quota = math.ceil(pct / 100 * logical_cores * period_us)
        if quota < CGROUP_CPU_MIN_QUOTA_US:
            raise _err(ErrorCode.E_LIMIT, "plafond CPU inférieur au minimum exprimable par cpu.max "
                                          "(1 ms par seconde)")
    return f"{quota} {period_us}"


# ---------------------------------------------------------------------------------------------
# Capacités documentées (§5.5)
# ---------------------------------------------------------------------------------------------

_CAPS: dict[str, dict[str, dict[str, Any]]] = {
    "windows": {
        "cpu": {"enforced": True, "mechanism": "job_object_cpu_rate_hard_cap+affinity",
                "limit": "Contrôle par job, pas de garantie de latence. Le plafond dur seul alterne des "
                         "phases à 100 % et bloquées (≈ 0,3 s) ; l'affinité du job sur ceil(% × cœurs) "
                         "processeurs logiques borne la part instantanée à k / cœurs (dépassement "
                         "< 100 / cœurs points). Plus de 64 processeurs logiques : E_UNSUPPORTED."},
        "ram": {"enforced": True, "mechanism": "job_object_job_memory",
                "limit": "Plafonne la mémoire engagée (commit) du job : l'allocation échoue "
                         "(MemoryError) au lieu d'un arrêt ; sous WDDM la VRAM allouée par le processus "
                         "est imputée 1:1 au commit du job (plus ≈ 0,5 Gio de contexte CUDA) : "
                         "ram_bytes doit couvrir RAM + VRAM + contexte."},
        "vram": {"enforced": "logical", "mechanism": "admission_leases+allocator_fraction+probe",
                 "limit": "Pas de quota matériel par processus ; contexte CUDA et workspace cuBLAS "
                          "hors borne de l'allocateur ; sous WDDM la VRAM par PID peut être [N/A]."},
        "stop": {"enforced": True, "mechanism": "drain+terminate_job_object",
                 "limit": "Aucune durée de libération garantie (§5.3) ; KILL_ON_JOB_CLOSE si le parent meurt."},
    },
    "linux": {
        "cpu": {"enforced": True, "mechanism": "cgroup2_cpu.max",
                "limit": "Contrôle par cgroup, pas de garantie de latence ; exige un cgroup délégué "
                         "avec le contrôleur cpu (systemd-run --user --scope -p Delegate=yes)."},
        "ram": {"enforced": True, "mechanism": "cgroup2_memory.max+swap.max=0+oom.group",
                "limit": "Le worker est tué en premier (OOM du cgroup) ; memory.high non utilisé ; "
                         "le cache de pages du cgroup est compté."},
        "vram": {"enforced": "logical", "mechanism": "admission_leases+allocator_fraction+probe",
                 "limit": "Pas de quota matériel par processus ; contexte CUDA et workspace cuBLAS "
                          "hors borne de l'allocateur."},
        "stop": {"enforced": True, "mechanism": "drain+cgroup.kill",
                 "limit": "Aucune durée de libération garantie (§5.3)."},
    },
    "darwin": {
        "cpu": {"enforced": False, "mechanism": None, "limit": "Non pris en charge (hors périmètre CUDA)."},
        "ram": {"enforced": False, "mechanism": None, "limit": "Non pris en charge."},
        "vram": {"enforced": False, "mechanism": None, "limit": "Non pris en charge (pas de CUDA)."},
        "stop": {"enforced": True, "mechanism": "drain+terminate_process",
                 "limit": "Sans job ni cgroup, les descendants du worker ne sont pas garantis arrêtés."},
    },
}


def capabilities(platform: Optional[str] = None) -> dict[str, dict[str, Any]]:
    """Mécanisme et limite connue par ressource pour un OS (§5.5) ; copie indépendante."""
    plat = platform or current_platform()
    caps = _CAPS.get(plat)
    if caps is None:
        return {r: {"enforced": False, "mechanism": None, "limit": f"OS {plat!r} non pris en charge"}
                for r in ("cpu", "ram", "vram", "stop")}
    return {r: dict(v) for r, v in caps.items()}


def check_ram_covers_vram(quota: QuotaSpec, host_ram_bytes: int, platform: Optional[str] = None,
                          context_margin_bytes: int = CUDA_CONTEXT_MARGIN_BYTES) -> Optional[int]:
    """Windows (WDDM) : la VRAM du processus est imputée 1:1 au commit du Job Object (mesuré,
    ``docs/quotas.md``). Un plafond RAM qui ne couvre pas RAM hôte + arène VRAM + contexte CUDA
    ferait échouer le worker en cours de chargement : refus explicite (``E_LIMIT``) avant lancement.

    Renvoie le plancher exigé, ou ``None`` si la règle ne s'applique pas (pas de VRAM ou de RAM
    plafonnées, ou OS où la VRAM n'est pas imputée au plafond RAM).
    """
    host = _opt_bytes("host_ram_bytes", host_ram_bytes, 0)
    margin = _opt_bytes("context_margin_bytes", context_margin_bytes, 0)
    assert host is not None and margin is not None
    if quota.vram_bytes is None or quota.ram_bytes is None:
        return None
    if (platform or current_platform()) != "windows":
        return None
    need = host + quota.vram_bytes + margin
    if quota.ram_bytes < need:
        raise _err(ErrorCode.E_LIMIT,
                   f"ram_bytes={quota.ram_bytes} < RAM hôte {host} + VRAM {quota.vram_bytes} + contexte CUDA "
                   f"{margin} = {need} (sous WDDM la VRAM est imputée au plafond RAM du job)")
    return need


def check_supported(quota: QuotaSpec, platform: Optional[str] = None) -> None:
    """Lève ``E_UNSUPPORTED`` si un plafond demandé n'est pas applicable sur l'OS (§0.4)."""
    caps = capabilities(platform)
    for res, value in (("cpu", quota.cpu_percent), ("ram", quota.ram_bytes)):
        if value is not None and caps[res]["enforced"] is not True:
            raise _err(ErrorCode.E_UNSUPPORTED,
                       f"quota {res} non applicable sur {platform or current_platform()}")


# ---------------------------------------------------------------------------------------------
# Mesures et arrêt local
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class QuotaStats:
    """Mesures du conteneur (job ou cgroup). ``None`` : non mesuré par ce mécanisme."""

    cpu_time_s: float
    peak_memory_bytes: Optional[int]
    active_processes: Optional[int]
    oom_kills: Optional[int] = None
    cpu_throttled: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {"cpu_time_s": self.cpu_time_s, "peak_memory_bytes": self.peak_memory_bytes,
                "active_processes": self.active_processes, "oom_kills": self.oom_kills,
                "cpu_throttled": self.cpu_throttled}


STOP_STEPS = ("close_admissions", "cancel_compute", "release_allocations", "destroy_gpu_context")


@dataclass(frozen=True)
class StopStep:
    step: str
    ok: bool
    duration_ms: float
    error: Optional[str] = None   # code d'erreur seulement, jamais de contenu


@dataclass(frozen=True)
class StopReport:
    steps: tuple[StopStep, ...]

    @property
    def complete(self) -> bool:
        return all(s.ok for s in self.steps) and len(self.steps) == len(STOP_STEPS)

    @property
    def total_ms(self) -> float:
        return sum(s.duration_ms for s in self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {"complete": self.complete, "total_ms": self.total_ms,
                "steps": [{"step": s.step, "ok": s.ok, "duration_ms": s.duration_ms, "error": s.error}
                          for s in self.steps]}


def local_stop(hooks: Mapping[str, Optional[Callable[[], None]]],
               clock: Callable[[], int] = time.perf_counter_ns) -> StopReport:
    """Arrêt local en quatre étapes distinctes et horodatées (§5.3), toujours dans cet ordre.

    ``hooks`` associe à chaque nom de :data:`STOP_STEPS` une fonction (``None`` : étape sans
    objet, durée nulle). Une étape en échec est consignée (code d'erreur) et n'empêche pas les
    suivantes : la destruction finale a lieu même si le drainage a échoué. Une clé inconnue est
    refusée (``E_MALFORMED``).
    """
    unknown = set(hooks) - set(STOP_STEPS)
    if unknown:
        raise _err(ErrorCode.E_MALFORMED, f"étapes d'arrêt inconnues : {sorted(unknown)}")
    out: list[StopStep] = []
    for name in STOP_STEPS:
        fn = hooks.get(name)
        t0 = clock()
        error: Optional[str] = None
        if fn is not None:
            try:
                fn()
            except P2PError as exc:
                error = exc.code.value
            except Exception as exc:  # consigné, jamais avalé : l'étape est marquée en échec
                error = f"{ErrorCode.E_INTERNAL.value}:{type(exc).__name__}"
        out.append(StopStep(name, error is None, (clock() - t0) / 1e6, error))
    return StopReport(tuple(out))


# ---------------------------------------------------------------------------------------------
# Moteur Windows : Job Objects (ctypes)
# ---------------------------------------------------------------------------------------------

if sys.platform == "win32":  # pragma: no cover - dépend de l'OS
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class _BASIC_LIMIT(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _EXTENDED_LIMIT(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _BASIC_LIMIT), ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    class _CPU_RATE(ctypes.Structure):
        _fields_ = [("ControlFlags", wintypes.DWORD), ("CpuRate", wintypes.DWORD)]

    class _LOGICAL_PROCESSOR_INFO(ctypes.Structure):  # SYSTEM_LOGICAL_PROCESSOR_INFORMATION
        _fields_ = [("ProcessorMask", ctypes.c_size_t), ("Relationship", ctypes.c_int),
                    ("Reserved", ctypes.c_ulonglong * 2)]

    class _BASIC_ACCOUNTING(ctypes.Structure):
        _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
                    ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                    ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
                    ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD)]

    _k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _k32.SetInformationJobObject.restype = wintypes.BOOL
    _k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                               wintypes.DWORD, ctypes.c_void_p]
    _k32.QueryInformationJobObject.restype = wintypes.BOOL
    _k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _k32.AssignProcessToJobObject.restype = wintypes.BOOL
    _k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _k32.TerminateJobObject.restype = wintypes.BOOL
    _k32.GetLogicalProcessorInformation.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    _k32.GetLogicalProcessorInformation.restype = wintypes.BOOL
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.CloseHandle.restype = wintypes.BOOL
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.restype = ctypes.c_long

JOB_INFO_BASIC_ACCOUNTING = 1
JOB_INFO_EXTENDED_LIMIT = 9
JOB_INFO_CPU_RATE = 15
JOB_LIMIT_AFFINITY = 0x10
JOB_LIMIT_JOB_MEMORY = 0x200
JOB_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x400
JOB_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
CPU_RATE_ENABLE = 0x1
CPU_RATE_HARD_CAP = 0x4
CREATE_SUSPENDED = 0x4
_TICKS_PER_S = 10_000_000  # unités de 100 ns


def windows_core_masks() -> list[int]:  # pragma: no cover - Windows
    """Un masque par cœur physique (``RelationProcessorCore``) ; ``[]`` si la requête échoue."""
    need = wintypes.DWORD(0)
    _k32.GetLogicalProcessorInformation(None, ctypes.byref(need))
    if not 0 < need.value <= 1 << 20:
        return []
    n = need.value // ctypes.sizeof(_LOGICAL_PROCESSOR_INFO)
    buf = (_LOGICAL_PROCESSOR_INFO * n)()
    if not _k32.GetLogicalProcessorInformation(buf, ctypes.byref(need)):
        return []
    return [int(e.ProcessorMask) for e in buf[:need.value // ctypes.sizeof(_LOGICAL_PROCESSOR_INFO)]
            if e.Relationship == 0]


class _WindowsJob:  # pragma: no cover - exercé par les tests Windows
    cpu_affinity = True  # False : plafond dur seul (comparaison de la recette T-046 uniquement)

    def __init__(self, quota: QuotaSpec) -> None:
        self.quota = quota
        self.mechanisms = {"cpu": "job_object_cpu_rate_hard_cap", "ram": "job_object_job_memory",
                           "stop": "terminate_job_object"}
        affinity = None
        if quota.cpu_percent is not None and self.cpu_affinity:
            affinity = windows_cpu_affinity(quota.cpu_percent, os.cpu_count() or 1, windows_core_masks())
        h = _k32.CreateJobObjectW(None, None)
        if not h:
            raise _err(ErrorCode.E_INTERNAL, f"CreateJobObjectW: {ctypes.get_last_error()}")
        self.handle = h
        try:
            ext = _EXTENDED_LIMIT()
            flags = JOB_LIMIT_KILL_ON_JOB_CLOSE | JOB_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
            if quota.ram_bytes is not None:
                flags |= JOB_LIMIT_JOB_MEMORY
                ext.JobMemoryLimit = quota.ram_bytes
            if affinity is not None:
                flags |= JOB_LIMIT_AFFINITY
                ext.BasicLimitInformation.Affinity = affinity
                self.mechanisms["cpu"] = "job_object_cpu_rate_hard_cap+affinity"
            ext.BasicLimitInformation.LimitFlags = flags
            self._set(JOB_INFO_EXTENDED_LIMIT, ext)
            if quota.cpu_percent is not None:
                rate = _CPU_RATE(CPU_RATE_ENABLE | CPU_RATE_HARD_CAP, windows_cpu_rate(quota.cpu_percent))
                self._set(JOB_INFO_CPU_RATE, rate)
        except BaseException:
            _k32.CloseHandle(h)
            raise

    def _set(self, cls: int, struct: Any) -> None:
        if not _k32.SetInformationJobObject(self.handle, cls, ctypes.byref(struct), ctypes.sizeof(struct)):
            raise _err(ErrorCode.E_UNSUPPORTED,
                       f"SetInformationJobObject({cls}) refusé : {ctypes.get_last_error()}")

    def _query(self, cls: int, struct: Any) -> Any:
        if not _k32.QueryInformationJobObject(self.handle, cls, ctypes.byref(struct),
                                              ctypes.sizeof(struct), None):
            raise _err(ErrorCode.E_INTERNAL, f"QueryInformationJobObject({cls}): {ctypes.get_last_error()}")
        return struct

    def popen(self, args: Sequence[str], **kw: Any) -> subprocess.Popen:
        kw["creationflags"] = kw.get("creationflags", 0) | CREATE_SUSPENDED
        proc = subprocess.Popen(list(args), **kw)
        handle = int(proc._handle)  # type: ignore[attr-defined]
        if not _k32.AssignProcessToJobObject(self.handle, handle):
            code = ctypes.get_last_error()
            proc.kill()
            proc.wait()
            raise _err(ErrorCode.E_UNSUPPORTED, f"AssignProcessToJobObject refusé : {code}")
        if _ntdll.NtResumeProcess(handle) != 0:
            self.kill()
            raise _err(ErrorCode.E_INTERNAL, "NtResumeProcess a échoué")
        return proc

    def stats(self) -> QuotaStats:
        acc = self._query(JOB_INFO_BASIC_ACCOUNTING, _BASIC_ACCOUNTING())
        ext = self._query(JOB_INFO_EXTENDED_LIMIT, _EXTENDED_LIMIT())
        cpu = (acc.TotalUserTime + acc.TotalKernelTime) / _TICKS_PER_S
        return QuotaStats(cpu, int(ext.PeakJobMemoryUsed), int(acc.ActiveProcesses))

    def kill(self) -> None:
        if self.handle and not _k32.TerminateJobObject(self.handle, 1):
            raise _err(ErrorCode.E_INTERNAL, f"TerminateJobObject: {ctypes.get_last_error()}")

    def close(self) -> None:
        if self.handle:
            _k32.CloseHandle(self.handle)  # KILL_ON_JOB_CLOSE : plus aucun processus du job
            self.handle = None


# ---------------------------------------------------------------------------------------------
# Moteur Linux : cgroup v2 délégué
# ---------------------------------------------------------------------------------------------

CGROUP_MOUNT = Path("/sys/fs/cgroup")


def own_cgroup(proc_cgroup: str = "/proc/self/cgroup", mount: Path = CGROUP_MOUNT) -> Path:
    """Cgroup v2 du processus courant (ligne ``0::/chemin``) ; ``E_UNSUPPORTED`` sans cgroup v2."""
    try:
        text = Path(proc_cgroup).read_text()
    except OSError:
        raise _err(ErrorCode.E_UNSUPPORTED, "cgroup v2 introuvable") from None
    for line in text.splitlines():
        if line.startswith("0::"):
            rel = line[3:].strip().lstrip("/")
            if ".." in Path(rel).parts:
                raise _err(ErrorCode.E_MALFORMED, "chemin de cgroup invalide")
            return mount / rel
    raise _err(ErrorCode.E_UNSUPPORTED, "hiérarchie cgroup v2 unifiée absente")


def _read(path: Path) -> str:
    return path.read_text().strip()


def _kv(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in path.read_text().splitlines():
        k, _, v = line.partition(" ")
        if v.strip().isdigit():
            out[k] = int(v)
    return out


SUPERVISOR_CGROUP = "p2pinfer-supervisor"
DELEGATED_CONTROLLERS = ("cpu", "memory", "pids")


class _LinuxCgroup:
    """Sous-cgroup ``<racine>/p2pinfer-worker-<n>`` d'une racine déléguée.

    La racine (défaut : le cgroup courant) doit être écrivable. Si elle contient des processus,
    le processus courant est d'abord déplacé dans ``<racine>/p2pinfer-supervisor`` (règle « pas
    de processus internes » de cgroup v2), puis les contrôleurs sont activés pour les enfants.
    """

    mechanisms = {"cpu": "cgroup2_cpu.max", "ram": "cgroup2_memory.max", "stop": "cgroup.kill"}
    _seq = 0
    _seq_lock = threading.Lock()

    def __init__(self, quota: QuotaSpec, root: Optional[Path] = None,
                 logical_cores: Optional[int] = None) -> None:
        self.quota = quota
        if root is None:
            root = own_cgroup()
            if root.name == SUPERVISOR_CGROUP:  # déjà déplacé par un conteneur précédent
                root = root.parent
        self.root = Path(root)
        # part de la machine entière, comme le CpuRate Windows
        self.cores = logical_cores if logical_cores is not None else (os.cpu_count() or 1)
        need = {"memory"} if quota.ram_bytes is not None else set()
        if quota.cpu_percent is not None:
            need.add("cpu")
        need.add("pids")
        self._prepare_root(need)
        with _LinuxCgroup._seq_lock:
            _LinuxCgroup._seq += 1
            n = _LinuxCgroup._seq
        self.path = self.root / f"p2pinfer-worker-{os.getpid()}-{n}"
        try:
            self.path.mkdir()
        except OSError as exc:
            raise _err(ErrorCode.E_UNSUPPORTED, f"création du cgroup refusée ({type(exc).__name__})") from None
        try:
            if quota.ram_bytes is not None:
                self._write("memory.max", str(quota.ram_bytes))
                if (self.path / "memory.swap.max").exists():
                    self._write("memory.swap.max", "0")
                self._write("memory.oom.group", "1")
            if quota.cpu_percent is not None:
                self._write("cpu.max", cgroup_cpu_max(quota.cpu_percent, self.cores))
        except BaseException:
            self._rmdir()
            raise

    def _prepare_root(self, need: set[str]) -> None:
        try:
            available = set(_read(self.root / "cgroup.controllers").split())
            enabled = set(_read(self.root / "cgroup.subtree_control").split())
        except OSError:
            raise _err(ErrorCode.E_UNSUPPORTED, "racine cgroup illisible") from None
        missing = need - available
        if missing:
            raise _err(ErrorCode.E_UNSUPPORTED,
                       f"contrôleur(s) {sorted(missing)} non délégué(s) à {self.root.name}")
        if need <= enabled:
            return
        procs = _read(self.root / "cgroup.procs").split()
        try:
            if procs:
                sup = self.root / SUPERVISOR_CGROUP
                sup.mkdir(exist_ok=True)
                for pid in procs:
                    try:
                        (sup / "cgroup.procs").write_text(pid)
                    except ProcessLookupError:
                        pass
            # tous les contrôleurs utiles disponibles, pour les conteneurs suivants aussi
            enable = (set(DELEGATED_CONTROLLERS) & available) - enabled
            (self.root / "cgroup.subtree_control").write_text(" ".join(f"+{c}" for c in sorted(enable)))
        except OSError as exc:
            raise _err(ErrorCode.E_UNSUPPORTED,
                       f"délégation cgroup insuffisante ({type(exc).__name__}) : lancer sous "
                       "systemd-run --user --scope -p Delegate=yes") from None

    def _write(self, name: str, value: str) -> None:
        try:
            (self.path / name).write_text(value)
        except OSError as exc:
            raise _err(ErrorCode.E_UNSUPPORTED, f"écriture de {name} refusée ({type(exc).__name__})") from None
        got = _read(self.path / name)
        if name == "cpu.max" and got.split() != value.split():
            raise _err(ErrorCode.E_UNSUPPORTED, f"{name} non appliqué")
        if name in ("memory.max", "memory.swap.max") and got != value:
            # le noyau arrondit à la page : on vérifie l'écart plutôt que l'égalité stricte
            if got == "max" or abs(int(got) - int(value)) > 4096:
                raise _err(ErrorCode.E_UNSUPPORTED, f"{name} non appliqué")

    def popen(self, args: Sequence[str], **kw: Any) -> subprocess.Popen:
        procs = str(self.path / "cgroup.procs")
        user_pre = kw.pop("preexec_fn", None)

        def enter() -> None:  # exécuté dans l'enfant, avant exec : aucun code hors du cgroup
            with open(procs, "w") as f:
                f.write(str(os.getpid()))
            if user_pre is not None:
                user_pre()

        return subprocess.Popen(list(args), preexec_fn=enter, **kw)

    def stats(self) -> QuotaStats:
        cpu = _kv(self.path / "cpu.stat")
        peak_file = self.path / "memory.peak"
        peak = int(_read(peak_file)) if peak_file.exists() else None
        events_file = self.path / "memory.events"
        oom = _kv(events_file).get("oom_kill") if events_file.exists() else None
        procs = len(_read(self.path / "cgroup.procs").split())
        return QuotaStats(cpu.get("usage_usec", 0) / 1e6, peak, procs, oom, cpu.get("nr_throttled"))

    def kill(self) -> None:
        kill_file = self.path / "cgroup.kill"
        if not kill_file.exists():
            raise _err(ErrorCode.E_UNSUPPORTED, "cgroup.kill absent (noyau < 5.14)")
        kill_file.write_text("1")

    def _rmdir(self) -> None:
        for _ in range(200):
            try:
                self.path.rmdir()
                return
            except FileNotFoundError:
                return
            except OSError:
                time.sleep(0.01)

    def close(self) -> None:
        if self.path.exists():
            try:
                self.kill()
            except (P2PError, OSError):
                pass
            self._rmdir()


# ---------------------------------------------------------------------------------------------
# Processus confiné
# ---------------------------------------------------------------------------------------------


class ConfinedProcess:
    """Un processus (et ses descendants) sous quotas OS, avec mesures et arrêt local.

    Le conteneur (job ou cgroup) est créé à la construction ; ``start`` lance le processus dans
    le conteneur ; ``close`` détruit le conteneur et tout ce qu'il contient.
    """

    def __init__(self, quota: QuotaSpec, *, platform: Optional[str] = None,
                 cgroup_root: Optional[Path] = None) -> None:
        if not isinstance(quota, QuotaSpec):
            raise _err(ErrorCode.E_MALFORMED, "quota doit être un QuotaSpec")
        plat = platform or current_platform()
        if plat not in SUPPORTED_PLATFORMS:
            raise _err(ErrorCode.E_UNSUPPORTED, f"confinement non pris en charge sur {plat}")
        if plat != current_platform():
            raise _err(ErrorCode.E_UNSUPPORTED, f"moteur {plat} indisponible sur {current_platform()}")
        check_supported(quota, plat)
        self.quota, self.platform = quota, plat
        self.proc: Optional[subprocess.Popen] = None
        if plat == "windows":
            self._backend: Any = _WindowsJob(quota)
        else:
            self._backend = _LinuxCgroup(quota, cgroup_root)

    @property
    def mechanisms(self) -> dict[str, str]:
        return dict(self._backend.mechanisms)

    def start(self, args: Sequence[str], **popen_kwargs: Any) -> subprocess.Popen:
        if self.proc is not None:
            raise _err(ErrorCode.E_INVALID_STATE, "processus déjà lancé dans ce conteneur")
        self.proc = self._backend.popen(args, **popen_kwargs)
        return self.proc

    def stats(self) -> QuotaStats:
        return self._backend.stats()

    def kill(self) -> None:
        """Termine tout le conteneur (étape 4 de l'arrêt local) et attend le processus."""
        self._backend.kill()
        if self.proc is not None:
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                raise _err(ErrorCode.E_INTERNAL, "processus toujours vivant après destruction") from None

    def close(self) -> None:
        self._backend.close()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=30)

    def __enter__(self) -> "ConfinedProcess":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------------------------
# VRAM : budget d'admission, arène bornée, sonde de pression (§5.5, §5.4)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VramSample:
    """Échantillon de la sonde : ``own_bytes`` = VRAM du worker (``None`` : non mesurable)."""

    total_bytes: int
    free_bytes: int
    own_bytes: Optional[int] = None


def nvidia_smi_probe(gpu_index: int = 0, pid: Optional[int] = None,
                     run: Callable[..., Any] = subprocess.run) -> Callable[[], VramSample]:
    """Sonde par ``nvidia-smi`` (aucune dépendance) ; ``own_bytes`` = VRAM du PID si connue.

    Sous Windows WDDM, la VRAM par processus est souvent ``[N/A]`` : ``own_bytes`` vaut alors
    ``None`` et :class:`VramGuard` l'estime par ses baux (déclaré dans l'état).
    """
    if isinstance(gpu_index, bool) or not isinstance(gpu_index, int) or not 0 <= gpu_index < 64:
        raise _err(ErrorCode.E_LIMIT, "gpu_index hors bornes")

    def probe() -> VramSample:
        q = run(["nvidia-smi", "-i", str(gpu_index), "--query-gpu=memory.total,memory.free",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True)
        total_mib, free_mib = (int(v.strip()) for v in q.stdout.strip().splitlines()[0].split(","))
        own = None
        if pid is not None:
            apps = run(["nvidia-smi", "-i", str(gpu_index), "--query-compute-apps=pid,used_memory",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True)
            for line in apps.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and parts[0] == str(pid) and parts[1].isdigit():
                    own = int(parts[1]) * MIB
        return VramSample(total_mib * MIB, free_mib * MIB, own)

    return probe


def torch_probe(device: int = 0) -> Callable[[], VramSample]:  # pragma: no cover - exige CUDA
    """Sonde par ``torch.cuda.mem_get_info`` ; ``own_bytes`` = mémoire réservée par l'allocateur
    (hors contexte CUDA et workspace cuBLAS)."""
    import torch

    def probe() -> VramSample:
        free, total = torch.cuda.mem_get_info(device)
        return VramSample(int(total), int(free), int(torch.cuda.memory_reserved(device)))

    return probe


def cap_torch_allocator(budget_bytes: int, device: int = 0) -> float:  # pragma: no cover - exige CUDA
    """Borne l'allocateur PyTorch à ``budget_bytes`` (``set_per_process_memory_fraction``).

    Limite : le contexte CUDA, le workspace cuBLAS et les allocations hors allocateur PyTorch
    ne sont pas couverts. Au-delà, l'allocation lève ``torch.cuda.OutOfMemoryError``.
    """
    import torch

    total = torch.cuda.get_device_properties(device).total_memory
    b = _opt_bytes("budget_bytes", budget_bytes, MIN_VRAM_BYTES)
    assert b is not None
    if b > total:
        raise _err(ErrorCode.E_LIMIT, "budget supérieur à la VRAM totale")
    frac = b / total
    torch.cuda.set_per_process_memory_fraction(frac, device)
    return frac


@dataclass
class VramState:
    pressure: bool = False
    since: Optional[float] = None          # début de la pression (horloge du garde)
    last_check: Optional[float] = None
    external_bytes: Optional[int] = None   # VRAM utilisée hors de ce worker
    allowed_external_bytes: int = 0
    own_source: str = "probe"              # « probe » ou « leases » (estimation déclarée)
    probe_errors: int = 0
    events: list[tuple[float, str]] = field(default_factory=list)


class VramGuard:
    """Quota VRAM logique d'un worker : baux bornés + détection de pression (§5.5).

    * budget = ``host_budget(total, quota, committed)`` (réserve d'affichage max(1 Gio, 10 %)) ;
    * une session n'est admise que si son bail tient dans le budget **et** qu'il n'y a pas de
      pression ; sinon ``E_NO_CAPACITY`` (avant toute allocation) ;
    * pression : la VRAM utilisée hors de ce worker (``total − libre − propre``) dépasse
      la réserve d'affichage + ``committed`` ; levée avec une hystérésis ;
    * à l'entrée en pression : éviction des sessions retenues puis ``on_pressure`` (ex.
      ``torch.cuda.empty_cache``) — la plateforme ne prétend pas empêcher un autre processus
      de consommer la VRAM, elle détecte, refuse et libère.

    Une sonde en échec compte comme pression (aucune admission à l'aveugle, §0.4).
    """

    MAX_EVENTS = 256

    def __init__(self, total_vram: int, probe: Callable[[], VramSample], *, quota: Optional[int] = None,
                 committed: int = 0, period_s: float = DEFAULT_PROBE_PERIOD_S,
                 hysteresis_bytes: int = DEFAULT_HYSTERESIS_BYTES,
                 on_pressure: Optional[Callable[[], None]] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if isinstance(period_s, bool) or not isinstance(period_s, (int, float)) or not 0.01 <= period_s <= 60:
            raise _err(ErrorCode.E_LIMIT, "period_s hors de [0,01 ; 60]")
        self.total = _opt_bytes("total_vram", total_vram, MIN_VRAM_BYTES)
        self.reserve = display_reserve(self.total)
        self.committed = _opt_bytes("committed", committed, 0) or 0
        self.hysteresis = _opt_bytes("hysteresis_bytes", hysteresis_bytes, 0) or 0
        self.budget = ResourceBudget(host_budget(self.total, quota, self.committed))
        self.probe, self.period_s, self.clock = probe, float(period_s), clock
        self.on_pressure = on_pressure
        self.state = VramState(allowed_external_bytes=self.reserve + self.committed)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def capacity(self) -> int:
        return self.budget.capacity

    def _event(self, t: float, what: str) -> None:
        ev = self.state.events
        ev.append((t, what))
        del ev[:-self.MAX_EVENTS]

    def check(self) -> VramState:
        """Un tour de sonde ; met à jour l'état de pression et réagit à son apparition."""
        t = self.clock()
        try:
            s = self.probe()
            if s.total_bytes != self.total or not 0 <= s.free_bytes <= s.total_bytes:
                raise ValueError("échantillon incohérent")
            err = None
        except Exception as exc:  # sonde indisponible : pression déclarée, jamais ignorée
            s, err = None, type(exc).__name__
        entered = False
        with self._lock:
            st = self.state
            st.last_check = t
            if s is None:
                st.probe_errors += 1
                external = None
                pressure = True
            else:
                own = s.own_bytes
                st.own_source = "probe" if own is not None else "leases"
                if own is None:
                    own = self.budget.used()
                external = max(0, s.total_bytes - s.free_bytes - own)
                if st.pressure:
                    pressure = external > st.allowed_external_bytes - self.hysteresis
                else:
                    pressure = external > st.allowed_external_bytes
            st.external_bytes = external
            if pressure and not st.pressure:
                st.pressure, st.since, entered = True, t, True
                self._event(t, "pressure" if err is None else f"probe_error:{err}")
            elif not pressure and st.pressure:
                st.pressure, st.since = False, None
                self._event(t, "clear")
        if entered:
            self.release_retained()
            if self.on_pressure is not None:
                self.on_pressure()
        return self.state

    def release_retained(self) -> list[str]:
        """Libère les sessions retenues (étape « libérer les allocations »)."""
        out = []
        for lease in self.budget.active_leases():
            if lease.state is LeaseState.RETAINED:
                try:
                    self.budget.release(lease.lease_id)
                    out.append(lease.lease_id)
                except AdmissionError:
                    pass  # déjà libérée entre-temps
        return out

    def admit(self, session_id: str, nbytes: int, ttl_s: float = 30.0) -> Lease:
        """Bail VRAM pour une session, refusé (``E_NO_CAPACITY``) sous pression ou hors budget."""
        with self._lock:
            if self.state.pressure:
                raise _err(ErrorCode.E_NO_CAPACITY, "pression VRAM : nouvelles admissions suspendues")
        return self.budget.reserve(session_id, nbytes, ttl_s, self.clock(), evict_retained=True)

    def release(self, lease_id: str) -> Lease:
        return self.budget.release(lease_id)

    # -- boucle de sonde ------------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            raise _err(ErrorCode.E_INVALID_STATE, "sonde déjà démarrée")
        self._stop.clear()

        def loop() -> None:
            while not self._stop.is_set():
                self.check()
                self._stop.wait(self.period_s)

        self._thread = threading.Thread(target=loop, name="vram-guard", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5 * self.period_s + 5)
            self._thread = None
