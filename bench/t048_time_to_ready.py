"""T-048 : valider les estimations de mise en service ``T_ready`` (CDC v8 §6.5, v9 §3.2, SLO, §16.2).

Usage ::

    py bench/t048_time_to_ready.py H:/LLM/models/Qwen/Qwen2.5-7B-Instruct --scratch D:/t048 \\
        > bench/results/t048_ready_rtx5090_win11.json
    py bench/t048_time_to_ready.py DOSSIER --cpu-only ...   # sans GPU : disque, hachage, téléchargement

Chemin mesuré : ``bench/e2_cuda_qwen.load_stage`` (mmap safetensors puis ``.to("cuda")`` pageable,
tenseur par tenseur), c'est-à-dire le chargeur d'E1/E4/E5, **pas** le futur worker intégré (T-037).

Méthode (détaillée dans ``bench/results/t048_ready_rtx5090_win11.md``) :

* Sondes **avant** toute mesure : débit non bufferisé de l'appareil (``FILE_FLAG_NO_BUFFERING``,
  ne peuple pas le cache), lecture depuis le cache système, SHA-256 en RAM, copie H2D pageable
  (sous-processus), init et warm-up par runs de calibration distincts. L'estimation
  (``p2pinfer.ready``) est figée dans le rapport avant chaque essai.
* Cache froid sans droits admin : copie neuve par ``robocopy /J`` (E/S non bufferisées) vers
  ``--scratch`` ; contrôle obligatoire (taille du cache système avant/après, débit du chargeur
  ≤ 1,2 × débit non bufferisé, sinon « cache chaud suspect », exclu des statistiques froides).
  ``--purge-standby`` (admin seulement, refus explicite sinon) mesure le disque source lui-même.
* Tiède : pages en liste standby. Chaud : partition CHARGÉE en VRAM.
* Téléchargement : HTTP loopback bridé par seau à jetons (simulation étiquetée, pas un LAN).
* Chaque essai GPU tourne dans un sous-processus ``spawn`` (CUDA froid).

Le rapport (JSON compact < 50 Ko) ne contient ni token, ni prompt, ni activation.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import math
import multiprocessing as mp
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "src"))  # p2pinfer du même arbre

from bench.m1_common import QWEN_D, QWEN_LAYERS, QWEN_VOCAB, _run, dump_compact, e2_module  # noqa: E402
from p2pinfer.memory import _positive_rate  # noqa: E402
from p2pinfer.ready import (PartitionState, ReadyRates, estimate_t_ready, relative_error,  # noqa: E402
                            within_tolerance)

KIB, MIB, GIB = 1024, 1024 ** 2, 1024 ** 3
SECTOR = 4096                    # alignement FILE_FLAG_NO_BUFFERING (multiple de tout secteur courant)
UNBUFFERED_BLOCK = 8 * MIB
MAX_HEADER = 100 * MIB           # en-tête safetensors : au-delà, fichier refusé
COLD_FACTOR = 1.2                # débit chargeur > 1,2 × appareil ⇒ cache chaud suspect
TOLERANCE = 0.25
SLO_BYTES = 10 * 10 ** 9         # v9 SLO : partition de 10 Go en cache NVMe, T_ready ≤ 60 s
SLO_S = 60.0
WARMUP_IDS = 16
REPO = Path(__file__).resolve().parents[1]
E2_RESULT = REPO / "bench" / "results" / "e2_qwen_7b_rtx5090.json"
CDC_6_5 = {"nvme_Bps": 2.5e9, "nvme_10GB_s": 4.0, "sata_10GB_s": 20.0, "hdd_10GB_s": ">60",
           "net_100Mbit_10GB_s": 800.0, "net_1Gbit_10GB_s": 80.0}
NOT_EVALUATED = [
    {"item": "SSD SATA", "reason": "aucun SSD SATA sur l'hôte"},
    {"item": "téléchargement LAN réel", "reason": "second hôte requis (T-038) ; seul le loopback bridé est mesuré"},
    {"item": "téléchargement WAN", "reason": "T-047"},
    {"item": "Ubuntu LTS (référence ADR-0005)", "reason": "hôte Windows 11 ; posix_fadvise(DONTNEED) prévu, non exécuté"},
    {"item": "seeding depuis un pair LAN (§6.5.5)", "reason": "second hôte requis"},
    {"item": "affichage client et annulation (§6.5.6)", "reason": "hors banc ; client T-050"},
    {"item": "chemin worker intégré", "reason": "T-037 en cours ; mesuré ici : load_stage HF"},
]


# --- statistiques et verdicts -----------------------------------------------------------------

def summary(values: Sequence[float]) -> dict:
    """Médiane, min, max, IQR et N (aucune valeur brute : rapport compact)."""
    import numpy as np

    v = np.asarray([float(x) for x in values], dtype=float)
    if v.size == 0 or not np.isfinite(v).all():
        raise ValueError("série vide ou non finie")
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return {"n": int(v.size), "median": float(med), "min": float(v.min()), "max": float(v.max()),
            "iqr": float(q75 - q25)}


def classify_cold(loader_Bps: float, device_Bps: float, factor: float = COLD_FACTOR) -> str:
    """« froid » si le chargeur ne dépasse pas ``factor`` × le débit non bufferisé de l'appareil."""
    lb = _positive_rate("loader_Bps", loader_Bps)
    db = _positive_rate("device_Bps", device_Bps)
    return "froid" if lb <= factor * db else "cache chaud suspect"


def verdict(estimated_s: float, measured_s: float, tol: float = TOLERANCE) -> dict:
    return {"estimated_s": estimated_s, "measured_s": measured_s,
            "rel_error": relative_error(estimated_s, measured_s),
            "verdict": "conforme" if within_tolerance(estimated_s, measured_s, tol) else "hors tolérance"}


_COMPONENT_KEYS = {"init": "init_s", "verify": "verify_s", "load": "disk_to_device_s", "warmup": "warmup_s"}


def measured_components(components: dict) -> dict[str, float]:
    """Médianes mesurées par composante d'estimation.

    ``init`` = somme des médianes spawn + imports + init CUDA (approximation de la médiane de la somme).
    """
    return {"init": components["spawn_s"]["median"] + components["import_s"]["median"]
            + components["cuda_init_s"]["median"],
            "verify": components["verify_s"]["median"], "load": components["load_s"]["median"],
            "warmup": components["warmup_s"]["median"]}


def component_errors(estimate: dict, components: dict) -> dict:
    """Erreur de chaque composante (init, vérif., chargement, warm-up) d'une estimation figée.

    Publie l'écart absolu ``error_s`` en plus du relatif : un total conforme peut venir d'erreurs
    de signes opposés qui se compensent (revue T-048). Composante absente des deux côtés : omise.
    """
    meas = measured_components(components)
    out: dict[str, Any] = {}
    for comp, key in _COMPONENT_KEYS.items():
        e, m = float(estimate[key]), meas[comp]
        if m <= 0 and e == 0:
            continue
        v = verdict(e, m) if m > 0 else {"estimated_s": e, "measured_s": m, "verdict": "hors tolérance"}
        v["error_s"] = e - m
        out[comp] = v
    errs = [v["error_s"] for v in out.values()]
    out["compensation"] = {"sum_abs_error_s": sum(abs(x) for x in errs), "net_error_s": sum(errs),
                           "opposite_signs": any(x > 0 for x in errs) and any(x < 0 for x in errs)}
    return out


def loader_rate_band(estimate: dict, measured_s: float, nbytes: int, loader_Bps: float,
                     tol: float = TOLERANCE) -> dict:
    """Plage de débits du chargeur (o/s) pour laquelle le total estimé reste dans ±``tol``.

    ``estimate`` est une estimation B faite avec ``loader_Bps`` (modèle série) : seul le terme
    ``octets / débit_chargeur`` varie, le reste (init, vérif., warm-up, H2D) est gardé.
    """
    lb = _positive_rate("loader_Bps", loader_Bps)
    fixed = float(estimate["total_s"]) - nbytes / lb
    lo_den, hi_den = (1 + tol) * measured_s - fixed, (1 - tol) * measured_s - fixed
    return {"min_Bps": nbytes / lo_den if lo_den > 0 else None,
            "max_Bps": nbytes / hi_den if hi_den > 0 else None,  # None : aucune borne haute
            "used_Bps": lb}


def rerate_estimate(estimate: dict, nbytes: int, old_Bps: float, new_Bps: float) -> dict:
    """Même estimation série, avec un autre débit du chargeur (autre session par exemple)."""
    d = dict(estimate)
    d["disk_to_device_s"] = (float(estimate["disk_to_device_s"]) - nbytes / _positive_rate("old_Bps", old_Bps)
                             + nbytes / _positive_rate("new_Bps", new_Bps))
    d["total_s"] = sum(float(d[k]) for k in ("download_s", "verify_s", "disk_to_device_s", "init_s", "warmup_s"))
    return d


def extremes_verdict(estimated_s: float, total: dict) -> dict:
    """Conformité aux extrêmes ; pour N ≤ 3, min/médiane/max sont tous les essais (compte exact)."""
    ok = [within_tolerance(estimated_s, total[k]) for k in ("min", "median", "max")]
    res: dict[str, Any] = {"min_within": ok[0], "max_within": ok[2]}
    if total["n"] <= 3:
        res["runs_within_tolerance"] = {1: int(ok[1]), 2: ok[0] + ok[2], 3: sum(ok)}[total["n"]]
    elif ok[0] and ok[2]:
        res["runs_within_tolerance"] = total["n"]  # tous les essais sont entre min et max
    return res


# --- en-têtes safetensors et plages de couches [start, end) -----------------------------------

_LAYER_RE = re.compile(r"model\.layers\.(\d{1,4})\.")


def read_safetensors_header(path: Path) -> dict[str, int]:
    """Octets de chaque tenseur, lus dans l'en-tête seulement (entrée non fiable, bornée)."""
    size = path.stat().st_size
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path.name} : en-tête tronqué")
        n = int.from_bytes(raw, "little")
        if not 2 <= n <= min(MAX_HEADER, size - 8):
            raise ValueError(f"{path.name} : longueur d'en-tête invalide")
        header = json.loads(f.read(n))
    if not isinstance(header, dict):
        raise ValueError(f"{path.name} : en-tête non objet")
    data_len = size - 8 - n
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        offs = meta.get("data_offsets") if isinstance(meta, dict) else None
        if (not isinstance(offs, list) or len(offs) != 2 or not all(type(o) is int for o in offs)
                or not 0 <= offs[0] <= offs[1] <= data_len):
            raise ValueError(f"{path.name} : décalages invalides pour un tenseur")
        out[name] = offs[1] - offs[0]
    return out


def layer_groups(headers: dict[str, dict[str, int]], n_layers: int = QWEN_LAYERS) -> dict:
    """Octets et fichiers par groupe : embedding, couches 0..n-1, tête (norme finale + lm_head)."""
    g: dict[str, Any] = {"n_layers": n_layers, "embed": 0, "head": 0, "layers": [0] * n_layers,
                         "files": {"embed": set(), "head": set(), "layers": [set() for _ in range(n_layers)]},
                         "names": {"embed": [], "head": [], "layers": [[] for _ in range(n_layers)]}}
    for file, tensors in headers.items():
        for name, nb in tensors.items():
            m = _LAYER_RE.match(name)
            if m:
                i = int(m.group(1))
                if i >= n_layers:
                    raise ValueError("indice de couche hors profil")
                g["layers"][i] += nb
                g["files"]["layers"][i].add(file)
                g["names"]["layers"][i].append((file, name))
            elif name.startswith("model.embed_tokens."):
                g["embed"] += nb
                g["files"]["embed"].add(file)
                g["names"]["embed"].append((file, name))
            elif name.startswith(("model.norm.", "lm_head.")):
                g["head"] += nb
                g["files"]["head"].add(file)
                g["names"]["head"].append((file, name))
            else:
                raise ValueError("tenseur hors profil M1")
    return g


def _check_range(g: dict, start: int, end: int) -> None:
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= g["n_layers"]:
        raise ValueError("plage [start, end) invalide")


def range_bytes(g: dict, start: int, end: int) -> int:
    """Octets chargés par ``load_stage`` pour [start, end) : embedding si start = 0, tête si end = n."""
    _check_range(g, start, end)
    return sum(g["layers"][start:end]) + (g["embed"] if start == 0 else 0) + (g["head"] if end == g["n_layers"] else 0)


def range_files(g: dict, start: int, end: int) -> list[str]:
    _check_range(g, start, end)
    files = set().union(*g["files"]["layers"][start:end])
    if start == 0:
        files |= g["files"]["embed"]
    if end == g["n_layers"]:
        files |= g["files"]["head"]
    return sorted(files)


def range_names(g: dict, start: int, end: int) -> list[tuple[str, str]]:
    _check_range(g, start, end)
    names = [x for layer in g["names"]["layers"][start:end] for x in layer]
    if start == 0:
        names = g["names"]["embed"] + names
    if end == g["n_layers"]:
        names += g["names"]["head"]
    return names


def pick_range(g: dict, target: int) -> tuple[int, int]:
    """Plage [0, e) dont les octets de tenseurs sont les plus proches de ``target``."""
    if type(target) is not int or target <= 0:
        raise ValueError("cible invalide")
    best = min(range(1, g["n_layers"] + 1), key=lambda e: (abs(range_bytes(g, 0, e) - target), e))
    return (0, best)


# --- lecture disque : non bufferisée (Windows), bufferisée, hachage ---------------------------

def unbuffered_read(path: Path, length: int | None = None, block: int = UNBUFFERED_BLOCK,
                    hasher: Any = None) -> tuple[int, float]:
    """Lit ``length`` octets (défaut : tout) sans passer par le cache système ; renvoie (octets, s).

    ``FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN``, tampon aligné par ``VirtualAlloc``.
    Le dernier bloc partiel est lu à taille alignée ; seuls les octets utiles sont comptés/hachés.
    """
    if os.name != "nt":
        raise NotImplementedError("lecture non bufferisée implémentée pour Windows seulement")
    if block <= 0 or block % SECTOR:
        raise ValueError("bloc non aligné")
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                             ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    size = path.stat().st_size
    want = size if length is None else min(int(length), size)
    h = k32.CreateFileW(str(path), 0x80000000, 0x1, None, 3, 0x20000000 | 0x08000000, None)
    if h is None or h == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_last_error(), f"ouverture non bufferisée refusée : {path.name}")
    buf = k32.VirtualAlloc(None, block, 0x3000, 0x04)
    if not buf:
        k32.CloseHandle(h)
        raise MemoryError("VirtualAlloc")
    got_total = 0
    try:
        t0 = time.perf_counter_ns()
        while got_total < want:
            ask = min(block, -(-(want - got_total) // SECTOR) * SECTOR)
            got = wintypes.DWORD(0)
            if not k32.ReadFile(h, buf, ask, ctypes.byref(got), None):
                raise OSError(ctypes.get_last_error(), "ReadFile")
            if got.value == 0:
                break
            useful = min(got.value, want - got_total)
            if hasher is not None:
                hasher.update(ctypes.string_at(buf, useful))
            got_total += useful
        dt = (time.perf_counter_ns() - t0) / 1e9
    finally:
        k32.VirtualFree(buf, 0, 0x8000)
        k32.CloseHandle(h)
    return got_total, dt


def buffered_read(path: Path, length: int | None = None, block: int = 8 * MIB) -> tuple[int, float]:
    """Lecture ordinaire (peuple ou réutilise le cache système) ; renvoie (octets, s)."""
    want = path.stat().st_size if length is None else int(length)
    buf = bytearray(block)
    view = memoryview(buf)
    got = 0
    t0 = time.perf_counter_ns()
    with path.open("rb", buffering=0) as f:
        while got < want:
            n = f.readinto(view[:min(block, want - got)])
            if not n:
                break
            got += n
    return got, (time.perf_counter_ns() - t0) / 1e9


def sha256_Bps(nbytes: int = 256 * MIB, reps: int = 3) -> float:
    """Débit SHA-256 en RAM (CPU seul), meilleur de ``reps``."""
    data = os.urandom(MIB) * (nbytes // MIB)
    best = math.inf
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        hashlib.sha256(data).digest()
        best = min(best, (time.perf_counter_ns() - t0) / 1e9)
    return len(data) / best


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# --- état du système (Windows) ------------------------------------------------------------------

def perf_info() -> dict | None:
    """``GetPerformanceInfo`` (psapi) : cache système (standby + working set système) et RAM, en octets."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class PI(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                    ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t),
                    ("PhysicalAvailable", ctypes.c_size_t), ("SystemCache", ctypes.c_size_t),
                    ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                    ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t),
                    ("HandleCount", wintypes.DWORD), ("ProcessCount", wintypes.DWORD),
                    ("ThreadCount", wintypes.DWORD)]

    pi = PI()
    pi.cb = ctypes.sizeof(PI)
    if not ctypes.WinDLL("psapi").GetPerformanceInfo(ctypes.byref(pi), pi.cb):
        return None
    return {"system_cache_bytes": pi.SystemCache * pi.PageSize, "ram_bytes": pi.PhysicalTotal * pi.PageSize,
            "ram_available_bytes": pi.PhysicalAvailable * pi.PageSize}


def is_admin() -> bool:
    if os.name != "nt":
        return hasattr(os, "geteuid") and os.geteuid() == 0
    import ctypes

    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except OSError:
        return False


class PurgeRefused(PermissionError):
    """Refus explicite de la purge de la liste standby (CDC §0.4 : pas de dégradation silencieuse)."""


def _enable_privilege(name: str) -> None:
    import ctypes
    from ctypes import wintypes

    class LUID(ctypes.Structure):
        _fields_ = [("Low", wintypes.DWORD), ("High", wintypes.LONG)]

    class TP(ctypes.Structure):
        _fields_ = [("Count", wintypes.DWORD), ("Luid", LUID), ("Attributes", wintypes.DWORD)]

    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    token = wintypes.HANDLE()
    if not adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0020 | 0x0008, ctypes.byref(token)):
        raise PurgeRefused("E_UNSUPPORTED : jeton du processus inaccessible")
    try:
        tp = TP(1, LUID(), 0x2)
        if not adv.LookupPrivilegeValueW(None, name, ctypes.byref(tp.Luid)):
            raise PurgeRefused(f"E_UNSUPPORTED : privilège {name} inconnu")
        ok = adv.AdjustTokenPrivileges(token, False, ctypes.byref(tp), 0, None, None)
        if not ok or ctypes.get_last_error() == 1300:  # ERROR_NOT_ALL_ASSIGNED
            raise PurgeRefused(f"E_UNSUPPORTED : privilège {name} non accordé")
    finally:
        k32.CloseHandle(token)


def purge_standby(admin_check: Callable[[], bool] = is_admin,
                  nt_call: Callable[[], int] | None = None) -> None:
    """Vide la liste standby (``NtSetSystemInformation(80, MemoryPurgeStandbyList=4)``).

    Exige Windows, l'administrateur et ``SeProfileSingleProcessPrivilege`` ; sinon ``PurgeRefused``.
    """
    if os.name != "nt" and nt_call is None:
        raise PurgeRefused("E_UNSUPPORTED : purge de la liste standby propre à Windows")
    if not admin_check():
        raise PurgeRefused("E_UNSUPPORTED : --purge-standby exige un processus administrateur")
    if nt_call is None:
        import ctypes

        _enable_privilege("SeProfileSingleProcessPrivilege")
        cmd = ctypes.c_int(4)
        status = ctypes.WinDLL("ntdll").NtSetSystemInformation(80, ctypes.byref(cmd), ctypes.sizeof(cmd))
    else:
        status = nt_call()
    if status != 0:
        raise PurgeRefused(f"E_UNSUPPORTED : NtSetSystemInformation a renvoyé 0x{status & 0xFFFFFFFF:08x}")


LOADER_SIDE_FILES = ("config.json",)  # lu par ``load_stage`` (empreinte vérifiée)


def cold_copy_files(range_shards: Sequence[str], all_shards: Sequence[str]) -> list[str]:
    """Fichiers à copier pour qu'un essai GPU charge depuis la copie froide.

    ``load_stage`` ouvre les quatre shards (en-têtes seuls hors plage) et ``config.json`` : la copie doit
    donc tous les contenir, même si seuls les octets des tenseurs de la plage sont comptés et lus.
    """
    missing = set(range_shards) - set(all_shards)
    if missing:
        raise ValueError("shard de plage absent de la liste complète")
    return sorted(set(all_shards)) + list(LOADER_SIDE_FILES)


def robocopy_unbuffered(src: Path, dst: Path, files: Sequence[str]) -> float:
    """Copie neuve en E/S non bufferisées (``robocopy /J``) ; renvoie la durée en s."""
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter_ns()
    r = subprocess.run(["robocopy", str(src), str(dst), *files, "/J", "/NJH", "/NJS", "/NP", "/NFL", "/NDL",
                        "/R:0", "/W:0"], capture_output=True, text=True)
    dt = (time.perf_counter_ns() - t0) / 1e9
    if r.returncode >= 8:
        raise RuntimeError(f"robocopy a échoué (code {r.returncode})")
    for f in files:
        if (dst / f).stat().st_size != (src / f).stat().st_size:
            raise RuntimeError("copie incomplète")
    return dt


def volume_info(path: Path) -> dict | str:
    """Modèle, bus, type de support et système de fichiers du volume (PowerShell, Windows)."""
    if os.name != "nt":
        return {"status": "non évalué", "reason": "hors Windows"}
    letter = Path(path).resolve().drive.rstrip(":")
    if not re.fullmatch(r"[A-Za-z]", letter):
        return {"status": "non évalué", "reason": "lecteur inconnu"}
    ps = (f"$d=Get-Partition -DriveLetter {letter}|Get-Disk;"
          "$p=Get-PhysicalDisk|?{$_.DeviceId -eq $d.Number};"
          f"\"$($d.FriendlyName)|$($d.BusType)|$($p.MediaType)|$((Get-Volume -DriveLetter {letter}).FileSystem)\"")
    raw = _run(["powershell", "-NoProfile", "-Command", ps], timeout=30)
    if isinstance(raw, dict):
        return raw
    parts = raw.split("|")
    if len(parts) != 4:
        return {"status": "non évalué", "reason": "sortie PowerShell inattendue"}
    return {"drive": letter.upper(), "model": parts[0], "bus": parts[1], "media": parts[2], "fs": parts[3]}


def service_states() -> dict:
    """État de SysMain et de Defender (interférences possibles avec le cache froid)."""
    out = {}
    for svc in ("SysMain", "WinDefend"):
        raw = _run(["sc", "query", svc]) if os.name == "nt" else ""
        m = re.search(r"STATE\s*:\s*\d+\s+(\w+)", raw) if isinstance(raw, str) else None
        out[svc] = m.group(1) if m else "inconnu"
    if os.name == "nt":  # antivirus tiers : analyse à l'accès des copies neuves (biais du froid)
        av = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance -Namespace root/SecurityCenter2 "
                   "-ClassName AntiVirusProduct).displayName -join ';'"], timeout=30)
        out["antivirus"] = av if isinstance(av, str) else "inconnu"
    return out


# --- téléchargement loopback bridé (seau à jetons) ----------------------------------------------

class PacedSource:
    """Serveur HTTP loopback servant ``length`` octets de ``path`` à ``rate_bps`` (bit/s).

    Seau à jetons de capacité un bloc : chaque bloc n'est suivi du suivant qu'une fois son coût
    « payé » au débit nominal. Simulation étiquetée : valide l'arithmétique, pas un réseau réel.
    """

    def __init__(self, path: Path, length: int, rate_bps: float, chunk: int = 64 * KIB):
        self.rate = _positive_rate("rate_bps", rate_bps)
        self.path, self.length, self.chunk = Path(path), int(length), int(chunk)
        if not 0 < self.length <= self.path.stat().st_size or self.chunk <= 0:
            raise ValueError("longueur ou bloc invalide")

    def __enter__(self) -> str:
        src = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Length", str(src.length))
                self.end_headers()
                sent = 0
                t0 = time.perf_counter()
                with src.path.open("rb") as f:
                    while sent < src.length:
                        data = f.read(min(src.chunk, src.length - sent))
                        if not data:
                            break
                        self.wfile.write(data)
                        sent += len(data)
                        delay = t0 + sent * 8 / src.rate - time.perf_counter()
                        if delay > 0:
                            time.sleep(delay)

            def log_message(self, *args: Any) -> None:  # aucun journal
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_address[1]}/blob"

    def __exit__(self, *exc: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


def paced_download(url: str, dest: Path, probe_bytes: int, chunk: int = 256 * KIB) -> dict:
    """Télécharge vers ``dest`` en hachant au fil de l'eau ; chronomètre la sonde et le total."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    h = hashlib.sha256()
    got, probe_at, probe_s = 0, 0, None
    t0 = time.perf_counter_ns()
    with opener.open(url, timeout=60) as r, dest.open("wb") as out:
        while True:
            data = r.read(chunk)
            if not data:
                break
            out.write(data)
            h.update(data)
            got += len(data)
            if probe_s is None and got >= probe_bytes:
                probe_at, probe_s = got, (time.perf_counter_ns() - t0) / 1e9
    total = (time.perf_counter_ns() - t0) / 1e9
    if probe_s is None:
        raise ValueError("sonde plus longue que le transfert")
    return {"bytes": got, "probe_bytes": probe_at, "probe_s": probe_s, "total_s": total, "sha256": h.hexdigest()}


def download_scenario(src: Path, length: int, rate_bps: float, scratch: Path, probe_bytes: int) -> dict:
    """Estimation sur débit utile mesuré pendant la sonde, puis validation sur le reste (v9 SLO ±25 %)."""
    dest = scratch / "t048_download.bin"
    try:
        with PacedSource(src, length, rate_bps) as url:
            d = paced_download(url, dest, probe_bytes)
        h = hashlib.sha256()
        with src.open("rb") as f:
            left = length
            while left:
                blk = f.read(min(8 * MIB, left))
                h.update(blk)
                left -= len(blk)
        ok = h.hexdigest() == d.pop("sha256")
    finally:
        dest.unlink(missing_ok=True)
    useful_bps = d["probe_bytes"] * 8 / d["probe_s"]
    rest = d["bytes"] - d["probe_bytes"]
    est_rest = rest * 8 / useful_bps
    return {"nominal_bps": rate_bps, "bytes": d["bytes"], "probe_bytes": d["probe_bytes"], "probe_s": d["probe_s"],
            "useful_bps_probe": useful_bps, "useful_bps_total": d["bytes"] * 8 / d["total_s"],
            "sha256_match": ok, "verify": "SHA-256 au fil de l'eau (recouvert)",
            "rest": verdict(est_rest, d["total_s"] - d["probe_s"]),
            "nominal_total": verdict(d["bytes"] * 8 / rate_bps, d["total_s"])}


# --- essais GPU (sous-processus spawn) ----------------------------------------------------------

def _forward(model: Any, start: int) -> None:
    import torch

    g = torch.Generator().manual_seed(7)
    if start == 0:
        model.model(input_ids=torch.randint(0, QWEN_VOCAB, (1, WARMUP_IDS), generator=g).cuda(), use_cache=False)
    else:
        x = torch.randn(1, WARMUP_IDS, QWEN_D, generator=g).to(torch.bfloat16).cuda()
        model.model(inputs_embeds=x, use_cache=False)
    torch.cuda.synchronize()


def _trial_worker(folder: str, start: int, end: int, verify: dict, t_parent_ns: int, hot_n: int,
                  q: Any) -> None:
    """Un essai : spawn+imports, (vérification), init CUDA, chargement, warm-up ; durées en s."""
    try:
        t_in = time.perf_counter_ns()
        import torch
        e2 = e2_module()
        t_imp = time.perf_counter_ns()
        for name, digest in verify.items():
            if file_sha256(Path(folder) / name) != digest:
                raise ValueError("empreinte de shard différente de la référence E2")
        t_ver = time.perf_counter_ns()
        torch.cuda.init()
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        t_cuda = time.perf_counter_ns()
        with torch.inference_mode():
            model = e2.load_stage(Path(folder), start, end)
            torch.cuda.synchronize()
            t_load = time.perf_counter_ns()
            _forward(model, start)
            t_warm = time.perf_counter_ns()
            hot = []
            for _ in range(hot_n):
                t = time.perf_counter_ns()
                _forward(model, start)
                hot.append((time.perf_counter_ns() - t) / 1e9)
        q.put({"ok": True, "spawn_s": (t_in - t_parent_ns) / 1e9, "import_s": (t_imp - t_in) / 1e9,
               "verify_s": (t_ver - t_imp) / 1e9, "cuda_init_s": (t_cuda - t_ver) / 1e9,
               "load_s": (t_load - t_cuda) / 1e9, "warmup_s": (t_warm - t_load) / 1e9, "hot_s": hot})
    except BaseException as exc:  # noqa: BLE001 — relayé au parent comme refus explicite
        q.put({"ok": False, "error": f"{exc.__class__.__name__}: {str(exc)[:200]}"})


def _h2d_worker(nbytes: int, q: Any) -> None:
    """Débit H2D pageable (meilleur de 3, après une copie de chauffe)."""
    try:
        import torch

        x = torch.ones(nbytes, dtype=torch.uint8)
        torch.cuda.init()
        y = x.to("cuda")
        best = math.inf
        for _ in range(3):
            del y
            torch.cuda.synchronize()
            t = time.perf_counter_ns()
            y = x.to("cuda")
            torch.cuda.synchronize()
            best = min(best, (time.perf_counter_ns() - t) / 1e9)
        q.put({"ok": True, "h2d_Bps": nbytes / best})
    except BaseException as exc:  # noqa: BLE001
        q.put({"ok": False, "error": f"{exc.__class__.__name__}: {str(exc)[:200]}"})


def _instrumented_worker(folder: str, names: list, q: Any) -> None:
    """Décomposition disque / H2D tenseur par tenseur (synchronisée, donc perturbante)."""
    try:
        import torch
        from safetensors import safe_open

        torch.cuda.init()
        torch.zeros(1, device="cuda")
        disk = h2d = 0.0
        nbytes = 0
        by_file: dict[str, list[str]] = {}
        for file, name in names:
            by_file.setdefault(file, []).append(name)
        keep = []
        for file, tensors in by_file.items():
            with safe_open(str(Path(folder) / file), framework="pt", device="cpu") as f:
                for name in tensors:
                    t0 = time.perf_counter_ns()
                    cpu = f.get_tensor(name).clone()  # get_tensor est paresseux (mmap) : la copie lit le disque
                    t1 = time.perf_counter_ns()
                    keep.append(cpu.to("cuda"))
                    torch.cuda.synchronize()
                    t2 = time.perf_counter_ns()
                    disk += (t1 - t0) / 1e9
                    h2d += (t2 - t1) / 1e9
                    nbytes += cpu.numel() * cpu.element_size()
        q.put({"ok": True, "bytes": nbytes, "disk_s": disk, "h2d_s": h2d,
               "disk_Bps": nbytes / disk, "h2d_Bps": nbytes / h2d})
    except BaseException as exc:  # noqa: BLE001
        q.put({"ok": False, "error": f"{exc.__class__.__name__}: {str(exc)[:200]}"})


def run_spawn(target: Callable, args: tuple, timeout: float = 900.0) -> dict:
    """Exécute ``target(*args, q)`` dans un sous-processus ``spawn`` ; refus explicite si échec."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=target, args=(*args, q))
    p.start()
    try:
        res = q.get(timeout=timeout)
    except queue.Empty as exc:
        raise RuntimeError("sous-processus sans réponse (délai dépassé)") from exc
    finally:
        p.join(60)
        if p.is_alive():
            p.terminate()
            p.join()
    if not res.get("ok"):
        raise RuntimeError(f"essai en échec : {res.get('error')}")
    res.pop("ok")
    return res


def cpu_load(folder: Path, names: list[tuple[str, str]], probe_bytes: int = 0) -> dict:
    """Partie disque du chargeur sans GPU : ``get_tensor`` (vue mmap paresseuse) puis copie en RAM.

    Dans ``load_stage``, ce sont les pages mmap lues par ``.to("cuda")`` pageable qui font l'E/S ;
    ici une copie RAM (``clone``) joue ce rôle. L'instant où ``probe_bytes`` octets sont lus est
    noté : le débit utile de ce début sert à estimer le reste (même méthode que le téléchargement).
    """
    from safetensors import safe_open

    by_file: dict[str, list[str]] = {}
    for file, name in names:
        by_file.setdefault(file, []).append(name)
    nbytes, probe_at, probe_s = 0, 0, None
    t0 = time.perf_counter_ns()
    for file, tensors in by_file.items():
        with safe_open(str(folder / file), framework="pt", device="cpu") as f:
            for name in tensors:
                t = f.get_tensor(name).clone()  # get_tensor est paresseux (mmap) : la copie force la lecture
                nbytes += t.numel() * t.element_size()
                del t
                if probe_s is None and probe_bytes and nbytes >= probe_bytes:
                    probe_at, probe_s = nbytes, (time.perf_counter_ns() - t0) / 1e9
    total = (time.perf_counter_ns() - t0) / 1e9
    return {"bytes": nbytes, "total_s": total, "probe_bytes": probe_at, "probe_s": probe_s}


def probe_rest_verdict(r: dict) -> dict:
    """Estimation du reste à partir du débit utile du début, comparée au reste mesuré."""
    if not r["probe_s"] or r["probe_bytes"] >= r["bytes"]:
        raise ValueError("sonde absente ou couvrant tout le transfert")
    rate = r["probe_bytes"] / r["probe_s"]
    return verdict((r["bytes"] - r["probe_bytes"]) / rate, r["total_s"] - r["probe_s"])


# --- orchestration ------------------------------------------------------------------------------

def _scratch_ok(path: Path) -> Path:
    p = path.resolve()
    if p == REPO or REPO in p.parents:
        raise ValueError("--scratch doit être hors du dépôt (aucun gros fichier dans git)")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _cache_delta(before: dict | None, after: dict | None) -> int | None:
    return None if not before or not after else after["system_cache_bytes"] - before["system_cache_bytes"]


def _probe_device(folder: Path, files: Sequence[str], probe_bytes: int) -> float:
    """Débit non bufferisé sur le premier fichier (ne réchauffe pas le cache)."""
    n, dt = unbuffered_read(folder / files[0], probe_bytes)
    return n / dt


def _probe_cached(folder: Path, files: Sequence[str], probe_bytes: int) -> float:
    """Débit depuis le cache système : une lecture de chauffe, puis la meilleure de deux."""
    path = folder / files[0]
    buffered_read(path, probe_bytes)
    return max(n / dt for n, dt in (buffered_read(path, probe_bytes) for _ in range(2)))


def _warm_files(folder: Path, files: Sequence[str]) -> None:
    for f in files:
        buffered_read(folder / f)


def cpu_disk_scenarios(src: Path, scratch: Path, g: dict, rng: tuple[int, int], cold_n: int, warm_n: int,
                       probe_bytes: int, log: Callable[[str], None]) -> dict:
    """Composante disque du chargeur seule (sans GPU) : froid sur copie /J, puis tiède.

    Deux estimations figées avant lecture : (A) octets / débit brut (non bufferisé à froid, lecture
    bufferisée depuis le cache à tiède) ; (B) débit utile du chargeur sur ses ``probe_bytes``
    premiers octets, appliqué au reste.
    """
    files = range_files(g, *rng)
    names = range_names(g, *rng)
    nbytes = range_bytes(g, *rng)
    cold, cold_runs = [], []
    for i in range(cold_n):
        work = scratch / f"cold_cpu_{i}"
        try:
            copy_s = robocopy_unbuffered(src, work, files)
            dev = _probe_device(work, files, probe_bytes)
            est = nbytes / dev                       # estimation (A) figée avant la lecture
            before = perf_info()
            r = cpu_load(work, names, probe_bytes)
            after = perf_info()
            cls = classify_cold(r["bytes"] / r["total_s"], dev)
            cold_runs.append({"copy_s": copy_s, "device_Bps": dev, "estimated_s": est, "measured_s": r["total_s"],
                              "loader_Bps": r["bytes"] / r["total_s"], "cache_delta_bytes": _cache_delta(before, after),
                              "class": cls, "probe_rest": probe_rest_verdict(r)})
            if cls == "froid":
                cold.append((est, r))
            log(f"froid CPU {i}: {r['total_s']:.2f} s ({cls})")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    _warm_files(src, files)
    cached = _probe_cached(src, files, probe_bytes)
    est_w = nbytes / cached
    warm = [cpu_load(src, names, probe_bytes) for _ in range(warm_n)]
    out: dict[str, Any] = {"range": list(rng), "bytes": nbytes, "files": files,
                           "path": "safe_open(...).get_tensor(...).clone(), sans H2D (composante disque de load_stage)",
                           "cold": {"runs": cold_runs}, "warm": {"cached_Bps": cached}}
    if cold:
        tot = summary([r["total_s"] for _, r in cold])
        out["cold"]["measured_s"] = tot
        out["cold"]["loader_Bps_median"] = nbytes / tot["median"]
        out["cold"]["A_raw_device_rate"] = verdict(summary([e for e, _ in cold])["median"], tot["median"])
        out["cold"]["B_loader_probe_rest_conforming"] = sum(
            probe_rest_verdict(r)["verdict"] == "conforme" for _, r in cold)
    wt = summary([r["total_s"] for r in warm])
    rests = [probe_rest_verdict(r) for r in warm]
    out["warm"].update({"measured_s": wt, "loader_Bps_median": nbytes / wt["median"],
                        "A_raw_cached_rate": verdict(est_w, wt["median"]),
                        "B_loader_probe_rest": {"rel_error": summary([v["rel_error"] for v in rests]),
                                                "conforming": sum(v["verdict"] == "conforme" for v in rests)}})
    return out


def gpu_scenarios(a: argparse.Namespace, src: Path, scratch: Path, g: dict, ranges: dict, expected: dict,
                  verify_Bps: float, loader: dict, log: Callable[[str], None]) -> dict:
    """Calibration, tiède, chaud, froid (copie /J), purge, disque mécanique, décomposition.

    Deux estimations figées avant chaque essai : (A) débits bruts (non bufferisé ou cache) ;
    (B) débit utile du chargeur mmap mesuré sans GPU par ``cpu_disk_scenarios`` (``loader``).
    """
    h2d = run_spawn(_h2d_worker, (GIB,))["h2d_Bps"]
    out: dict[str, Any] = {"h2d_pageable_Bps": h2d, "scenarios": []}
    all_files = sorted({f for r in ranges.values() for f in range_files(g, *r)})
    _warm_files(src, all_files)
    cached = _probe_cached(src, all_files, a.probe_bytes)
    calib: dict[str, dict] = {}

    def trial(folder: Path, rng: tuple[int, int], verify: bool, hot_n: int = 0) -> dict:
        files = range_files(g, *rng)
        ver = {f: expected[f] for f in files} if verify else {}
        return run_spawn(_trial_worker, (str(folder), rng[0], rng[1], ver, time.perf_counter_ns(), hot_n))

    def init_of(t: dict) -> float:
        return t["spawn_s"] + t["import_s"] + t["cuda_init_s"]

    def total_of(t: dict) -> float:
        return init_of(t) + t["verify_s"] + t["load_s"] + t["warmup_s"]

    def record(name: str, state: PartitionState, key: str, rng: tuple[int, int], est: Any, runs: list[dict],
               extra: dict | None = None, est_b: Any = None) -> None:
        tot = [total_of(t) for t in runs]
        comp = {c: summary([t[c] for t in runs]) for c in ("spawn_s", "import_s", "verify_s", "cuda_init_s",
                                                            "load_s", "warmup_s")}
        nb = range_bytes(g, *rng)
        res = {"scenario": name, "state": state.value, "range_key": key, "range": list(rng), "bytes": nb,
               "estimate": est.as_dict(), "components_s": comp, "total_s": summary(tot),
               "load_Bps_median": nb / comp["load_s"]["median"],
               "median": verdict(est.total_s, summary(tot)["median"]),
               "runs_within_tolerance": sum(within_tolerance(est.total_s, x) for x in tot),
               "load_component": verdict(est.disk_to_device_s, comp["load_s"]["median"]),
               "component_errors": component_errors(est.as_dict(), comp)}
        if est_b is not None:
            res["estimate_B"] = est_b.as_dict()
            res["load_component_B"] = verdict(est_b.disk_to_device_s, comp["load_s"]["median"])
            res["component_errors_B"] = component_errors(est_b.as_dict(), comp)
            res["median_B"] = verdict(est_b.total_s, summary(tot)["median"])
            res["runs_within_tolerance_B"] = sum(within_tolerance(est_b.total_s, x) for x in tot)
        res.update(extra or {})
        out["scenarios"].append(res)
        log(f"{name} {key}: {res['median']['measured_s']:.2f} s, estimé {est.total_s:.2f} s")

    # Calibration init / warm-up (runs distincts, cache tiède) puis estimation figée.
    for key, rng in ranges.items():
        runs = [trial(src, rng, False) for _ in range(a.calib_n)]
        calib[key] = {"init_s": summary([init_of(t) for t in runs])["median"],
                      "init_spread_s": summary([init_of(t) for t in runs]),
                      "warmup_s": summary([t["warmup_s"] for t in runs])["median"], "n": a.calib_n}
    out["calibration"] = calib

    def rates(key: str, disk: float, verify: float = verify_Bps) -> ReadyRates:
        return ReadyRates(verify_Bps=verify, disk_Bps=disk, h2d_Bps=h2d, init_s=calib[key]["init_s"],
                          warmup_s=calib[key]["warmup_s"], model="serial")

    # Tiède (pages en standby) et chaud (CHARGÉ : forward de sonde après chargement).
    for key, rng in ranges.items():
        est = estimate_t_ready(range_bytes(g, *rng), PartitionState.EN_CACHE, rates(key, cached))
        est_b = estimate_t_ready(range_bytes(g, *rng), PartitionState.EN_CACHE, rates(key, loader["warm"]))
        runs = [trial(src, rng, False) for _ in range(a.warm_n)]
        record("tiede", PartitionState.EN_CACHE, key, rng, est, runs, est_b=est_b)
    for key, rng in ranges.items():
        t = trial(src, rng, False, hot_n=a.hot_n)
        est_w = estimate_t_ready(range_bytes(g, *rng), PartitionState.CHARGE, rates(key, cached), warmup_loaded=True)
        out["scenarios"].append({"scenario": "chaud", "state": "CHARGE", "range_key": key, "range": list(rng),
                                 "estimate_s": 0.0, "probe_forward_s": summary(t["hot_s"]),
                                 "first_forward": verdict(est_w.total_s, t["warmup_s"]),
                                 "note": "CHARGÉ et déjà exécuté : T_ready estimé 0 ; ±25 % non applicable"})

    # Froid : copie neuve /J par essai, contrôle de froid, avec et sans revérification.
    def cold_runs(folder_for: Callable[[int, list[str]], Path], cleanup: bool, key: str, reverify: bool,
                  n: int, label: str) -> None:
        rng = ranges[key]
        files = range_files(g, *rng)
        nb = range_bytes(g, *rng)
        vbytes = sum((src / f).stat().st_size for f in files)
        good, checks, ests, ests_b = [], [], [], []
        for i in range(n):
            folder = folder_for(i, files)
            try:
                dev = _probe_device(folder, files, a.probe_bytes)
                if reverify:  # le hachage lit le disque puis laisse les pages en cache pour le chargeur
                    r = rates(key, cached, verify=min(verify_Bps, dev))
                    est = estimate_t_ready(nb, PartitionState.EN_CACHE, r, reverify=True, verify_bytes=vbytes)
                    rb = rates(key, loader["warm"], verify=min(verify_Bps, dev))
                    est_b = estimate_t_ready(nb, PartitionState.EN_CACHE, rb, reverify=True, verify_bytes=vbytes)
                else:
                    est = estimate_t_ready(nb, PartitionState.EN_CACHE, rates(key, dev))
                    est_b = estimate_t_ready(nb, PartitionState.EN_CACHE, rates(key, loader["cold"]))
                before = perf_info()
                t = trial(folder, rng, reverify)
                after = perf_info()
                cls = "froid (revérification : chargeur depuis le cache)" if reverify else \
                    classify_cold(nb / t["load_s"], dev)
                checks.append({"device_Bps": dev, "estimate_total_s": est.total_s, "loader_Bps": nb / t["load_s"],
                               "cache_delta_bytes": _cache_delta(before, after), "class": cls})
                if cls != "cache chaud suspect":
                    good.append(t)
                    ests.append(est)
                    ests_b.append(est_b)
            finally:
                if cleanup:
                    shutil.rmtree(folder, ignore_errors=True)
        if good:
            mid = len(ests) // 2  # estimations médianes (chacune figée avant son essai)
            est = sorted(ests, key=lambda e: e.total_s)[mid]
            est_b = sorted(ests_b, key=lambda e: e.total_s)[mid]
            record(label, PartitionState.EN_CACHE, key, rng, est, good,
                   {"reverify": reverify, "cold_checks": checks, "verify_bytes": vbytes if reverify else 0},
                   est_b=est_b)
        else:
            out["scenarios"].append({"scenario": label, "range_key": key, "status": "non évalué",
                                     "reason": "aucun essai classé froid", "cold_checks": checks})

    def fresh_copy(base: Path) -> Callable[[int, list[str]], Path]:
        def make(i: int, files: list[str]) -> Path:
            dst = base / f"cold_{i}"
            shutil.rmtree(dst, ignore_errors=True)
            robocopy_unbuffered(src, dst, cold_copy_files(files, sorted(expected)))
            return dst
        return make

    for key in a.cold_ranges:
        cold_runs(fresh_copy(scratch), True, key, False, a.cold_n, "froid_copie")
    if a.cold_reverify:
        cold_runs(fresh_copy(scratch), True, a.cold_ranges[0], True, a.cold_n, "froid_copie_reverif")
    if a.purge_standby:
        def purged(i: int, files: list[str]) -> Path:
            purge_standby()
            return src
        cold_runs(purged, False, "full", False, a.cold_n, "froid_purge_source")
    if a.hdd_dir:
        cold_runs(fresh_copy(_scratch_ok(a.hdd_dir)), True, "full", False, 1, "froid_disque_mecanique")

    # Décomposition disque / H2D (cache tiède, synchronisation par tenseur : indicative).
    _warm_files(src, all_files)
    out["instrumented_warm"] = {k: run_spawn(_instrumented_worker, (str(src), range_names(g, *r)))
                                for k, r in ranges.items() if k in ("full", "slo")}
    out["cached_Bps"] = cached
    return out


def loader_rates(report: dict) -> dict[str, float]:
    """Débits médians du chargeur sans GPU (froid, tiède) d'un rapport T-048 ; refus explicite sinon."""
    cpu = report.get("cpu_disk") if isinstance(report, dict) else None
    try:
        rates = {"cold": cpu["cold"]["loader_Bps_median"], "warm": cpu["warm"]["loader_Bps_median"]}
    except (KeyError, TypeError):
        raise ValueError("rapport sans débit du chargeur froid et tiède : estimation (B) impossible") from None
    for k, v in rates.items():
        _positive_rate(f"loader_{k}_Bps", v)
    return rates


def slo_check(scenarios: list[dict]) -> dict:
    """v9 SLO : partition de ~10 Go en cache NVMe, T_ready ≤ 60 s (médiane des essais froids)."""
    res = {}
    for s in scenarios:
        if s.get("range_key") == "slo" and "total_s" in s:
            res[s["scenario"]] = {"median_s": s["total_s"]["median"], "max_s": s["total_s"]["max"],
                                  "bytes": s["bytes"], "ok": s["total_s"]["median"] <= SLO_S}
    return res


def light_provenance(folder: Path, scratch: Path, expected: dict) -> dict:
    """Matériel et logiciel, **après** les mesures froides ; empreintes reprises d'E2 (pas de rehachage)."""
    pi = perf_info() or {}
    gpu = _run(["nvidia-smi", "-i", "0", "--query-gpu=name,driver_version,pcie.link.gen.max,pcie.link.width.max",
                "--format=csv,noheader"])
    try:
        import safetensors
        import torch
        versions = {"torch": torch.__version__, "safetensors": safetensors.__version__}
    except ImportError:
        versions = {}
    return {"model": "Qwen2.5-7B-Instruct", "profile": "M1", "dtype": "BF16",
            "shards_sha256_source": "bench/results/e2_qwen_7b_rtx5090.json (revérifiées dans les essais reverif)",
            "shards_bytes": {f: (folder / f).stat().st_size for f in sorted(expected)},
            "source_volume": volume_info(folder), "scratch_volume": volume_info(scratch),
            "ram_bytes": pi.get("ram_bytes"), "admin": is_admin(), "services": service_states(),
            "gpu": gpu, "python": platform.python_version(), "platform": platform.platform(),
            "cpu": platform.processor(), **versions,
            "loader": "bench/e2_cuda_qwen.load_stage (HF eager, mmap + .to(cuda) pageable, séquentiel)"}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()) / "p2pinfer-t048")
    ap.add_argument("--out", type=Path, help="fichier JSON de sortie (UTF-8) ; défaut : stdout")
    ap.add_argument("--cpu-only", action="store_true", help="aucun GPU : disque, hachage, téléchargement")
    ap.add_argument("--purge-standby", action="store_true", help="admin requis ; refus explicite sinon")
    ap.add_argument("--hdd-dir", type=Path, help="dossier sur disque mécanique (~15 Go écrits)")
    ap.add_argument("--cold-n", type=int, default=3)
    ap.add_argument("--warm-n", type=int, default=10)
    ap.add_argument("--hot-n", type=int, default=30)
    ap.add_argument("--calib-n", type=int, default=5,
                    help="runs de calibration init/warm-up par plage (2 dans la session publiée du 2026-12-11)")
    ap.add_argument("--loader-history", type=Path,
                    help="rapport JSON d'une session antérieure : débits du chargeur pour l'estimation B "
                         "(défaut : passe CPU de la même session)")
    ap.add_argument("--cold-ranges", nargs="+", default=["slo", "full"], choices=["slo", "full", "half"])
    ap.add_argument("--no-cold-reverify", dest="cold_reverify", action="store_false")
    ap.add_argument("--probe-bytes", type=int, default=GIB)
    ap.add_argument("--download", nargs="*", default=["100e6:1GiB", "1e9:shard"],
                    help="débit:taille (taille = octets, 1GiB ou shard) ; vide pour sauter")
    a = ap.parse_args(argv)
    if min(a.cold_n, a.warm_n, a.calib_n) < 1 or a.hot_n < 1 or not MIB <= a.probe_bytes <= 8 * GIB:
        ap.error("répétitions ≥ 1 et --probe-bytes dans [1 Mio, 8 Gio]")
    if a.purge_standby:
        if a.cpu_only:
            ap.error("--purge-standby concerne les essais GPU")
        if not is_admin():
            ap.error("E_UNSUPPORTED : --purge-standby exige un processus administrateur "
                     "(SeProfileSingleProcessPrivilege) ; aucune purge tentée")
    scratch = _scratch_ok(a.scratch)
    if shutil.disk_usage(scratch).free < 40 * 10 ** 9:
        ap.error("moins de 40 Go libres sur --scratch")
    sys.stderr.reconfigure(encoding="utf-8")
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731

    expected = json.loads(E2_RESULT.read_text(encoding="utf-8"))["shards_sha256"]
    headers = {f: read_safetensors_header(a.folder / f) for f in sorted(expected)}
    g = layer_groups(headers)
    ranges = {"full": (0, QWEN_LAYERS), "slo": pick_range(g, SLO_BYTES), "half": (0, QWEN_LAYERS // 2)}
    report: dict[str, Any] = {
        "task": "T-048", "bench": "time-to-ready",
        "scope": "témoin Windows 11 (référence ADR-0005 : Ubuntu LTS) ; chemin load_stage HF ; loopback bridé",
        "ranges": {k: {"range": list(r), "bytes": range_bytes(g, *r), "files": range_files(g, *r)}
                   for k, r in ranges.items()},
        "cdc_6_5": CDC_6_5, "tolerance": TOLERANCE, "cold_factor": COLD_FACTOR,
        "cold_method": "copie neuve robocopy /J (E/S non bufferisées) par essai, hors dépôt ; contrôle : cache "
                       "système avant/après et débit chargeur ≤ 1,2 × débit non bufferisé",
    }
    cache0 = perf_info()
    probes: dict[str, Any] = {"sha256_ram_Bps": sha256_Bps(), "system_cache_start_bytes":
                              cache0["system_cache_bytes"] if cache0 else None}
    first = range_files(g, 0, 1)
    try:
        n, dt = unbuffered_read(a.folder / first[0], a.probe_bytes)
        probes["source_unbuffered_Bps"] = n / dt
    except (NotImplementedError, OSError) as exc:
        probes["source_unbuffered_Bps"] = {"status": "non évalué", "reason": exc.__class__.__name__}
    report["probes"] = probes
    log(f"sondes : {probes}")

    cpu_disk = cpu_disk_scenarios(a.folder, scratch, g, ranges["slo"], a.cold_n, a.warm_n, a.probe_bytes, log)
    report["cpu_disk"] = cpu_disk
    if a.cpu_only:
        report["gpu"] = {"status": "non évalué", "reason": "--cpu-only (GPU réservé par un autre banc)"}
    else:
        if a.loader_history:
            loader = loader_rates(json.loads(a.loader_history.read_text(encoding="utf-8")))
            report["loader_source_B"] = {"kind": "session antérieure", "file": a.loader_history.name, **loader}
        else:
            loader = loader_rates(report)
            report["loader_source_B"] = {"kind": "même session (passe CPU)", **loader}
        gpu = gpu_scenarios(a, a.folder, scratch, g, ranges, expected, probes["sha256_ram_Bps"], loader, log)
        report["gpu"] = gpu
        report["slo_10GB_nvme"] = slo_check(gpu["scenarios"])
    cmp_: dict[str, Any] = {"probe_vs_nvme_2_5GBps": (probes["source_unbuffered_Bps"] / CDC_6_5["nvme_Bps"]
                                                      if isinstance(probes["source_unbuffered_Bps"], float) else None)}
    if "loader_Bps_median" in cpu_disk["cold"]:
        lb = cpu_disk["cold"]["loader_Bps_median"]
        cmp_["cold_loader_vs_nvme_2_5GBps"] = lb / CDC_6_5["nvme_Bps"]
        cmp_["cdc_rate_on_slo_range"] = verdict(cpu_disk["bytes"] / CDC_6_5["nvme_Bps"],
                                                cpu_disk["cold"]["measured_s"]["median"])
    report["cdc_6_5_comparison"] = cmp_

    downloads = []
    for spec in a.download:
        rate_s, _, size_s = spec.partition(":")
        rate = float(rate_s)
        src_file = a.folder / first[0]
        size = (GIB if size_s == "1GiB" else src_file.stat().st_size if size_s == "shard" else int(size_s))
        d = download_scenario(src_file, size, rate, scratch, probe_bytes=max(16 * MIB, size // 64))
        log(f"téléchargement {rate:g} bit/s : {d['rest']['measured_s']:.1f} s")
        downloads.append(d)
    report["download_loopback"] = {"label": "simulation loopback bridée (seau à jetons) ; ni LAN ni WAN",
                                   "runs": downloads} if downloads else {"status": "non évalué", "reason": "sauté"}
    report["not_evaluated"] = NOT_EVALUATED + ([] if a.hdd_dir else [
        {"item": "disque mécanique", "reason": "--hdd-dir non fourni (écriture ~15 Go à autoriser)"}]) + \
        ([] if a.purge_standby else [{"item": "froid du disque source lui-même",
                                      "reason": "purge standby (admin) ou redémarrage requis"}])
    report["provenance"] = light_provenance(a.folder, scratch, expected)
    text = dump_compact(report)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    else:
        sys.stdout.reconfigure(encoding="utf-8")  # console Windows cp1252 : « ≤ », « É »…
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
