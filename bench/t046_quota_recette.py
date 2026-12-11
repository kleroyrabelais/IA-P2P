"""T-046 : recette des quotas CPU, RAM, VRAM et de l'arrêt local, par OS (CDC §5.3, §5.5, §16.5-6).

Seuils fixés avant la mesure (voir ``THRESHOLDS``) ; le rapport est un JSON compact (< 50 Ko)
sans prompt, token ni activation. Un scénario non mesurable ici est publié ``not_evaluated``
avec sa raison, jamais omis.

Exemples ::

    py bench/t046_quota_recette.py                       # Windows : CPU, RAM, arrêt (sans GPU)
    py bench/t046_quota_recette.py --gpu                 # + VRAM (b, c) et arrêt avec contexte CUDA
    py bench/t046_quota_recette.py --gpu --qwen-m1 H:/LLM/models/Qwen/Qwen2.5-7B-Instruct
                                  # VRAM (b, c) et arrêt rejoués sur un worker CUDA Qwen M1 réel
    systemd-run --user --scope -p Delegate=yes python3 bench/t046_quota_recette.py   # Linux

Le paquet ``p2pinfer`` est pris dans ``src/`` du dépôt. Sous Linux sans torch, seuls CPU, RAM et
la partie logique de la VRAM sont mesurés (le worker de développement exige torch).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench"))

from m1_common import dump_compact  # noqa: E402

from p2pinfer.errors import AdmissionError, ErrorCode, P2PError  # noqa: E402
from p2pinfer.host_quota import (  # noqa: E402
    STOP_STEPS, ConfinedProcess, QuotaSpec, VramGuard, capabilities, current_platform, nvidia_smi_probe,
)
from p2pinfer.memory import GIB, MIB, display_reserve, host_budget  # noqa: E402

SCHEMA_VERSION = 1
SECONDS = 2.0
THRESHOLDS = {
    "cpu_tolerance_points": 5.0,          # médiane ≤ plafond + 5 points
    "ram_cap_bytes": 512 * MIB,
    "ram_step_bytes": 64 * MIB,
    "ram_peak_tolerance": 0.05,           # Windows : pic du job ≤ plafond × 1,05 (charges hors commit)
    "vram_probe_period_s": 1.0,
    "vram_detect_max_periods": 2,         # détection ≤ 2 périodes de sonde (+ durée de la sonde)
    "vram_free_tolerance_bytes": 128 * MIB,
}

# Charge CPU : {n} fils sha256 démarrent ensemble (barrière), l'enfant écrit « go » quand la charge
# commence et « done <hachages> » quand elle finit. La fenêtre mesurée va de « go » à « done » :
# ni le démarrage de Python ni sa sortie n'entrent au dénominateur.
BUSY = ("import hashlib,threading,time\nb=bytes(1<<20)\nn={n}\nbar=threading.Barrier(n+1)\nc=[0]*n\n"
        "def w(i):\n bar.wait()\n t=time.monotonic()+{d}\n while time.monotonic()<t:\n  hashlib.sha256(b);c[i]+=1\n"
        "ts=[threading.Thread(target=w,args=(i,)) for i in range(n)]\n[t.start() for t in ts]\n"
        "bar.wait()\nprint('go',flush=True)\n[t.join() for t in ts]\nprint('done',sum(c),flush=True)\n")
ALLOC = ("import sys\nxs=[]\ntry:\n for i in range({steps}):\n  b=bytearray({chunk})\n"
         "  b[::4096]=b'\\x01'*len(range(0,len(b),4096))\n  xs.append(b)\n"
         "  print(len(xs)*{chunk}, flush=True)\n"
         "except MemoryError:\n print('memory_error', len(xs)*{chunk}, flush=True)\n sys.exit(3)\n")
CUDA_HOLDER = ("import sys,time,torch\nx=torch.empty({n},dtype=torch.uint8,device='cuda')\n"
               "torch.cuda.synchronize()\nprint('held', flush=True)\ntime.sleep(600)\n")
CUDA_ARENA = ("import sys,torch\nsys.path.insert(0,sys.argv[1])\n"
              "from p2pinfer.host_quota import cap_torch_allocator\ncap_torch_allocator({cap})\n"
              "a=torch.empty({inside},dtype=torch.uint8,device='cuda')\n"
              "try:\n b=torch.empty({beyond},dtype=torch.uint8,device='cuda')\n print('allocated')\n"
              "except torch.cuda.OutOfMemoryError:\n print('refused')\n"
              "print('alive', torch.cuda.memory_allocated()<= {cap})\n")
CUDA_HOG = ("import time,torch\nx=torch.empty({n},dtype=torch.uint8,device='cuda')\n"
            "torch.cuda.synchronize()\nprint(time.monotonic(), flush=True)\ntime.sleep({hold})\n")


# --- utilitaires --------------------------------------------------------------------------------

def dist(xs: list[float]) -> dict[str, float]:
    if not xs:
        return {}
    s = sorted(xs)
    if len(s) >= 2:
        q = statistics.quantiles(s, n=20, method="inclusive")
        q4 = statistics.quantiles(s, n=4, method="inclusive")
        p95, iqr = q[18], q4[2] - q4[0]
    else:
        p95, iqr = s[0], 0.0
    return {"n": len(s), "median": statistics.median(s), "p95": p95, "iqr": iqr, "min": s[0], "max": s[-1]}


def run_text(cmd: list[str], timeout: float = 10.0) -> Optional[str]:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def is_wsl() -> bool:
    return "microsoft" in platform.release().lower()


def host_info() -> dict[str, Any]:
    plat = current_platform()
    cpu, ram = platform.processor() or None, None
    if plat == "windows":
        import ctypes
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("t", "a", "tp", "ap", "tv", "av", "ae")]

        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            ram = ms.t
    elif plat == "linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    ram = int(line.split()[1]) * 1024
        except OSError:
            pass
    return {"cpu_model": cpu, "logical_cores": os.cpu_count(), "ram_total_bytes": ram}


def os_info() -> dict[str, Any]:
    plat = current_platform()
    return {"family": plat, "release": platform.release(), "build": platform.version(),
            "kernel": platform.release() if plat == "linux" else None, "wsl": is_wsl(),
            "python": platform.python_version()}


def gpu_info() -> dict[str, Any]:
    """Informations statiques par nvidia-smi (aucun contexte CUDA créé)."""
    raw = run_text(["nvidia-smi", "-i", "0", "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader,nounits"])
    info: dict[str, Any] = {"model": None, "vram_total_bytes": None, "driver": None, "cuda": None,
                            "torch": None, "display_reserve_bytes": None}
    if raw:
        name, total, driver = (v.strip() for v in raw.splitlines()[0].split(","))
        total_b = int(total) * MIB
        info.update(model=name, vram_total_bytes=total_b, driver=driver,
                    display_reserve_bytes=display_reserve(total_b))
    try:
        import torch  # import seul : pas d'initialisation CUDA

        info["torch"], info["cuda"] = torch.__version__, torch.version.cuda
    except ImportError:
        pass
    return info


def git_commit() -> Optional[str]:
    """HEAD du dépôt ; ``P2P_GIT_COMMIT`` sert quand git est absent (ex. WSL sur un worktree Windows)."""
    sha = run_text(["git", "-C", str(ROOT), "rev-parse", "HEAD"]) or os.environ.get("P2P_GIT_COMMIT")
    return sha if sha and len(sha) == 40 and all(c in "0123456789abcdef" for c in sha) else None


def git_dirty() -> Optional[bool]:
    """Le code suivi (``src``, ``bench``) diffère-t-il du commit mesuré ? ``None`` : git absent."""
    out = run_text(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no", "--", "src", "bench"])
    return None if out is None else bool(out)


def scenario(sid: str, resource: str, quota: Any, method: str, repeats: int, metrics: dict,
             threshold: Optional[str], verdict: str, limits: Optional[str] = None,
             reason: Optional[str] = None) -> dict:
    out = {"id": sid, "resource": resource, "quota": quota, "method": method, "repeats": repeats,
           "metrics": metrics, "threshold": threshold, "verdict": verdict, "limits_observed": limits}
    if reason:
        out["reason"] = reason
    return out


def not_evaluated(sid: str, resource: str, reason: str) -> dict:
    return scenario(sid, resource, None, "-", 0, {}, None, "not_evaluated", reason=reason)


# --- CPU ------------------------------------------------------------------------------------------

def cpu_run(cap: Optional[float], seconds: float, cores: int,
            sampler_period_s: Optional[float] = None) -> dict[str, Any]:
    """Une charge CPU confinée ; part mesurée entre les signaux « go » et « done » de l'enfant.

    ``share`` : CPU du conteneur pendant [go, done] / (durée × cœurs), les deux bornes lues par le
    parent (non confiné). ``share_spawn`` : ancienne mesure (du lancement à la fin du processus),
    gardée pour chiffrer son biais. ``samples`` (si ``sampler_period_s``) : (t depuis go, CPU du
    conteneur depuis go), pour l'analyse par fenêtre glissante.
    """
    samples: list[tuple[float, float]] = []
    with ConfinedProcess(QuotaSpec(cpu_percent=cap)) as cp:
        ts = time.perf_counter()
        p = cp.start([sys.executable, "-c", BUSY.format(d=seconds, n=cores)], stdout=subprocess.PIPE, text=True)
        stop = threading.Event()
        try:
            if p.stdout is None or p.stdout.readline().strip() != "go":
                raise RuntimeError("charge CPU : signal « go » absent")
            t0, c0 = time.perf_counter(), cp.stats().cpu_time_s
            th = None
            if sampler_period_s:
                def sample() -> None:
                    while not stop.is_set():
                        samples.append((time.perf_counter() - t0, cp.stats().cpu_time_s - c0))
                        stop.wait(sampler_period_s)
                th = threading.Thread(target=sample, daemon=True)
                th.start()
            done = p.stdout.readline().split()
            t1, c1 = time.perf_counter(), cp.stats().cpu_time_s
            stop.set()
            if th is not None:
                th.join()
            if len(done) != 2 or done[0] != "done" or not done[1].isdigit():
                raise RuntimeError("charge CPU : signal « done » absent")
            p.wait(timeout=120)
            te, ce = time.perf_counter(), cp.stats().cpu_time_s
        finally:
            stop.set()
            if p.poll() is None:
                p.kill()
                p.wait()
        st = cp.stats()
        mech = cp.mechanisms["cpu"]
    return {"share": 100.0 * (c1 - c0) / ((t1 - t0) * cores), "window_s": t1 - t0,
            "share_spawn": 100.0 * ce / ((te - ts) * cores), "hashes_per_s": int(done[1]) / (t1 - t0),
            "throttled": st.cpu_throttled, "mechanism": mech, "samples": samples}


def cpu_scenarios(repeats: int, caps: tuple[Optional[float], ...] = (None, 25.0, 50.0),
                  seconds: float = SECONDS, suffix: str = "") -> list[dict]:
    cores = os.cpu_count() or 1
    out = []
    for cap in caps:
        shares, throttled = [], []
        for _ in range(repeats):
            r = cpu_run(cap, seconds, cores)
            shares.append(r["share"])
            if r["throttled"] is not None:
                throttled.append(r["throttled"])
        m = dist(shares)
        if throttled:
            m["cpu_throttled_median"] = statistics.median(throttled)
        if cap is None:
            out.append(scenario(f"cpu_uncapped_reference{suffix}", "cpu", None,
                                f"{cores} fils sha256 pendant {seconds} s ; CPU du conteneur / (durée × cœurs), fenêtre du signal "
                                f"« go » de l'enfant (début de charge) à « done »",
                                repeats, m, "témoin sans plafond (pas de seuil)", "reference"))
        else:
            ok = m["median"] <= cap + THRESHOLDS["cpu_tolerance_points"]
            out.append(scenario(f"cpu_cap_{int(cap)}{suffix}", "cpu", {"cpu_percent": cap},
                                f"{cores} fils sha256 pendant {seconds} s ; CPU du conteneur / (durée × cœurs), fenêtre du signal "
                                f"« go » de l'enfant (début de charge) à « done »",
                                repeats, m, f"médiane ≤ {cap + THRESHOLDS['cpu_tolerance_points']} %",
                                "pass" if ok else "fail",
                                f"max observé {m['max']:.1f} % pour un plafond de {cap} %"))
    return out


# --- RAM ------------------------------------------------------------------------------------------

def ram_scenario(repeats: int) -> dict:
    cap, step = THRESHOLDS["ram_cap_bytes"], THRESHOLDS["ram_step_bytes"]
    plat = current_platform()
    peaks, reached, outcomes, ooms = [], [], [], []
    witness = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
    try:
        for _ in range(repeats):
            with ConfinedProcess(QuotaSpec(ram_bytes=cap)) as cp:
                p = cp.start([sys.executable, "-c", ALLOC.format(steps=2 * cap // step, chunk=step)],
                             stdout=subprocess.PIPE, text=True)
                out, _ = p.communicate(timeout=120)
                st = cp.stats()
            lines = out.split()
            last = int(lines[-1]) if lines and lines[-1].isdigit() else 0
            reached.append(last)
            peaks.append(st.peak_memory_bytes or 0)
            outcomes.append("memory_error" if p.returncode == 3 else
                            "oom_killed" if p.returncode in (-9, 137) else f"rc={p.returncode}")
            if st.oom_kills is not None:
                ooms.append(st.oom_kills)
        witness_alive = witness.poll() is None
    finally:
        witness.kill()
        witness.wait()
    tol = THRESHOLDS["ram_peak_tolerance"]
    if plat == "windows":
        ok = all(o == "memory_error" for o in outcomes) and max(peaks) <= cap * (1 + tol)
        thr = f"échec d'allocation (MemoryError) à chaque répétition et pic du job ≤ plafond × {1 + tol}"
    else:
        ok = all(o == "oom_killed" for o in outcomes) and all(k >= 1 for k in ooms) and max(peaks) <= cap
        thr = "worker tué par l'OOM du cgroup (oom_kill ≥ 1) à chaque répétition et memory.peak ≤ plafond"
    ok = ok and witness_alive
    m = {"peak_bytes": dist([float(p) for p in peaks]), "allocated_before_stop_bytes": dist([float(r) for r in reached]),
         "outcomes": {o: outcomes.count(o) for o in sorted(set(outcomes))},
         "sibling_alive": witness_alive}
    if ooms:
        m["oom_kill_median"] = statistics.median(ooms)
    return scenario("ram_cap_512mib", "ram", {"ram_bytes": cap},
                    f"enfant allouant par paliers de {step // MIB} Mio jusqu'à 2 × plafond, pages touchées",
                    repeats, m, thr, "pass" if ok else "fail",
                    f"pic max {max(peaks) / MIB:.1f} Mio pour un plafond de {cap // MIB} Mio")


# --- VRAM -----------------------------------------------------------------------------------------

def vram_logical_scenarios(gpu: dict) -> list[dict]:
    """(a) refus avant allocation et (d) réserve d'affichage : sonde nvidia-smi, aucun contexte CUDA."""
    total = gpu.get("vram_total_bytes")
    if not total:
        return [not_evaluated("vram_admission_refusal", "vram", "nvidia-smi indisponible"),
                not_evaluated("vram_display_reserve", "vram", "nvidia-smi indisponible")]
    reserve = display_reserve(total)
    budget = host_budget(total)
    guard = VramGuard(total, nvidia_smi_probe(0), period_s=THRESHOLDS["vram_probe_period_s"])
    over_code = None
    try:
        guard.admit("t046-over", budget + 1)
    except AdmissionError as e:
        over_code = e.code.value
    inside = guard.admit("t046-inside", budget // 2)
    second_code = None
    try:
        guard.admit("t046-second", budget - budget // 2 + 1)
    except AdmissionError as e:
        second_code = e.code.value
    guard.release(inside.lease_id)
    ok_a = over_code == second_code == ErrorCode.E_NO_CAPACITY.value
    a = scenario("vram_admission_refusal", "vram", {"budget_bytes": budget},
                 "VramGuard : bail > budget puis somme de baux > budget, sans contexte CUDA", 1,
                 {"over_budget": over_code, "sum_over_budget": second_code, "cuda_context_created": False},
                 "E_NO_CAPACITY avant toute allocation", "pass" if ok_a else "fail")
    expected = max(GIB, -(-total // 10))
    ok_d = reserve == expected and budget == total - reserve
    d = scenario("vram_display_reserve", "vram", None, "réserve = max(1 Gio, 10 % VRAM totale) ; budget = total − réserve",
                 1, {"vram_total_bytes": total, "display_reserve_bytes": reserve, "budget_bytes": budget},
                 "réserve = max(1 Gio, 10 %) exactement", "pass" if ok_d else "fail")
    return [a, d]


def vram_gpu_scenarios(gpu: dict, repeats: int) -> list[dict]:  # pragma: no cover - exige CUDA
    total = gpu["vram_total_bytes"]
    src = str(ROOT / "src")
    # (b) arène bornée
    outcomes = []
    for _ in range(repeats):
        r = subprocess.run([sys.executable, "-c", CUDA_ARENA.format(cap=1 * GIB, inside=512 * MIB, beyond=GIB), src],
                           capture_output=True, text=True, timeout=300)
        outcomes.append(" ".join(r.stdout.split()) if r.returncode == 0 else f"rc={r.returncode}")
    ok_b = all(o == "refused alive True" for o in outcomes)
    b = scenario("vram_bounded_arena", "vram", {"allocator_cap_bytes": GIB},
                 "set_per_process_memory_fraction(1 Gio) ; 512 Mio puis 1 Gio de plus", repeats,
                 {"outcomes": {o: outcomes.count(o) for o in sorted(set(outcomes))}},
                 "OutOfMemoryError attrapée (refus), processus vivant", "pass" if ok_b else "fail",
                 "contexte CUDA et workspace cuBLAS hors borne de l'allocateur")
    # (c) pression externe
    period = THRESHOLDS["vram_probe_period_s"]
    reserve = display_reserve(total)
    latencies, refused, cleared = [], [], []
    for _ in range(repeats):
        guard = VramGuard(total, nvidia_smi_probe(0), period_s=period)
        base = guard.check()
        if base.pressure:
            return [b, not_evaluated("vram_external_pressure", "vram",
                                     "pression déjà présente avant l'essai (VRAM occupée par un autre processus)")]
        hog_bytes = max(GIB, reserve - (base.external_bytes or 0) + GIB)
        guard.start()
        hog = subprocess.Popen([sys.executable, "-c", CUDA_HOG.format(n=hog_bytes, hold=4 * period + 2)],
                               stdout=subprocess.PIPE, text=True)
        try:
            t_alloc = float(hog.stdout.readline())
            deadline = time.monotonic() + 10 * period
            while not guard.state.pressure and time.monotonic() < deadline:
                time.sleep(0.01)
            if guard.state.pressure and guard.state.since is not None:
                latencies.append(max(0.0, guard.state.since - t_alloc))
            try:
                guard.admit("t046-pressure", MIB)
                refused.append(False)
            except AdmissionError as e:
                refused.append(e.code is ErrorCode.E_NO_CAPACITY)
        finally:
            hog.kill()
            hog.wait()
            hog.stdout.close()
        deadline = time.monotonic() + 10 * period
        while guard.state.pressure and time.monotonic() < deadline:
            time.sleep(0.05)
        cleared.append(not guard.state.pressure)
        guard.stop()
    limit = THRESHOLDS["vram_detect_max_periods"] * period
    ok_c = (len(latencies) == repeats and max(latencies) <= limit + 0.5 and all(refused) and all(cleared))
    c = scenario("vram_external_pressure", "vram", {"probe_period_s": period},
                 "2e processus CUDA dépassant la réserve ; sonde nvidia-smi", repeats,
                 {"detect_latency_s": dist(latencies), "admissions_refused": sum(refused),
                  "pressure_cleared": sum(cleared)},
                 f"détection ≤ {limit} s (+ 0,5 s de durée de sonde), refus E_NO_CAPACITY, levée après départ",
                 "pass" if ok_c else "fail")
    return [b, c]


def vram_commit_scenario(repeats: int) -> dict:  # pragma: no cover - exige CUDA sous Windows
    """Windows (WDDM) : les allocations device sont-elles imputées au commit du Job Object ?"""
    sizes = (0, 1, 4)
    peaks: dict[int, list[int]] = {n: [] for n in sizes}
    base: list[int] = []
    for _ in range(repeats):
        with ConfinedProcess(QuotaSpec(ram_bytes=64 * GIB)) as cp:
            p = cp.start([sys.executable, "-c", "import torch"], stdout=subprocess.DEVNULL)
            p.wait(timeout=120)
            base.append(cp.stats().peak_memory_bytes or 0)
        for n in sizes:
            code = (f"import torch\nx=torch.empty({n * GIB} or 1,dtype=torch.uint8,device='cuda')\n"
                    "torch.cuda.synchronize()\n")
            with ConfinedProcess(QuotaSpec(ram_bytes=64 * GIB)) as cp:
                p = cp.start([sys.executable, "-c", code], stdout=subprocess.DEVNULL)
                if p.wait(timeout=120) != 0:
                    return not_evaluated("vram_commit_accounting", "vram", "allocation CUDA échouée hors quota")
                peaks[n].append(cp.stats().peak_memory_bytes or 0)
    med = {n: statistics.median(v) for n, v in peaks.items()}
    slope = (med[4] - med[1]) / (3 * GIB)
    ctx = med[0] - statistics.median(base)
    # Contre-épreuve : 1 Gio device sous un plafond RAM de 2 Gio doit échouer si l'imputation est réelle.
    code = f"import torch\nx=torch.empty({GIB},dtype=torch.uint8,device='cuda')\ntorch.cuda.synchronize()\n"
    with ConfinedProcess(QuotaSpec(ram_bytes=2 * GIB)) as cp:
        p = cp.start([sys.executable, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        refused_under_cap = p.wait(timeout=120) != 0
    ok = 0.95 <= slope <= 1.05 and refused_under_cap
    return scenario("vram_commit_accounting", "vram", {"ram_bytes_probe": 64 * GIB},
                    "pic du job : import torch seul, puis 0/1/4 Gio device ; pente (4−1)/3 Gio ; "
                    "contre-épreuve 1 Gio device sous plafond RAM 2 Gio", repeats,
                    {"import_torch_peak_bytes": statistics.median(base),
                     "peak_bytes_by_device_gib": {str(n): med[n] for n in sizes},
                     "commit_per_device_byte": round(slope, 4), "cuda_context_commit_bytes": ctx,
                     "device_alloc_refused_under_2gib_ram_cap": refused_under_cap},
                    "caractérisation : pente ≈ 1 (± 5 %) et refus sous plafond", "pass" if ok else "fail",
                    "sous WDDM la VRAM allouée est imputée 1:1 au commit du job : ram_bytes borne RAM + VRAM ; "
                    "dimensionner ram_bytes ≥ RAM hôte + VRAM + contexte CUDA")


# --- arrêt local ----------------------------------------------------------------------------------

def stop_scenario(repeats: int, use_gpu: bool) -> tuple[dict, Optional[dict]]:
    try:
        import torch  # noqa: F401  (le worker de développement exige torch)
        from p2pinfer.model import ModelConfig
        from p2pinfer.pipeline_client import PipelineClient, PipelineConfig
        from p2pinfer.sampling import SamplingParams
        from p2pinfer.worker import launch_worker
    except ImportError as e:
        return (not_evaluated("local_stop", "stop", f"worker indisponible ({e.name} absent)"), None)
    import socket

    cfg, seed = ModelConfig(), 7
    # Sous Windows (WDDM), la VRAM du détenteur CUDA est imputée au commit du job (voir
    # vram_commit_accounting) : le plafond RAM couvre alors worker + contexte + 1 Gio device.
    quota = QuotaSpec(cpu_percent=50, ram_bytes=(8 if use_gpu else 4) * GIB)
    per_step: dict[str, list[float]] = {s: [] for s in STOP_STEPS}
    totals, roundtrips, complete, orphans, ports_closed, vram_ok = [], [], 0, 0, 0, []
    vram_deltas: list[float] = []
    free_before = None
    probe = nvidia_smi_probe(0) if use_gpu else None
    for _ in range(repeats):
        wp = launch_worker(seed, 0, cfg.n_layers, quota=quota)
        holder_pid = None
        try:
            if use_gpu:  # pragma: no cover - exige CUDA
                free_before = probe().free_bytes
                holder = wp.container._backend.popen(  # même conteneur que le worker
                    [sys.executable, "-c", CUDA_HOLDER.format(n=GIB)], stdout=subprocess.PIPE, text=True)
                holder_pid = holder.pid
                assert holder.stdout.readline().strip() == "held"
            started, stop_flag = threading.Event(), threading.Event()

            def load() -> None:
                try:
                    with PipelineClient(PipelineConfig.for_local_model(cfg, seed, wp.port, timeout_s=20)) as c:
                        while not stop_flag.is_set():
                            c.generate([1, 2, 3], 100, SamplingParams(temperature=0.0),
                                       on_token=lambda i, t: started.set())
                except P2PError:
                    pass
                finally:
                    started.set()

            th = threading.Thread(target=load, daemon=True)
            th.start()
            started.wait(20)
            rep = wp.local_stop()
            stop_flag.set()
            th.join(20)
        finally:
            wp.stop()
        complete += rep["complete"]
        roundtrips.append(rep["drain_roundtrip_ms"])
        totals.append(sum(s["duration_ms"] for s in rep["steps"]))
        for s in rep["steps"]:
            per_step[s["step"]].append(s["duration_ms"])
        orphans += int(rep.get("container_active_processes") or 0)
        try:
            socket.create_connection((wp.host, wp.port), timeout=1).close()
        except OSError:
            ports_closed += 1
        if use_gpu:  # pragma: no cover - exige CUDA
            time.sleep(0.5)
            free_after = probe().free_bytes
            vram_deltas.append(float(free_after - free_before))
            vram_ok.append(abs(free_after - free_before) <= THRESHOLDS["vram_free_tolerance_bytes"])
    steps = [{"step": s, **{k: v for k, v in dist(per_step[s]).items() if k in ("median", "p95", "iqr")}}
             for s in STOP_STEPS]
    steps = [{"step": s["step"], "median_ms": s["median"], "p95_ms": s["p95"], "iqr_ms": s["iqr"]} for s in steps]
    vram_released: Any = all(vram_ok) if use_gpu else None
    local = {"repeats": repeats, "steps": steps, "total_ms": dist(totals), "drain_roundtrip_ms": dist(roundtrips),
             "complete": complete, "orphans": orphans, "ports_closed": ports_closed,
             "vram_released": vram_released,
             "vram_free_delta_bytes": dist(vram_deltas) if use_gpu else None,
             "gpu_context_holder": bool(use_gpu)}
    ok = complete == repeats and orphans == 0 and ports_closed == repeats and vram_released in (True, None)
    sc = scenario("local_stop", "stop", quota.to_dict(),
                  "worker de dev sous quota en génération continue ; drain (1-3) puis destruction du conteneur (4)",
                  repeats, {"total_ms": dist(totals), "complete": complete, "orphans": orphans,
                            "ports_closed": ports_closed},
                  "4 étapes complètes, 0 orphelin, port fermé à chaque répétition ; distribution publiée (aucune "
                  "promesse de durée)", "pass" if ok else "fail",
                  "détenteur CUDA (1 Gio) dans le même conteneur que le worker" if use_gpu
                  else "sans détenteur de contexte CUDA (GPU réservé à un autre banc)")
    return sc, local


# --- worker CUDA Qwen M1 réel (launch_worker) -----------------------------------------------------

PREFLIGHT_MARGIN_BYTES = 384 * MIB


def gpu_preflight(gpu: dict) -> Optional[str]:
    """Raison de ne pas lancer un worker M1, ou ``None`` si le GPU est libre.

    Deux contrôles : processus de calcul déclarés par ``nvidia-smi`` et VRAM utilisée au-delà de
    la réserve d'affichage, au minimum sur 5 s (sous WDDM un processus de calcul peut ne pas être
    listé « C »).
    """
    import t046_vram_worker as vw
    busy = vw.gpu_busy()
    if busy:
        return busy
    probe, used = nvidia_smi_probe(0), []
    for _ in range(10):                  # le bureau WDDM fluctue : seule une occupation durable refuse
        s = probe()
        used.append(s.total_bytes - s.free_bytes)
        time.sleep(0.5)
    # Marge : la part du worker hors allocateur et hors contexte mesuré (workspace cuBLAS, ~0,1-0,3 Gio)
    # compte comme externe pour sa sonde ; un bureau juste sous la réserve le mettrait en pression.
    if min(used) > display_reserve(s.total_bytes) - PREFLIGHT_MARGIN_BYTES:
        return (f"VRAM du bureau trop proche de la réserve d'affichage ({min(used) // MIB} Mio utilisés au "
                f"minimum sur 5 s, réserve {display_reserve(s.total_bytes) // MIB} Mio)")
    return None


def m1_quota() -> tuple[int, Optional[int]]:
    """Arène (poids [0, 28) + une session pleine) et plancher RAM Windows correspondant."""
    import t046_vram_worker as vw
    from p2pinfer.vram_arena import m1_stage_weight_bytes
    vram = m1_stage_weight_bytes(0, 28) + vw.KV_ROOM
    return vram, vw.windows_floor(vram)


M1_PARTITION_NOTE = ("partition [0, 28) : une partition partielle exige un second worker sur le même GPU, "
                     "compté comme VRAM externe par la sonde (pression permanente)")


def refusal_kind(exc: P2PError) -> str:
    """Code et cause d'un refus : « pressure » (sonde), « arena » (bail KV hors arène), « other »."""
    if exc.code is not ErrorCode.E_NO_CAPACITY:
        return exc.code.value
    msg = str(exc)
    if "pression VRAM" in msg:
        return "E_NO_CAPACITY:pressure"
    return "E_NO_CAPACITY:arena" if ("disponible" in msg or "budget total" in msg) else "E_NO_CAPACITY:other"


def try_open_kind(cfg, max_context: int) -> Optional[str]:
    """``None`` si la session est admise (1 jeton lu puis annulée), sinon :func:`refusal_kind`."""
    import t046_vram_worker as vw
    from p2pinfer.pipeline_client import PipelineClient
    from p2pinfer.sampling import SamplingParams
    try:
        with PipelineClient(cfg) as c:
            it = c.iter_tokens(vw.PROMPT, max_context - len(vw.PROMPT) + 1, SamplingParams(temperature=0.0))
            try:
                next(it)
            finally:
                it.close()
    except P2PError as e:
        return refusal_kind(e)
    return None


def wait_admissible(cfg, max_context: int, wait_s: float) -> tuple[Optional[str], int]:
    """Réessaie l'ouverture tant que le refus vient de la pression ou d'une libération en cours.

    Le bureau WDDM de ce banc fluctue autour de la réserve d'affichage : une pression passagère
    n'est pas un échec de l'arène ; le nombre de refus pour pression est publié.
    """
    deadline, pressure = time.monotonic() + wait_s, 0
    while True:
        kind = try_open_kind(cfg, max_context)
        pressure += int(kind == "E_NO_CAPACITY:pressure")
        if kind is None or not kind.startswith("E_NO_CAPACITY") or time.monotonic() > deadline:
            return kind, pressure
        time.sleep(0.2)


def m1_admission_trials(wp, repeats: int) -> dict[str, Any]:  # pragma: no cover - exige CUDA + M1
    """(b) A tenue (4096), B refusée pour capacité d'arène (pas pour pression), B réadmise après A."""
    import t046_vram_worker as vw
    from p2pinfer.pipeline_client import PipelineClient
    from p2pinfer.sampling import SamplingParams
    cfg = vw.client_config(wp.port)
    refused, after, pressure, errors = [], [], 0, []
    for _ in range(repeats):
        kind, n = wait_admissible(cfg, 8, 60)           # pas de pression au départ de l'essai
        pressure += n
        if kind is not None:
            errors.append(kind)
            continue
        try:
            holder = PipelineClient(cfg)
            holder.connect()
            it = holder.iter_tokens(vw.PROMPT, vw.FULL_CONTEXT - len(vw.PROMPT) + 1, SamplingParams(temperature=0.0))
            next(it)                                    # A admise : KV de 4096 réservé
        except P2PError as e:
            errors.append(refusal_kind(e))
            holder.close()
            continue
        try:
            kind, t_b = try_open_kind(cfg, vw.FULL_CONTEXT), time.monotonic()
            while kind == "E_NO_CAPACITY:pressure" and time.monotonic() - t_b < 60:   # cause ambiguë : rejouée
                pressure += 1
                time.sleep(0.2)
                kind = try_open_kind(cfg, vw.FULL_CONTEXT)
            refused.append(kind)
        finally:
            it.close()
            holder.close()
        kind, n = wait_admissible(cfg, vw.FULL_CONTEXT, 60)
        pressure += n
        after.append(kind)
    ok = (len(refused) == repeats and all(r == "E_NO_CAPACITY:arena" for r in refused)
          and all(r is None for r in after))
    return {"second_session_refused": {str(r): refused.count(r) for r in set(refused)},
            "admitted_after_release": after.count(None), "pressure_refusals_retried": pressure,
            "trial_errors": {e: errors.count(e) for e in set(errors)}, "pass": ok}


def m1_pressure_trials(wp, repeats: int) -> dict[str, Any]:  # pragma: no cover - exige CUDA + M1
    """(c) VRAM externe au-delà de la réserve : refus pour pression, puis admission rétablie."""
    import t046_vram_worker as vw
    cfg = vw.client_config(wp.port)
    hog_bytes = display_reserve(nvidia_smi_probe(0)().total_bytes) + GIB
    latencies, refused, clear_s, cleared, errors, pre = [], [], [], 0, [], 0
    for _ in range(repeats):
        kind, n = wait_admissible(cfg, 8, 60)      # départ sans pression (bureau WDDM fluctuant)
        pre += n
        if kind is not None:
            errors.append(kind)
            continue
        # Processus externe : le banc ne garde aucun contexte CUDA (il compterait comme externe).
        hog = subprocess.Popen([sys.executable, "-c", CUDA_HOG.format(n=hog_bytes, hold=60)],
                               stdout=subprocess.PIPE, text=True)
        try:
            t0 = float(hog.stdout.readline())       # monotonic système (QPC) : comparable entre processus
        except ValueError:
            hog.kill()
            hog.wait()
            hog.stdout.close()
            errors.append("hog_failed")
            continue
        kind = try_open_kind(cfg, 8)
        while kind is None and time.monotonic() - t0 < 10 * THRESHOLDS["vram_probe_period_s"]:
            time.sleep(0.05)
            kind = try_open_kind(cfg, 8)
        latencies.append(time.monotonic() - t0)
        refused.append(kind)
        hog.kill()
        hog.wait()
        hog.stdout.close()
        t1 = time.monotonic()
        kind = try_open_kind(cfg, 8)
        while kind is not None and time.monotonic() - t1 < 10.0:
            time.sleep(0.1)
            kind = try_open_kind(cfg, 8)
        cleared += int(kind is None)
        clear_s.append(time.monotonic() - t1)
    limit = THRESHOLDS["vram_detect_max_periods"] * THRESHOLDS["vram_probe_period_s"] + 0.5
    ok = (len(refused) == repeats and all(r == "E_NO_CAPACITY:pressure" for r in refused)
          and cleared == repeats and bool(latencies) and max(latencies) <= limit)
    return {"hog_bytes": hog_bytes, "refusal_latency_s": dist(latencies),
            "refused": {str(r): refused.count(r) for r in set(refused)}, "cleared": cleared,
            "clear_latency_s": dist(clear_s), "pressure_before_trial_retried": pre,
            "trial_errors": {e: errors.count(e) for e in set(errors)}, "pass": ok}


def m1_vram_scenarios(weights: str, repeats: int) -> list[dict]:  # pragma: no cover - exige CUDA + M1
    """(b) arène bornée et (c) pression externe dans un worker CUDA Qwen M1 lancé par launch_worker."""
    import t046_vram_worker as vw
    vram, floor = m1_quota()
    quota = {"vram_bytes": vram, "ram_bytes": floor}
    t0 = time.monotonic()
    wp = vw.launch(weights, 0, 28, vram, floor)
    ready_s = time.monotonic() - t0
    try:
        arena = wp.ready["vram"]
        b = m1_admission_trials(wp, repeats)
        alive_b = wp.proc.poll() is None
        c = m1_pressure_trials(wp, repeats)
        alive_c = wp.proc.poll() is None
        peak = wp.container.stats().peak_memory_bytes if wp.container is not None else None
        stop = wp.local_stop()
    finally:
        wp.stop()
    arena_m = {k: arena[k] for k in ("arena_bytes", "loaded_bytes", "kv_capacity_bytes", "allocator_fraction",
                                     "context_bytes", "context_source")}
    ok_b = b["pass"] and alive_b and stop["complete"]
    sb = scenario("vram_bounded_arena", "vram", quota,
                  "worker CUDA Qwen M1 (launch_worker, Job Object) ; arène = poids + 1 session de 4096 ; "
                  "session A tenue, session B demandée, puis B après libération de A", repeats,
                  {"arena": arena_m, "ready_s": round(ready_s, 1),
                   "second_session_refused": b["second_session_refused"],
                   "admitted_after_release": b["admitted_after_release"], "worker_alive": alive_b,
                   "pressure_refusals_retried": b["pressure_refusals_retried"], "trial_errors": b["trial_errors"],
                   "peak_job_commit_bytes": peak, "kv_reserved_after_drain_bytes": stop["kv_reserved_bytes"]},
                  "B refusée E_NO_CAPACITY par l'arène (pas par la pression) à chaque essai, réadmise après "
                  "libération, worker vivant", "pass" if ok_b else "fail", M1_PARTITION_NOTE)
    limit = THRESHOLDS["vram_detect_max_periods"] * THRESHOLDS["vram_probe_period_s"] + 0.5
    ok_c = c["pass"] and alive_c
    sc = scenario("vram_external_pressure", "vram", {**quota, "probe_period_s": THRESHOLDS["vram_probe_period_s"]},
                  "processus CUDA externe (réserve + 1 Gio) pendant que le worker M1 sert ; latence = allocation "
                  "externe → 1er refus pour pression d'une ouverture de session", repeats,
                  {**{k: v for k, v in c.items() if k != "pass"}, "worker_alive": alive_c},
                  f"refus E_NO_CAPACITY pour pression ≤ {limit} s à chaque essai, admission rétablie ≤ 10 s "
                  "après départ, worker vivant", "pass" if ok_c else "fail",
                  "latence incluant l'ouverture de session côté client")
    return [sb, sc]


def stop_steps(per_step: dict[str, list[float]]) -> list[dict]:
    out = []
    for s in STOP_STEPS:
        d = dist(per_step[s])
        out.append({"step": s, "median_ms": d["median"], "p95_ms": d["p95"], "iqr_ms": d["iqr"]})
    return out


def m1_stop_scenario(weights: str, repeats: int) -> tuple[dict, dict]:  # pragma: no cover - CUDA + M1
    """Arrêt local en 4 étapes d'un worker CUDA portant les poids M1, en génération continue."""
    import socket

    import t046_vram_worker as vw
    from p2pinfer.pipeline_client import PipelineClient
    from p2pinfer.sampling import SamplingParams

    vram, floor = m1_quota()
    quota = QuotaSpec(ram_bytes=floor, vram_bytes=vram)
    probe = nvidia_smi_probe(0)
    tol = THRESHOLDS["vram_free_tolerance_bytes"]
    per_step: dict[str, list[float]] = {s: [] for s in STOP_STEPS}
    totals, roundtrips, deltas, release_s, kv_after = [], [], [], [], []
    complete = orphans = ports_closed = released = generating = 0
    for _ in range(repeats):
        free_before = probe().free_bytes
        wp = vw.launch(weights, 0, 28, vram, floor)
        try:
            tokens, stop_flag = [0], threading.Event()

            def load() -> None:
                while not stop_flag.is_set():
                    try:
                        with PipelineClient(vw.client_config(wp.port)) as c:
                            while not stop_flag.is_set():
                                c.generate(vw.PROMPT, 256, SamplingParams(temperature=0.0),
                                           on_token=lambda i, t: tokens.__setitem__(0, tokens[0] + 1))
                    except P2PError as e:   # pression passagère du bureau : réessai ; sinon fin
                        if refusal_kind(e) != "E_NO_CAPACITY:pressure" or stop_flag.wait(0.2):
                            return
                    except OSError:
                        return

            th = threading.Thread(target=load, daemon=True)
            th.start()
            deadline = time.monotonic() + 60
            while tokens[0] < 4 and th.is_alive() and time.monotonic() < deadline:
                time.sleep(0.01)
            generating += int(tokens[0] >= 4 and th.is_alive())
            rep = wp.local_stop()
            stop_flag.set()
            th.join(30)
        finally:
            wp.stop()
        complete += int(rep["complete"])
        roundtrips.append(rep["drain_roundtrip_ms"])
        totals.append(sum(s["duration_ms"] for s in rep["steps"]))
        for s in rep["steps"]:
            per_step[s["step"]].append(s["duration_ms"])
        orphans += int(rep.get("container_active_processes") or 0)
        kv_after.append(rep["kv_reserved_bytes"])
        try:
            socket.create_connection((wp.host, wp.port), timeout=1).close()
        except OSError:
            ports_closed += 1
        # Libération WDDM asynchrone : sondée jusqu'à 10 s. Critère unilatéral (VRAM libre revenue au
        # moins à l'avant-lancement − tolérance) : le bureau peut rendre de la VRAM pendant l'essai.
        t0 = time.monotonic()
        delta = probe().free_bytes - free_before
        while delta < -tol and time.monotonic() - t0 < 10:
            time.sleep(0.1)
            delta = probe().free_bytes - free_before
        deltas.append(float(delta))
        release_s.append(time.monotonic() - t0)
        released += int(delta >= -tol)
    local = {"repeats": repeats, "steps": stop_steps(per_step), "total_ms": dist(totals),
             "drain_roundtrip_ms": dist(roundtrips), "complete": complete, "orphans": orphans,
             "ports_closed": ports_closed, "vram_released": released == repeats,
             "vram_free_delta_bytes": dist(deltas), "gpu_context_holder": True}
    ok = (complete == repeats and orphans == 0 and ports_closed == repeats and released == repeats
          and generating == repeats and all(k == 0 for k in kv_after))
    sc = scenario("local_stop_m1_cuda", "stop", quota.to_dict(),
                  "worker CUDA Qwen M1 [0, 28) sous quota (launch_worker) en génération continue ; drain (1-3) "
                  "puis destruction du Job Object (4) ; VRAM libre comparée à l'avant-lancement", repeats,
                  {"total_ms": dist(totals), "complete": complete, "orphans": orphans,
                   "ports_closed": ports_closed, "vram_released": released, "generating_at_stop": generating,
                   "kv_reserved_after_drain_max_bytes": max(k or 0 for k in kv_after),
                   "vram_release_wait_s": dist(release_s)},
                  f"4 étapes complètes, 0 orphelin, port fermé, VRAM libre ≥ avant-lancement − {tol // MIB} Mio à chaque "
                  "essai ; distribution publiée (aucune promesse de durée)", "pass" if ok else "fail",
                  f"poids M1 ≈ {vram // GIB} Gio d'arène ; {M1_PARTITION_NOTE}")
    return sc, local


# --- rapport --------------------------------------------------------------------------------------

def label(osd: dict, gpu: dict) -> str:
    fam = osd["family"]
    if fam == "windows":
        fam += osd["release"]
    elif osd["wsl"]:
        fam += "-wsl2"
    g = (gpu.get("model") or "nogpu").lower().replace("nvidia", "").replace("geforce", "").replace(" ", "")
    return f"{fam}_{g}"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--ram-repeats", type=int, default=10)
    ap.add_argument("--gpu-repeats", type=int, default=10)
    ap.add_argument("--only", default="cpu,ram,vram,stop")
    ap.add_argument("--gpu", action="store_true", help="scénarios qui chargent le GPU (VRAM b, c ; arrêt CUDA)")
    ap.add_argument("--qwen-m1", default=None, metavar="POIDS",
                    help="avec --gpu : VRAM (b, c) et arrêt rejoués sur un worker CUDA Qwen M1 réel")
    ap.add_argument("--m1-repeats", type=int, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.qwen_m1 and not a.gpu:
        ap.error("--qwen-m1 exige --gpu")
    if a.qwen_m1 and not Path(a.qwen_m1, "config.json").is_file():
        ap.error("--qwen-m1 : dossier de poids M1 introuvable")
    if not 1 <= a.repeats <= 1000:
        ap.error("--repeats hors de [1, 1000]")
    only = set(a.only.split(","))
    osd, gpu = os_info(), gpu_info()
    plat = osd["family"]
    caps = capabilities(plat)
    scenarios: list[dict] = []
    not_eval: list[dict] = []
    local = local_m1 = None
    m1_busy = gpu_preflight(gpu) if a.qwen_m1 and gpu.get("model") else None
    m1 = bool(a.qwen_m1) and m1_busy is None
    if "cpu" in only:
        scenarios += cpu_scenarios(a.repeats)
        # caractérisation : même plafond sur une charge plus longue (convergence du plafond)
        scenarios += cpu_scenarios(max(1, a.repeats // 6), caps=(25.0, 50.0), seconds=10.0, suffix="_10s")
    if "ram" in only:
        scenarios.append(ram_scenario(a.ram_repeats))
    if "vram" in only:
        scenarios += vram_logical_scenarios(gpu)
        if m1:
            scenarios += m1_vram_scenarios(a.qwen_m1, a.m1_repeats)
            if plat == "windows":
                scenarios.append(vram_commit_scenario(max(1, a.gpu_repeats // 2)))
        elif m1_busy:
            scenarios += [not_evaluated("vram_bounded_arena", "vram", m1_busy),
                          not_evaluated("vram_external_pressure", "vram", m1_busy)]
        elif a.gpu and gpu.get("model") and gpu.get("torch"):
            scenarios += vram_gpu_scenarios(gpu, a.gpu_repeats)
            if plat == "windows":
                scenarios.append(vram_commit_scenario(max(1, a.gpu_repeats // 2)))
        else:
            why = ("GPU réservé à un banc parallèle : relancer avec --gpu" if gpu.get("torch")
                   else "torch absent de cet environnement")
            scenarios += [not_evaluated("vram_bounded_arena", "vram", why),
                          not_evaluated("vram_external_pressure", "vram", why)]
    if "stop" in only:
        sc, local = stop_scenario(a.repeats, a.gpu and bool(gpu.get("torch")))
        scenarios.append(sc)
        if m1:
            sc, local_m1 = m1_stop_scenario(a.qwen_m1, a.m1_repeats)
            scenarios.append(sc)
        elif m1_busy:
            scenarios.append(not_evaluated("local_stop_m1_cuda", "stop", m1_busy))
    if not a.gpu:
        not_eval.append({"scope": "local_stop.vram_released", "reason": "sans --gpu : pas de contexte CUDA détenu"})
    not_eval += [
        {"scope": "linux_native", "reason": "Ubuntu LTS natif (ADR-0005) non disponible ; WSL2 a un GPU paravirtualisé "
                                            "(dxgkrnl) et une gestion mémoire/OOM différente"},
        {"scope": "windows_other_versions", "reason": "seul Windows 11 (build de ce banc) mesuré"},
        {"scope": "macos", "reason": "hors périmètre CUDA"},
        {"scope": "network_quota", "reason": "§16.5-6 : hors libellé de T-046 (pacer applicatif à recetter à part)"},
        {"scope": "temperature_quota", "reason": "§16.5-6 : hors libellé de T-046 (gouverneur §5.4 non implémenté)"},
    ]
    if m1:
        not_eval.append({"scope": "vram_partial_partition_colocated",
                         "reason": "arène d'une partition partielle non recettée sur GPU : le worker voisin du même "
                                   "GPU est compté comme VRAM externe (aucun « committed » déclaré entre workers)"})
    else:
        not_eval += [
            {"scope": "vram_quota_worker_integration", "reason": "sans --qwen-m1 : VRAM (b) mesurée par un script "
             "torch dédié, (c) par VramGuard dans le processus du banc, pas dans un worker M1"},
            {"scope": "local_stop_real_cuda_worker", "reason": "sans --qwen-m1 : arrêt mesuré sur le worker de dev "
             "CPU avec un détenteur CUDA minimal, pas sur un worker CUDA portant des poids M1"},
        ]
    if plat == "linux" and osd["wsl"]:
        not_eval.append({"scope": "linux_vram_stop_on_wsl", "reason": "résultats WSL2 : ne valent pas recette Linux native"})
    args = ["<poids M1>" if x == a.qwen_m1 else x for x in (argv or sys.argv[1:])]
    cmd = " ".join(["py" if plat == "windows" else "python3", "bench/t046_quota_recette.py", *args])
    if plat == "linux":
        cmd = "systemd-run --user --scope -p Delegate=yes " + cmd
    report = {
        "schema_version": SCHEMA_VERSION, "task": "T-046", "cdc": ["v8 §5.3", "§5.5", "§16.5-6"],
        "git_commit": git_commit(), "git_dirty": git_dirty(), "os": osd, "host": host_info(), "gpu": gpu,
        "mechanisms": {r: caps[r]["mechanism"] for r in ("cpu", "ram", "vram", "stop")},
        "known_limits": {r: caps[r]["limit"] for r in ("cpu", "ram", "vram", "stop")},
        "thresholds": THRESHOLDS,
        "scenarios": scenarios, "local_stop": local, "local_stop_m1": local_m1, "not_evaluated": not_eval, "commands": [cmd],
    }
    text = dump_compact(report)
    out = Path(a.out) if a.out else ROOT / "bench" / "results" / f"t046_quotas_{label(osd, gpu)}.json"
    out.write_text(text + "\n", encoding="utf-8", newline="\n")
    verdicts = {s["id"]: s["verdict"] for s in scenarios}
    print(json.dumps({"out": str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
                      "bytes": len(text.encode()), "verdicts": verdicts}, ensure_ascii=False))
    return 0 if all(v != "fail" for v in verdicts.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
