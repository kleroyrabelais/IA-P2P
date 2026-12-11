"""T-046 : quota VRAM branché au worker CUDA Qwen M1 via ``launch_worker`` (CDC §5.5).

Rejoue VRAM (b) arène bornée et (c) pression externe **dans un worker réel portant des poids M1**,
et vérifie le plancher RAM Windows (VRAM imputée au commit du Job Object) :

    py bench/t046_vram_worker.py H:/LLM/models/Qwen/Qwen2.5-7B-Instruct [--repeats 10]

Exige un GPU libre (aucun autre processus de calcul). Les seuls prompts sont des identifiants de
tokens synthétiques ; le résultat ne contient que des octets, des durées, des compteurs et des
codes d'erreur.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from p2pinfer.errors import ErrorCode, P2PError  # noqa: E402
from p2pinfer.host_quota import (CUDA_CONTEXT_MARGIN_BYTES, QuotaSpec, check_ram_covers_vram,  # noqa: E402
                                 current_platform, nvidia_smi_probe)
from p2pinfer.memory import GIB, MIB, display_reserve  # noqa: E402
from p2pinfer.vram_arena import M1_WORKER_HOST_RAM_BYTES, m1_kv_bytes, m1_stage_weight_bytes  # noqa: E402

PROMPT = [1, 2, 3]                 # identifiants synthétiques
FULL_CONTEXT = 4096
# Une session pleine + arrondis de l'allocateur au chargement (~170 Mio mesurés) + activations, pas deux.
KV_ROOM = m1_kv_bytes(28, FULL_CONTEXT) + 320 * MIB
THRESHOLDS = {"detect_max_s": 2.5, "probe_period_s": 1.0, "clear_max_s": 10.0}


def git_commit() -> Optional[str]:
    """HEAD mesuré, suffixé ``-dirty`` si le code suivi diffère du commit (résultat non publiable)."""
    def out(*cmd: str) -> Optional[str]:
        try:
            return subprocess.run(["git", "-C", str(ROOT), *cmd], capture_output=True, text=True,
                                  timeout=10, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    sha = out("rev-parse", "HEAD")
    if sha is None:
        return None
    dirty = out("status", "--porcelain", "--untracked-files=no", "--", "src", "bench/t046_vram_worker.py")
    return sha + ("-dirty" if dirty else "")


def dist(xs: list[float]) -> Optional[dict[str, float]]:
    if not xs:
        return None
    s = sorted(xs)
    return {"n": len(s), "median": round(statistics.median(s), 4), "max": round(s[-1], 4),
            "min": round(s[0], 4)}


def client_config(port: int):
    from p2pinfer.pipeline_client import PipelineConfig
    from p2pinfer.qwen_m1 import FINGERPRINT, QwenM1Config, numerical_class
    return PipelineConfig(QwenM1Config(), FINGERPRINT, numerical_class(), port, timeout_s=120)


def try_open(cfg, max_context: int, tokens: int = 1) -> Optional[str]:
    """Ouvre une session (``max_context``), lit ``tokens`` jetons puis annule. ``None`` : admise."""
    from p2pinfer.pipeline_client import PipelineClient
    from p2pinfer.sampling import SamplingParams
    n = max_context - len(PROMPT) + 1
    try:
        with PipelineClient(cfg) as c:
            it = c.iter_tokens(PROMPT, n, SamplingParams(temperature=0.0))
            try:
                for _ in range(tokens):
                    next(it)
            finally:
                it.close()
    except P2PError as e:
        return e.code.value
    return None


def launch(weights: str, start: int, end: int, vram: int, ram: Optional[int]):
    from p2pinfer.worker import launch_worker
    return launch_worker(0, start, end, extra_args=["--qwen-m1", weights], timeout_s=900,
                         quota=QuotaSpec(ram_bytes=ram, vram_bytes=vram))


def windows_floor(vram: int) -> Optional[int]:
    return check_ram_covers_vram(QuotaSpec(ram_bytes=1 << 49, vram_bytes=vram), M1_WORKER_HOST_RAM_BYTES)


def refusal_before_load(weights: str) -> dict[str, Any]:
    """Arène plus petite que les poids : refus E_NO_CAPACITY avant tout chargement."""
    w = m1_stage_weight_bytes(26, 28)
    t = time.monotonic()
    try:
        wp = launch(weights, 26, 28, w - MIB, None)
        wp.stop()
        code = None
    except P2PError as e:
        code = e.code.value
    return {"arena_bytes": w - MIB, "weights_bytes_estimate": w, "code": code,
            "elapsed_s": round(time.monotonic() - t, 2), "pass": code == ErrorCode.E_NO_CAPACITY.value}


def open_held(cfg, max_context: int, wait_s: float = 10.0):
    """Session tenue ouverte (premier jeton lu). La libération d'une session précédente est
    asynchrone (fermeture du lien côté worker) : un refus E_NO_CAPACITY est réessayé ``wait_s``."""
    from p2pinfer.pipeline_client import PipelineClient
    from p2pinfer.sampling import SamplingParams
    deadline = time.monotonic() + wait_s
    while True:
        c = PipelineClient(cfg)
        c.connect()
        it = c.iter_tokens(PROMPT, max_context - len(PROMPT) + 1, SamplingParams(temperature=0.0))
        try:
            next(it)
            return c, it
        except P2PError as e:
            it.close()
            c.close()
            if e.code is not ErrorCode.E_NO_CAPACITY or time.monotonic() > deadline:
                raise
            time.sleep(0.1)


def admission_trials(wp, repeats: int) -> dict[str, Any]:
    """(b) une session pleine tient dans l'arène, une seconde est refusée ; libérée, elle passe."""
    cfg = client_config(wp.port)
    refused, admitted_after = [], []
    for _ in range(repeats):
        holder, it = open_held(cfg, FULL_CONTEXT)    # session A ouverte, KV réservé
        try:
            refused.append(try_open(cfg, FULL_CONTEXT))
        finally:
            it.close()                               # annule A : bail et KV rendus
            holder.close()
        deadline = time.monotonic() + 10
        result = try_open(cfg, FULL_CONTEXT)
        while result is not None and time.monotonic() < deadline:
            time.sleep(0.1)
            result = try_open(cfg, FULL_CONTEXT)
        admitted_after.append(result)
    ok = (all(r == ErrorCode.E_NO_CAPACITY.value for r in refused)
          and all(r is None for r in admitted_after))
    return {"repeats": repeats, "second_session_refused": {str(r): refused.count(r) for r in set(refused)},
            "admitted_after_release": admitted_after.count(None), "pass": ok}


def pressure_trials(wp, repeats: int) -> dict[str, Any]:
    """(c) un autre processus CUDA dépasse la réserve : refus des admissions, puis levée."""
    import torch
    cfg = client_config(wp.port)
    total = nvidia_smi_probe(0)().total_bytes
    hog_bytes = display_reserve(total) + GIB      # au-delà de la réserve quel que soit l'externe initial
    latencies, refused, cleared, clear_s = [], [], [], []
    for _ in range(repeats):
        if try_open(cfg, 8) is not None:
            return {"pass": False, "error": "pression déjà présente avant l'essai"}
        hog = torch.empty(hog_bytes, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        t0 = time.monotonic()
        code = try_open(cfg, 8)
        while code is None and time.monotonic() - t0 < 10 * THRESHOLDS["probe_period_s"]:
            time.sleep(0.05)
            code = try_open(cfg, 8)
        latencies.append(time.monotonic() - t0)
        refused.append(code)
        del hog
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        t1 = time.monotonic()
        code = try_open(cfg, 8)
        while code is not None and time.monotonic() - t1 < THRESHOLDS["clear_max_s"]:
            time.sleep(0.1)
            code = try_open(cfg, 8)
        cleared.append(code is None)
        clear_s.append(time.monotonic() - t1)
    ok = (all(r == ErrorCode.E_NO_CAPACITY.value for r in refused) and all(cleared)
          and max(latencies) <= THRESHOLDS["detect_max_s"])
    return {"repeats": repeats, "hog_bytes": hog_bytes, "refusal_latency_s": dist(latencies),
            "refused": {str(r): refused.count(r) for r in set(refused)}, "cleared": sum(cleared),
            "clear_latency_s": dist(clear_s), "pass": ok}


PROCESS_LINE = re.compile(r"^\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(C\+G|C|G)\s")


def compute_pids(table: str) -> list[int]:
    """PID de type « C » (calcul pur) du tableau texte de ``nvidia-smi``.

    ``--query-compute-apps`` n'expose pas le type (champ ``type`` refusé par le pilote 621) :
    le tableau est la seule source ; les processus « C+G » (bureau WDDM) ne comptent pas.
    """
    return [int(m.group(1)) for line in table.splitlines() if (m := PROCESS_LINE.match(line))
            and m.group(2) == "C"]


def gpu_busy() -> Optional[str]:
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return "nvidia-smi indisponible"
    if r.returncode != 0 or "Processes:" not in r.stdout:
        return "nvidia-smi illisible"
    return "autre processus de calcul sur le GPU" if compute_pids(r.stdout) else None


def run(weights: str, repeats: int) -> dict[str, Any]:
    vram = m1_stage_weight_bytes(0, 28) + KV_ROOM
    floor = windows_floor(vram)
    t = time.monotonic()
    wp = launch(weights, 0, 28, vram, floor)
    ready_s = time.monotonic() - t
    try:
        arena = wp.ready["vram"]
        b = admission_trials(wp, repeats)
        c = pressure_trials(wp, repeats)
        stats = wp.container.stats().to_dict() if wp.container is not None else None
        stop = wp.local_stop()
    finally:
        wp.stop()
    ram = None
    if floor is not None:
        peak = stats["peak_memory_bytes"]
        ram = {"ram_bytes": floor, "host_ram_bytes": M1_WORKER_HOST_RAM_BYTES,
               "cuda_context_margin_bytes": CUDA_CONTEXT_MARGIN_BYTES, "peak_job_commit_bytes": peak,
               "peak_minus_loaded_minus_context_bytes": peak - arena["loaded_bytes"] - arena["context_bytes"],
               "loaded_under_floor": True, "pass": peak <= floor}
    return {"partition": [0, 28], "arena": arena, "ready_s": round(ready_s, 1), "bounded_arena": b,
            "external_pressure": c, "windows_ram_floor": ram,
            "local_stop": {"complete": stop["complete"], "kv_reserved_bytes": stop["kv_reserved_bytes"]}}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("weights")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    busy = gpu_busy()
    if busy:
        print(json.dumps({"error": busy}))
        return 3
    import torch
    report = {
        "schema_version": 1, "task": "T-046", "cdc": ["v8 §5.5"],
        "os": {"family": current_platform(), "release": platform.release(), "build": platform.version()},
        "gpu": {"model": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda},
        "thresholds": THRESHOLDS,
        "refusal_before_load": refusal_before_load(a.weights),
        **run(a.weights, a.repeats),
        "command": "py bench/t046_vram_worker.py <poids M1> --repeats %d" % a.repeats,
        "git_commit": git_commit(),
    }
    keys = ("refusal_before_load", "bounded_arena", "external_pressure")
    report["pass"] = all(report[k]["pass"] for k in keys) and report["local_stop"]["complete"] and (
        report["windows_ram_floor"] is None or report["windows_ram_floor"]["pass"])
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
