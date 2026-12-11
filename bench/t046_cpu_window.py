"""T-046 : plafond CPU Windows, séries indépendantes et fenêtres de mesure (CDC §5.5, §16.5).

Compare deux mécanismes du Job Object sur la même charge (``t046_quota_recette.BUSY``) :

* ``hard_cap`` : ``JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP`` seul (mécanisme d'avant la correction) ;
* ``hard_cap+affinity`` : plafond dur et affinité du job sur ``ceil(% × cœurs)`` processeurs
  logiques (``p2pinfer.host_quota.windows_cpu_affinity``, mécanisme livré).

Chaque série rejoue tous les plafonds (2 s et 10 s). La part est mesurée de « go » (début de la
charge, signalé par l'enfant) à « done ». Critère fixé avant la mesure, inchangé depuis la
recette : médiane ≤ plafond + 5 points, et ici **dans chaque série**. Les charges de 10 s sont
échantillonnées (CPU du job toutes les 5 ms) pour la part maximale sur des fenêtres glissantes et
pour la période d'alternance du plafond dur. Avant chaque série, le banc relève la charge de la
machine (1 s, ``GetSystemTimes``) et les autres processus Python. Rapport compact, sans prompt,
token ni activation.

    py bench/t046_cpu_window.py --series 5 --out bench/results/t046_cpu_window_windows11.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench"))

from m1_common import dump_compact  # noqa: E402
from t046_quota_recette import THRESHOLDS, cpu_run, dist, git_commit, git_dirty, host_info, os_info  # noqa: E402

from p2pinfer import host_quota as hq  # noqa: E402

VARIANTS = ("hard_cap", "hard_cap+affinity")
WINDOWS_S = (0.25, 0.5, 1.0, 2.0, 5.0)
SAMPLER_S = 0.005
OFF_GAP_S = 0.05   # phase bloquée : CPU du job immobile pendant ≥ 50 ms


def machine_load(seconds: float = 1.0) -> Optional[float]:
    """Charge CPU de toute la machine sur ``seconds`` (``GetSystemTimes``) ; ``None`` hors Windows."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    def times() -> tuple[int, int, int]:
        i, k, u = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
        return tuple((f.dwHighDateTime << 32) | f.dwLowDateTime for f in (i, k, u))  # type: ignore[return-value]

    i0, k0, u0 = times()
    time.sleep(seconds)
    i1, k1, u1 = times()
    total = (k1 - k0) + (u1 - u0)  # le temps noyau inclut l'inactivité
    return round(100.0 * (total - (i1 - i0)) / total, 1) if total else None


def other_pythons() -> list[str]:
    """Autres processus python/pytest de la machine (hors ce banc et son lanceur ``py``)."""
    if sys.platform != "win32":
        return []
    try:
        out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ["tasklist indisponible"]
    mine, parent = os.getpid(), os.getppid()
    found = []
    for line in out.splitlines():
        cols = [c.strip('"') for c in line.split('","')]
        if len(cols) > 1 and cols[0].lower() in ("python.exe", "pythonw.exe", "py.exe") and cols[1].isdigit():
            if int(cols[1]) not in (mine, parent):
                found.append(f"{cols[0]}:{cols[1]}")
    return found


def sliding_max(samples: list[tuple[float, float]], window: float, cores: int) -> Optional[float]:
    """Part maximale (%) sur toute fenêtre glissante de ``window`` s dans la charge échantillonnée."""
    best, j = None, 0
    for i, (ti, ci) in enumerate(samples):
        while j < len(samples) and samples[j][0] - ti < window:
            j += 1
        if j >= len(samples):
            break
        tj, cj = samples[j]
        share = 100.0 * (cj - ci) / ((tj - ti) * cores)
        best = share if best is None else max(best, share)
    return best


def off_period(samples: list[tuple[float, float]]) -> Optional[float]:
    """Période médiane (s) entre deux débuts de phase bloquée ; ``None`` sans alternance."""
    starts, last_t, last_c = [], None, None
    run_start = None
    for t, c in samples:
        if last_c is None or c != last_c:
            if run_start is not None and last_t is not None and last_t - run_start >= OFF_GAP_S:
                starts.append(run_start)
            run_start, last_c = t, c
        last_t = t
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    return statistics.median(gaps) if len(gaps) >= 2 else None


def r1(x: Optional[float], nd: int = 2) -> Optional[float]:
    return None if x is None else round(x, nd)


def run_series(variant: str, caps: list[float], repeats: int, repeats_long: int, cores: int) -> dict[str, Any]:
    hq._WindowsJob.cpu_affinity = variant == "hard_cap+affinity"
    out: dict[str, Any] = {"machine_load_pct_before": machine_load(), "other_pythons": other_pythons(),
                           "caps": {}}
    for cap in caps:
        short = [cpu_run(cap, 2.0, cores) for _ in range(repeats)]
        long = [cpu_run(cap, 10.0, cores, sampler_period_s=SAMPLER_S) for _ in range(repeats_long)]
        mech = {r["mechanism"] for r in short + long}
        if mech != {"job_object_cpu_rate_" + variant}:
            raise RuntimeError(f"mécanisme inattendu {mech} pour la variante {variant}")
        out["caps"][str(cap)] = {
            "2s": {"share": [r1(r["share"]) for r in short],
                   "median": r1(statistics.median(r["share"] for r in short)),
                   "median_spawn_window": r1(statistics.median(r["share_spawn"] for r in short)),
                   "hashes_per_s_median": r1(statistics.median(r["hashes_per_s"] for r in short), 0)},
            "10s": {"share": [r1(r["share"]) for r in long],
                    "median": r1(statistics.median(r["share"] for r in long)),
                    "hashes_per_s_median": r1(statistics.median(r["hashes_per_s"] for r in long), 0),
                    "sliding_max_median": {str(w): r1(statistics.median(
                        v for v in (sliding_max(r["samples"], w, cores) for r in long) if v is not None))
                        for w in WINDOWS_S},
                    "off_period_s_median": r1(statistics.median(
                        [p for p in (off_period(r["samples"]) for r in long) if p is not None] or [0.0]), 3)},
        }
    return out


def summarize(series: list[dict], caps: list[float]) -> dict[str, Any]:
    tol = THRESHOLDS["cpu_tolerance_points"]
    out: dict[str, Any] = {}
    for cap in caps:
        for dur in ("2s", "10s"):
            meds = [s["caps"][str(cap)][dur]["median"] for s in series]
            pooled = [x for s in series for x in s["caps"][str(cap)][dur]["share"]]
            d = dist(pooled)
            out[f"cpu_cap_{cap:g}_{dur}"] = {
                "series_medians": meds, "series_median_min": min(meds), "series_median_max": max(meds),
                "series_median_spread": r1(max(meds) - min(meds)),
                "pooled": {k: r1(v) for k, v in d.items()},
                "threshold": f"médiane ≤ {cap + tol:g} % dans chaque série",
                "verdict": "pass" if all(m <= cap + tol for m in meds) else "fail",
                "series_failed": sum(m > cap + tol for m in meds)}
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--series", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=30, help="charges de 2 s par plafond et par série")
    ap.add_argument("--repeats-long", type=int, default=5, help="charges de 10 s par plafond et par série")
    ap.add_argument("--caps", default="25,50,30", help="30 : plafond hors multiple de 100/cœurs (résidu)")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if sys.platform != "win32":
        ap.error("banc Windows uniquement (Job Objects)")
    variants = a.variants.split(",")
    if not set(variants) <= set(VARIANTS) or not 1 <= a.series <= 50:
        ap.error("variante inconnue ou nombre de séries hors de [1, 50]")
    caps = [float(c) for c in a.caps.split(",")]
    cores = os.cpu_count() or 1
    t_start = time.time()
    result: dict[str, Any] = {}
    # séries entrelacées : chaque variante voit les mêmes conditions de machine au fil du passage
    raw: dict[str, list[dict]] = {v: [] for v in variants}
    for i in range(a.series):
        for v in variants:
            s = run_series(v, caps, a.repeats, a.repeats_long, cores)
            raw[v].append(s)
            print(json.dumps({"series": i + 1, "variant": v, "load": s["machine_load_pct_before"],
                              "others": len(s["other_pythons"]),
                              "medians_2s": {c: s["caps"][c]["2s"]["median"] for c in s["caps"]}},
                             ensure_ascii=False), flush=True)
    hq._WindowsJob.cpu_affinity = True
    for v in variants:
        result[v] = {"summary": summarize(raw[v], caps), "series": raw[v]}
    report = {
        "schema_version": 1, "task": "T-046", "cdc": ["v8 §5.5", "§16.5"], "git_commit": git_commit(),
        "git_dirty": git_dirty(), "os": os_info(), "host": host_info(),
        "method": {"load": f"{cores} fils sha256 (barrière), part = CPU du job entre « go » et « done » / "
                           "(durée × cœurs), bornes lues par le parent non confiné",
                   "series": a.series, "repeats_2s": a.repeats, "repeats_10s": a.repeats_long,
                   "sampler_period_s": SAMPLER_S, "off_gap_s": OFF_GAP_S,
                   "criterion": "médiane ≤ plafond + 5 points dans chaque série (fixé avant la mesure)",
                   "interleaved": True},
        "duration_s": round(time.time() - t_start), "variants": result,
        "commands": ["py bench/t046_cpu_window.py " + " ".join(argv or sys.argv[1:])],
    }
    text = dump_compact(report)
    out = Path(a.out) if a.out else ROOT / "bench" / "results" / "t046_cpu_window_windows.json"
    out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"out": str(out), "bytes": len(text.encode()),
                      "verdicts": {v: {k: s["verdict"] for k, s in result[v]["summary"].items()} for v in variants}},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
