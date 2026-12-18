"""T-048 : trois sessions Windows enchaînées, estimées avec les débits de la session précédente.

Usage ::

    py bench/t048_sessions.py DOSSIER_M1 --scratch C:/p2pinfer-t048 --work DOSSIER_BRUT \\
        --history bench/results/t048_ready_rtx5090_win11.json --out bench/results/t048_sessions_win11.json

Critères fixés avant la mesure :

* machine calme : CPU total et GPU sous 10 % pendant 10 s, avant et après chaque session. Une session
  non calme est publiée et signalée, jamais remplacée ;
* estimation B : débit du chargeur mesuré sans GPU dans la session précédente ;
* estimation C : débit de ``load_stage`` vers le GPU, même scénario et même plage, session précédente ;
* B et C partagent l'init et le warm-up calibrés au début de la session estimée ;
* conforme : essai le plus rapide et le plus lent à ±25 %, dans chaque scénario et chaque session.
  Le chargement seul est jugé à part, pour ne pas cacher des erreurs qui se compensent.

Les sessions se suivent sans redémarrage du PC : ce sont des processus neufs, pas des jours différents.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "src"))

from bench.m1_common import _run, cpu_busy_fraction, dump_compact, file_sha256, system_cpu_times  # noqa: E402
from bench.t048_time_to_ready import SLO_S, loader_rates, verdict  # noqa: E402

SESSIONS = 3
QUIET_PERCENT = 10.0
QUIET_S = 10
EXPECTED = {("tiede", "full"), ("tiede", "slo"), ("tiede", "half"), ("froid_copie", "slo"),
            ("froid_copie", "full"), ("froid_copie_reverif", "slo")}
OPTIONS = ("--warm-n", "5", "--calib-n", "3", "--cold-n", "3", "--download")


def load_probe() -> dict:
    """Occupation CPU moyenne et GPU maximale, sans nom de processus."""
    before, gpu = system_cpu_times(), []
    for _ in range(QUIET_S):
        time.sleep(1)
        value = _run(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
        gpu.append(float(value) if isinstance(value, str) else None)
    after = system_cpu_times()
    cpu = None if before is None or after is None else 100 * cpu_busy_fraction(before, after)
    peak = None if None in gpu else max(gpu)
    return {"cpu_percent": cpu, "gpu_percent_max": peak,
            "quiet": cpu is not None and peak is not None and max(cpu, peak) < QUIET_PERCENT}


def scenarios(report: dict) -> dict:
    """Scénarios avec estimation, par (nom, plage). Une session incomplète est refusée."""
    rows = {(s["scenario"], s["range_key"]): s for s in report["gpu"]["scenarios"] if "total_s" in s}
    if set(rows) != EXPECTED:
        raise ValueError("scénarios absents ou inattendus")
    return rows


def rate_c(previous: dict, key: tuple[str, str]) -> float:
    return scenarios(previous)[key]["load_Bps_median"]


def judge(report: dict, previous: dict) -> dict:
    """Erreurs B et C de chaque scénario, au total et sur le chargement seul."""
    expected = loader_rates(previous)
    source = report["loader_source_B"]
    if source["kind"] != "session antérieure" or any(
            abs(source[k] / expected[k] - 1) > 1e-3 for k in expected):
        raise ValueError("estimation B non fondée sur la session précédente")
    out = {}
    for key, s in sorted(scenarios(report).items()):
        b, total, load = s["estimate_B"], s["total_s"], s["components_s"]["load_s"]["median"]
        load_c = s["bytes"] / rate_c(previous, key)
        totals = {"B": b["total_s"], "C": b["total_s"] - b["disk_to_device_s"] + load_c}
        loads = {"B": b["disk_to_device_s"], "C": load_c}
        cold = [c["class"] for c in s.get("cold_checks", ())]
        out["/".join(key)] = {
            "total_s": total, "load_s": load, "suspects": cold.count("cache chaud suspect"),
            **{name: {"total": verdict(totals[name], total["median"]),
                      "extremes_ok": all(verdict(totals[name], total[k])["verdict"] == "conforme"
                                         for k in ("min", "max")),
                      "load": verdict(loads[name], load)} for name in totals}}
    return out


def conclude(sessions: list[dict]) -> dict:
    if len(sessions) != SESSIONS:
        raise ValueError("nombre de sessions incomplet")
    rows = [r for s in sessions for r in s["scenarios"].values()]
    result = {name: {"total": all(r[name]["extremes_ok"] for r in rows),
                     "chargement": all(r[name]["load"]["verdict"] == "conforme" for r in rows),
                     "pire_ecart_total": max((r[name]["total"]["rel_error"] for r in rows), key=abs),
                     "pire_ecart_chargement": max((r[name]["load"]["rel_error"] for r in rows), key=abs)}
              for name in ("B", "C")}
    return {"sessions_calmes": sum(s["before"]["quiet"] and s["after"]["quiet"] for s in sessions),
            "essais_froids_suspects": sum(r["suspects"] for r in rows),
            "slo_60s": all(r["total_s"]["max"] <= SLO_S for s in sessions
                           for k, r in s["scenarios"].items() if k.endswith("/slo")), **result}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="rapports bruts, hors dépôt")
    ap.add_argument("--history", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    a.work.mkdir(parents=True, exist_ok=True)
    bench = Path(__file__).with_name("t048_time_to_ready.py")
    commit = _run(["git", "rev-parse", "HEAD"])
    previous, path, sessions = json.loads(a.history.read_text(encoding="utf-8")), a.history, []
    for i in range(1, SESSIONS + 1):
        raw = a.work / f"session_{i}.json"
        before, start = load_probe(), time.time()
        subprocess.run([sys.executable, str(bench), str(a.folder), "--scratch", str(a.scratch), "--out", str(raw),
                        "--loader-history", str(path), *OPTIONS], check=True)
        seconds, after = time.time() - start, load_probe()
        report = json.loads(raw.read_text(encoding="utf-8"))
        sessions.append({"session": i, "start": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start)),
                         "duration_s": seconds, "before": before, "after": after, "history": path.name,
                         "raw_sha256": file_sha256(raw), "loader_Bps": loader_rates(report),
                         "calibration": report["gpu"]["calibration"], "scenarios": judge(report, previous)})
        print(f"session {i} terminée en {seconds:.0f} s, calme avant/après : {before['quiet']}/{after['quiet']}",
              flush=True)
        previous, path = report, raw
    result = {"task": "T-048", "scope": "témoin Windows 11, RTX 5090, load_stage ; ni Ubuntu, ni LAN, ni WAN",
              "commit": commit, "bench_sha256": file_sha256(bench), "options": OPTIONS, "tolerance": 0.25,
              "quiet_percent": QUIET_PERCENT, "conclusion": conclude(sessions), "sessions": sessions,
              "provenance": previous["provenance"]}
    a.out.write_text(dump_compact(result) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result["conclusion"], indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
