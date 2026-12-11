"""T-048 : réanalyse hors ligne des essais GPU publiés (revue du 2026-12-11), sans nouvelle mesure.

Usage ::

    py bench/t048_reanalyze.py bench/results/t048_ready_rtx5090_win11.json \\
        --history bench/results/t048_ready_cpu_win11.json --out bench/results/t048_ready_reanalysis_win11.json

Calcule, à partir des seules statistiques publiées (médiane, min, max par composante) :

* l'erreur de chaque composante (init, vérification, chargement, warm-up) pour les estimations A et B,
  et si le total conforme vient d'erreurs qui se compensent ;
* la composante chargement de B (``load_component_B``), absente du rapport d'origine ;
* l'init de calibration (n = 2, tiède, début de session) face à l'init mesurée dans chaque scénario ;
* l'estimation B refaite avec le débit du chargeur d'une **autre** session (``--history``), et la
  plage de débits du chargeur pour laquelle B reste dans ±25 %.

Les médianes « init » sont des sommes de médianes (spawn + imports + init CUDA) : approximation.
Aucune valeur brute ni token dans la sortie.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "src"))

from bench.m1_common import dump_compact  # noqa: E402
from bench.t048_time_to_ready import (component_errors, extremes_verdict, loader_rate_band,  # noqa: E402
                                      loader_rates, measured_components, rerate_estimate, verdict)


def _rate_key(scenario: dict) -> str:
    """Débit utilisé par B : froid sans revérification → chargeur froid ; sinon pages en cache → tiède."""
    return "cold" if scenario["scenario"] == "froid_copie" else "warm"


def reanalyze(report: dict, history: dict | None = None, history_label: str = "") -> dict:
    gpu = report.get("gpu")
    if not isinstance(gpu, dict) or "scenarios" not in gpu:
        raise ValueError("rapport sans essais GPU")
    same = loader_rates(report)
    other = loader_rates(history) if history is not None else None
    calib = gpu["calibration"]
    rows = []
    for s in gpu["scenarios"]:
        if "estimate_B" not in s or "components_s" not in s:
            continue
        nb, comp, tot = s["bytes"], s["components_s"], s["total_s"]
        rk = _rate_key(s)
        meas = measured_components(comp)
        row: dict[str, Any] = {
            "scenario": s["scenario"], "range_key": s["range_key"], "n": tot["n"],
            "measured_total_median_s": tot["median"],
            "init": {"calibration_s": calib[s["range_key"]]["init_s"], "calibration_n": calib[s["range_key"]]["n"],
                     "measured_median_s": meas["init"]},
            "component_errors_A": component_errors(s["estimate"], comp),
            "component_errors_B": component_errors(s["estimate_B"], comp),
            "load_component_B": verdict(s["estimate_B"]["disk_to_device_s"], comp["load_s"]["median"]),
            "B_same_session": {"loader_Bps": same[rk], "median": s["median_B"],
                               "runs_within_tolerance": s["runs_within_tolerance_B"]},
            "B_loader_band_Bps": loader_rate_band(s["estimate_B"], tot["median"], nb, same[rk]),
        }
        row["init"]["rel_error"] = row["component_errors_B"]["init"]["rel_error"]
        if other is not None:
            est_o = rerate_estimate(s["estimate_B"], nb, same[rk], other[rk])
            row["B_other_session"] = {"loader_Bps": other[rk], "source": history_label,
                                      "estimated_s": est_o["total_s"],
                                      "median": verdict(est_o["total_s"], tot["median"]),
                                      **extremes_verdict(est_o["total_s"], tot),
                                      "load_component": verdict(est_o["disk_to_device_s"], comp["load_s"]["median"])}
        rows.append(row)
    warm_init = [r["init"]["measured_median_s"] for r in rows if r["scenario"] == "tiede"]
    cold_init = [r["init"]["measured_median_s"] for r in rows if r["scenario"] != "tiede"]
    return {
        "task": "T-048", "bench": "time-to-ready, réanalyse",
        "source": "statistiques publiées du rapport GPU ; aucune nouvelle mesure",
        "note_init": "init mesurée = somme des médianes spawn + imports + init CUDA (approximation)",
        "loader_same_session_Bps": same,
        "loader_other_session_Bps": ({"source": history_label, **other} if other is not None else None),
        "init_summary": {"calibration_s": {k: v["init_s"] for k, v in calib.items()},
                         "calibration_n": sorted({v["n"] for v in calib.values()}),
                         "warm_trials_init_s": [min(warm_init), max(warm_init)] if warm_init else None,
                         "cold_trials_init_s": [min(cold_init), max(cold_init)] if cold_init else None},
        "scenarios": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("report", type=Path)
    ap.add_argument("--history", type=Path, help="rapport d'une autre session (débits du chargeur)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    rep = json.loads(a.report.read_text(encoding="utf-8"))
    hist = json.loads(a.history.read_text(encoding="utf-8")) if a.history else None
    text = dump_compact(reanalyze(rep, hist, a.history.name if a.history else ""))
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
