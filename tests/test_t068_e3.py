"""T-068 : modèle de prévision et verdict des 16 cas, sans WSL ni GPU."""
import json
from pathlib import Path

import pytest

from bench.t068_e3_m1 import CASES, describe, judge, predict, wire_bytes

REPORT = Path(__file__).resolve().parents[1] / "bench" / "results" / "t068_e3_m1_netem.json"


def test_cases_are_the_cdc_grid():
    assert len(CASES) == 16
    assert {c["rtt_ms"] for c in CASES} == {0.4, 10, 30, 60}
    assert {(c["loss_percent"], c["mbit"]) for c in CASES} == {(0, 20), (0, 100), (0.5, 20), (0.5, 100)}


def test_wire_bytes_counts_records_and_segments():
    assert wire_bytes(100) == 100 + 18 + 66
    assert wire_bytes(1430) == 1448 + 66
    assert wire_bytes(1431) == 1449 + 2 * 66
    assert wire_bytes(65520) == 65520 + 2 * 18 + 46 * 66


def test_prediction_adds_one_round_trip_and_both_directions():
    case = {"rtt_ms": 30, "loss_percent": 0, "mbit": 20}
    assert predict(25.0, case, (1430, 100)) == pytest.approx(25 + 30 + (1514 + 184) * 8 / 20_000)
    assert predict(25.0, {**case, "loss_percent": 0.5}, (1430, 100)) == predict(25.0, case, (1430, 100))


def rows(factor=1.0, cases=CASES):
    return [{"case": c, "predicted_itl_ms": 50.0, **describe([50.0 * factor] * 5)} for c in cases]


def test_verdict_needs_every_case_within_tolerance():
    assert judge(rows(1.19), 30) == judge(rows(0.81), 30) == "réussi"
    late = rows()
    late[3].update(itl_p50_ms=61.0)
    assert judge(late, 30) == "échoué" and not late[3]["within_20_percent"]
    json.dumps(late)  # le rapport doit rester sérialisable
    assert late[3]["network_added_ms"] == 31 and late[3]["network_predicted_ms"] == 20
    assert judge(rows(cases=CASES[:-1]), 30) == "non évalué"
    assert judge(rows(cases=[*CASES[:-1], CASES[0]]), 30) == "non évalué"


@pytest.mark.skipif(not REPORT.exists(), reason="campagne non publiée")
def test_published_report_is_recomputable():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    base, sizes = report["calibration"]["itl_p50_ms"], report["frame_bytes"]
    for row in report["rows"]:
        assert row["predicted_itl_ms"] == pytest.approx(predict(base, row["case"], (sizes["forward"], sizes["return"])))
        assert row["link_rtt_ms_measured"] >= row["case"]["rtt_ms"]
        assert (row["packets_dropped"] > 0) == (row["case"]["loss_percent"] > 0)
    assert judge(report["rows"], base) == report["verdict"]
