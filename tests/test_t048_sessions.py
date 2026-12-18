"""Agrégation des sessions T-048, sans GPU ni poids."""
import copy

import pytest

from bench.t048_sessions import EXPECTED, conclude, judge


def report(load_Bps=2e9, cpu=3e9, history=3e9, total=None):
    size, rows = 10 * 10**9, []
    for scenario, key in sorted(EXPECTED):
        load = size / load_Bps
        t = load + 5 if total is None else total
        rows.append({"scenario": scenario, "range_key": key, "bytes": size, "load_Bps_median": load_Bps,
                     "components_s": {"load_s": {"median": load}},
                     "total_s": {"median": t, "min": t, "max": t},
                     "estimate_B": {"disk_to_device_s": size / history, "total_s": size / history + 5}})
    return {"gpu": {"scenarios": rows}, "loader_source_B": {"kind": "session antérieure", "cold": history, "warm": history},
            "cpu_disk": {k: {"loader_Bps_median": cpu} for k in ("cold", "warm")}}


def session(scenarios, quiet=True):
    return {"before": {"quiet": quiet}, "after": {"quiet": True}, "scenarios": scenarios}


def test_compensation_is_visible_and_c_uses_previous_gpu_rate():
    row = judge(report(), report())["tiede/full"]
    assert row["B"]["total"]["verdict"] == "conforme" and row["B"]["load"]["verdict"] != "conforme"
    assert row["C"]["load"]["rel_error"] == row["C"]["total"]["rel_error"] == 0
    slower = judge(report(load_Bps=1e9), report())["tiede/full"]
    assert slower["C"]["load"]["rel_error"] == pytest.approx(-0.5)


def test_own_session_rate_is_refused():
    with pytest.raises(ValueError):
        judge(report(history=2e9), report(cpu=3e9))
    same = report()
    same["loader_source_B"]["kind"] = "même session (passe CPU)"
    with pytest.raises(ValueError):
        judge(same, report())


def test_missing_scenario_is_refused():
    partial = report()
    partial["gpu"]["scenarios"].pop()
    with pytest.raises(ValueError):
        judge(partial, report())


def test_one_bad_extreme_fails_conclusion():
    good = judge(report(), report())
    bad = copy.deepcopy(good)
    bad["froid_copie/slo"]["C"]["extremes_ok"] = False
    assert conclude([session(good)] * 3)["C"]["total"]
    result = conclude([session(good), session(bad, quiet=False), session(good)])
    assert not result["C"]["total"] and result["sessions_calmes"] == 2
    with pytest.raises(ValueError):
        conclude([session(good)] * 2)


def test_slow_start_fails_slo():
    slow = judge(report(total=61), report())
    assert not conclude([session(slow)] * 3)["slo_60s"]
