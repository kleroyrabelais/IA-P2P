"""Banc T-046 : fonctions pures, schéma du rapport et résultats publiés (< 50 Ko, sans contenu)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import t046_quota_recette as bench  # noqa: E402

SCHEMA = json.loads((ROOT / "schemas" / "t046-quota-report.schema.json").read_text(encoding="utf-8"))
RESULTS = sorted((ROOT / "bench" / "results").glob("t046_quotas_*.json"))


def minimal_report() -> dict:
    return {
        "schema_version": 1, "task": "T-046", "cdc": ["v8 §5.3"], "git_commit": None,
        "os": {"family": "windows", "release": "11", "build": "10.0.26300", "kernel": None, "wsl": False},
        "host": {"cpu_model": None, "logical_cores": 16, "ram_total_bytes": None},
        "gpu": {"model": None, "vram_total_bytes": None, "driver": None, "cuda": None, "torch": None,
                "display_reserve_bytes": None},
        "mechanisms": {"cpu": "a", "ram": "b", "vram": "c", "stop": "d"},
        "known_limits": {"cpu": "a", "ram": "b", "vram": "c", "stop": "d"},
        "thresholds": {},
        "scenarios": [bench.not_evaluated("vram_bounded_arena", "vram", "GPU occupé")],
        "local_stop": None, "not_evaluated": [], "commands": ["py bench/t046_quota_recette.py"],
    }


def test_dist_statistics():
    d = bench.dist([1.0, 2.0, 3.0, 4.0, 100.0])
    assert d["n"] == 5 and d["median"] == 3.0 and d["min"] == 1.0 and d["max"] == 100.0
    assert d["iqr"] == 2.0 and 4.0 < d["p95"] <= 100.0
    assert bench.dist([7.0]) == {"n": 1, "median": 7.0, "p95": 7.0, "iqr": 0.0, "min": 7.0, "max": 7.0}
    assert bench.dist([]) == {}


def test_label():
    gpu = {"model": "NVIDIA GeForce RTX 5090"}
    assert bench.label({"family": "windows", "release": "11", "wsl": False}, gpu) == "windows11_rtx5090"
    assert bench.label({"family": "linux", "release": "6.18", "wsl": True}, gpu) == "linux-wsl2_rtx5090"
    assert bench.label({"family": "linux", "release": "6.8", "wsl": False}, {"model": None}) == "linux_nogpu"


def test_schema_accepts_minimal_and_rejects_bad_reports():
    jsonschema.validate(minimal_report(), SCHEMA)
    bad = minimal_report()
    bad["scenarios"][0].pop("reason")          # not_evaluated sans raison
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, SCHEMA)
    bad = minimal_report()
    bad["scenarios"][0]["verdict"] = "ok"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, SCHEMA)
    bad = minimal_report()
    bad["prompt"] = "x"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, SCHEMA)


def test_thresholds_are_fixed_constants():
    assert bench.THRESHOLDS["cpu_tolerance_points"] == 5.0
    assert bench.THRESHOLDS["ram_peak_tolerance"] == 0.05
    assert bench.THRESHOLDS["vram_detect_max_periods"] == 2


@pytest.mark.parametrize("path", RESULTS, ids=[p.name for p in RESULTS])
def test_published_results(path):
    raw = path.read_bytes()
    assert len(raw) < 50_000
    report = json.loads(raw)
    jsonschema.validate(report, SCHEMA)
    text = raw.decode("utf-8").lower()
    for word in ('"prompt', '"tokens"', '"token_ids', '"activation'):
        assert word not in text
    ids = {s["id"] for s in report["scenarios"]}
    if any(s["resource"] == "cpu" for s in report["scenarios"]):       # passage --only ram,stop : sans CPU
        assert {"cpu_cap_25", "cpu_cap_50"} <= ids
    else:
        assert all("--only" in c for c in report["commands"]), "recette partielle non déclarée"
    if any(s["resource"] == "vram" for s in report["scenarios"]):      # passage --only cpu : sans VRAM
        assert "vram_display_reserve" in ids
    for s in report["scenarios"]:
        if s["verdict"] == "not_evaluated":
            assert s["reason"]


def test_schema_accepts_m1_local_stop_and_git_dirty():
    r = minimal_report()
    stop = {"repeats": 1, "steps": [{"step": s, "median_ms": 1.0, "p95_ms": 1.0, "iqr_ms": 0.0}
                                    for s in bench.STOP_STEPS],
            "total_ms": bench.dist([4.0]), "drain_roundtrip_ms": bench.dist([2.0]), "complete": 1, "orphans": 0,
            "ports_closed": 1, "vram_released": True, "vram_free_delta_bytes": bench.dist([0.0]),
            "gpu_context_holder": True}
    r.update(local_stop=stop, local_stop_m1=stop, git_dirty=False)
    jsonschema.validate(r, SCHEMA)
    r["local_stop_m1"] = dict(stop, steps=stop["steps"][:3])     # 4 étapes exigées
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(r, SCHEMA)


def test_qwen_m1_requires_gpu_and_weights(tmp_path):
    with pytest.raises(SystemExit):
        bench.main(["--qwen-m1", str(tmp_path), "--only", "vram"])
    with pytest.raises(SystemExit):
        bench.main(["--gpu", "--qwen-m1", str(tmp_path), "--only", "vram"])   # config.json absent


@pytest.mark.parametrize("path", RESULTS, ids=[p.name for p in RESULTS])
def test_published_m1_results_are_consistent(path):
    report = json.loads(path.read_bytes())
    assert report.get("git_dirty") is not True            # publié depuis un commit propre
    scopes = {n["scope"] for n in report["not_evaluated"]}
    if report.get("local_stop_m1") is not None:
        # mesuré sur un worker M1 réel : plus déclaré non évalué
        assert not {"vram_quota_worker_integration", "local_stop_real_cuda_worker"} & scopes
        stop = report["local_stop_m1"]
        assert stop["repeats"] >= 10 and stop["gpu_context_holder"]
        ids = {s["id"]: s for s in report["scenarios"]}
        assert {"vram_bounded_arena", "vram_external_pressure", "local_stop_m1_cuda"} <= set(ids)
        assert "worker_alive" in ids["vram_bounded_arena"]["metrics"]


def test_refusal_kind_separates_pressure_from_arena():
    from p2pinfer.errors import ErrorCode, P2PError
    assert bench.refusal_kind(P2PError(ErrorCode.E_NO_CAPACITY, "pression VRAM : nouvelles admissions suspendues")) \
        == "E_NO_CAPACITY:pressure"
    assert bench.refusal_kind(P2PError(ErrorCode.E_NO_CAPACITY, "demande 5 o > disponible 3 o")) == "E_NO_CAPACITY:arena"
    assert bench.refusal_kind(P2PError(ErrorCode.E_NO_CAPACITY, "trop de sessions")) == "E_NO_CAPACITY:other"
    assert bench.refusal_kind(P2PError(ErrorCode.E_LIMIT, "x")) == "E_LIMIT"


def test_cpu_window_helpers():
    import t046_cpu_window as w
    # 100 % pendant 0,3 s puis bloqué 0,3 s, échantillons toutes les 10 ms, 1 cœur
    samples, c = [], 0.0
    for i in range(300):
        t = i * 0.01
        samples.append((t, c))
        if (t % 0.6) < 0.3:
            c += 0.01
    assert abs(w.sliding_max(samples, 0.25, 1) - 100.0) < 5
    assert abs(w.sliding_max(samples, 1.2, 1) - 50.0) < 5
    assert abs(w.off_period(samples) - 0.6) < 0.02
    assert w.off_period([(i * 0.01, i * 0.01) for i in range(100)]) is None   # aucune phase bloquée


CPU_WINDOW = sorted((ROOT / "bench" / "results").glob("t046_cpu_window_*.json"))


@pytest.mark.parametrize("path", CPU_WINDOW, ids=[p.name for p in CPU_WINDOW])
def test_published_cpu_window_results(path):
    raw = path.read_bytes()
    assert len(raw) < 50_000
    text = raw.decode("utf-8").lower()
    for word in ('"prompt', '"tokens"', '"token_ids', '"activation'):
        assert word not in text
    report = json.loads(raw)
    assert report["git_dirty"] is False and report["method"]["series"] >= 5
    shipped = report["variants"]["hard_cap+affinity"]
    for sid, s in shipped["summary"].items():
        assert len(s["series_medians"]) == report["method"]["series"]
        assert s["verdict"] == "pass", sid
    for series in shipped["series"]:
        assert series["other_pythons"] == []
