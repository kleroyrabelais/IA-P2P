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
    assert {"cpu_cap_25", "cpu_cap_50", "vram_display_reserve"} <= ids
    for s in report["scenarios"]:
        if s["verdict"] == "not_evaluated":
            assert s["reason"]
