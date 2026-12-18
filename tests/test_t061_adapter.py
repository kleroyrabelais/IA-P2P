import json
from pathlib import Path

import pytest

from bench.t061_adapter import CHECKS, expect, require
from p2pinfer.errors import EngineError, ErrorCode


def test_six_capabilities_report():
    base = Path(__file__).resolve().parents[1] / "bench/results"
    report = json.loads((base / "t061_adapter_rtx5090.json").read_bytes())
    ref = json.loads((base / "signed_qwen_cuda.json").read_bytes())
    assert report["manifest_sha256"] == ref["manifest_sha256"]
    assert len(set(CHECKS)) == 6 and report["checks"] == dict.fromkeys(CHECKS, True)
    caps = report["capabilities"]
    assert caps["numerical_class"] and caps["native_boundary_dtype"] == "bfloat16"
    assert caps["kv_truncate"] and caps["deterministic"] and not caps["kv_snapshot"]
    assert report["before"] == report["after"]
    assert report["after"]["sessions"] == report["after"]["kv_reserved_bytes"] == 0
    assert report["filled"]["partition"] == [10, 14]
    assert 0 < report["filled"]["weights_bytes"] < ref["weights_bytes"]
    assert report["filled"]["kv_reserved_bytes"] == 4 * 18 * 2048
    assert report["filled"]["kv_used_tokens"] == 17
    assert report["wrong_position"] == "E_INVALID_STATE"
    assert report["cancelled"] == "E_CANCELLED" and report["child_exitcode"] == 0
    assert all(report[k] is True for k in ("suffix_zeroed", "released_zeroed", "replay_bit_exact"))


def test_missing_or_unexpected_error_is_fatal():
    def wrong():
        raise EngineError(ErrorCode.E_LIMIT, "test")

    with pytest.raises(RuntimeError):
        expect(ErrorCode.E_CANCELLED, lambda: None)
    with pytest.raises(EngineError, match="E_LIMIT"):
        expect(ErrorCode.E_CANCELLED, wrong)
    with pytest.raises(RuntimeError):
        require(False, "test")
