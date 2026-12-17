import json
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from bench.t052_kv import handoff, send_layer
from p2pinfer.errors import EngineError, ErrorCode


@pytest.mark.parametrize("case", ["ok", "nan", "shape", "short"])
def test_layer(case):
    src = torch.ones((2, 1, 4, 10, 128), dtype=torch.bfloat16)
    dst = torch.zeros_like(src)
    tx, rx = socket.socketpair()
    with tx, rx, ThreadPoolExecutor(1) as pool:
        rx.settimeout(2)
        if case == "ok":
            assert send_layer(pool, tx, rx, src, dst, 7) == 7 * 2048
            assert torch.equal(src[:, :, :, :7], dst[:, :, :, :7])
            assert not dst[:, :, :, 7:].any()
            assert src.all()
            return
        if case == "nan":
            src.fill_(float("nan"))
        if case == "shape":
            src = src[..., :-1]
        if case == "short":
            tx.shutdown(socket.SHUT_WR)
        with pytest.raises(EngineError) as err:
            send_layer(pool, tx, rx, src, dst, 7)
        assert err.value.code == (ErrorCode.E_PEER_LOST if case == "short" else ErrorCode.E_MALFORMED)
        assert not dst.any()


def test_identity_checked_before_reserve():
    engine = Mock(_lock=RLock(), _sessions={"prefill": SimpleNamespace(cache=Mock())})
    with pytest.raises(EngineError) as err:
        handoff(engine, object(), 1)
    assert err.value.code == ErrorCode.E_NUMERIC_CLASS
    engine.kv_reserve.assert_not_called()


def test_published_comparisons():
    root = Path(__file__).resolve().parents[1] / "bench/results"
    report = json.loads((root / "t052_kv_rtx5090.json").read_bytes())
    assert report["manifest_sha256"] == json.loads((root / "signed_qwen_cuda.json").read_bytes())["manifest_sha256"]
    assert report["bit_exact_last_logits"] and report["sessions_released"]
    assert report["generated_count"] == 17
    assert [(r["context"], r["split"]) for r in report["results"]] == [
        (n, split) for n in (128, 512, 2048) for split in (False, True)]
    for row in report["results"]:
        samples = row["samples"]
        assert len(samples) == 6
        assert all(s["kv_bytes"] == (row["context"] * 57344 if row["split"] else 0) for s in samples)
        assert row["medians"] == {k: median(s[k] for s in samples) for k in samples[0]}
