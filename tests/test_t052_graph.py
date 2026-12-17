import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from bench.t052_graph import COUNT, CONTEXTS, RUNS, DecodeGraph, REFERENCE, check_reference, copy_prefix
from bench.e1_m1_qwen import verdict
from p2pinfer.qwen_m1 import _cache


def test_replay_order_and_capacity():
    g = DecodeGraph.__new__(DecodeGraph)
    g.n = g.cursor = 8
    g.capacity = 10
    g.token = Mock()
    g.steps = [(Mock(), object()), (Mock(), object())]
    for i, (graph, expected) in enumerate(g.steps):
        assert g.decode(i) is expected
        graph.replay.assert_called_once_with()
        g.token.fill_.assert_called_with(i)
    with pytest.raises(ValueError):
        g.decode(2)
    assert g.token.fill_.call_count == 2


def test_same_reference_required():
    ref = json.loads(REFERENCE.read_bytes())
    for key in ("seed", "shards_sha256", "prompt", "batch", "generation"):
        with pytest.raises(ValueError, match=key):
            check_reference({**ref, key: None}, ref)


def test_copy_only_confirmed_prefix(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    src, dst = (_cache(28, 4, "cpu") for _ in range(2))
    for i, layer in enumerate(src.layers):
        layer.crop(3)
        layer.storage.fill_(i + 1)
    with pytest.raises(ValueError):
        copy_prefix(src, src, 3)
    with pytest.raises(ValueError):
        copy_prefix(src, dst, 2)
    copy_prefix(src, dst, 3)
    for i, layer in enumerate(dst.layers):
        assert not src.layers[i].storage.any()
        assert layer.length == 3
        assert (layer.storage[:, :, :, :3] == i + 1).all()
        assert not layer.storage[:, :, :, 3:].any()


@pytest.mark.parametrize("filename", ["t052_graph_rtx5090.json", "t052_graph_paired_rtx5090.json"])
def test_graph_measurements(filename):
    root = Path(__file__).resolve().parents[1] / "bench/results"
    report = json.loads((root / filename).read_bytes())
    ref = json.loads(REFERENCE.read_bytes())
    check_reference(report, ref)
    assert report["numerical_class"] != ref["numerical_class"]
    assert report["same_tokens_as_e1"]
    assert verdict(report["contexts"]) == (report["verdict"], report["reasons"])
    for n in CONTEXTS:
        row = report["contexts"][str(n)]
        assert row["tokens_sha256"] == ref["contexts"][str(n)]["tokens_sha256"]
        assert row["kv_bytes"] == (n + COUNT - 1) * 57344
        assert len(row["ttft"]["runs_ms"]) == len(row["itl"]["runs_ms"]) == RUNS
        assert all(len(series) == COUNT - 1 for series in row["itl"]["runs_ms"])


def test_paired_rows():
    root = REFERENCE.parent
    report = json.loads((root / "t052_graph_transfer_rtx5090.json").read_bytes())
    control = json.loads((root / "t052_graph_paired_rtx5090.json").read_bytes())
    check_reference(report, control)
    assert control["paired"] and report["same_tokens_as_e1"]
    for n in CONTEXTS:
        rows = report["pairs"][str(n)]
        measured = control["contexts"][str(n)]
        assert len(rows) == RUNS
        for i, pair in enumerate(rows):
            assert list(pair) == (["continuous", "split"] if i % 2 else ["split", "continuous"])
            assert pair["continuous"]["ttft_ms"] == measured["ttft"]["runs_ms"][i]
            assert pair["continuous"]["first_itl_ms"] == measured["itl"]["runs_ms"][i][0]
            assert 0 < pair["split"]["transfer_ms"] < pair["split"]["first_itl_ms"]
