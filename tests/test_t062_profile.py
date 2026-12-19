from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from bench import t062_profile as profile
from bench import t312_logits as bench
from bench.m1_common import dump_compact, file_sha256
from bench.t052_graph import DecodeGraph
from p2pinfer.qwen_m1 import _cache

ROOT = bench.REFERENCE.parent
LOGITS = ROOT / "t312_logits_rtx5090.json"
TIMING = ROOT / "t052_graph_rtx5090.json"


def test_history_is_complete_but_blocked():
    result = profile.audit(profile.read(LOGITS), profile.read(TIMING))
    assert not result["candidate"]
    assert sum("non purgées" in x for x in result["blockers"]) == 12
    assert all(result["verdicts"]["logits"]["7"].values())
    assert len(result["itl"]) == 3


def synthetic():
    # Simule uniquement le format post-correction, sans publier de mesure.
    data, timing = profile.read(LOGITS), profile.read(TIMING)
    data["bench_sha256"] = file_sha256(Path(bench.__file__))
    timing.update(paired=False, bench_sha256=file_sha256(Path(profile.timing.__file__)))
    for config in data["configs"].values():
        for row in config["contexts"].values():
            graph = row["graph"]
            graph["release_nonzero"] = [[0, 0] for _ in range(bench.CANCELS + 3)]
            graph["static_outputs_nonzero_after_release"] = 0
            graph["checks"]["static_zeroed"] = True
    data["verdicts"] = bench.summarize(data["configs"])
    return data, timing


def test_candidate_requires_both_and_zero_buffers():
    data, timing = synthetic()
    dump_compact(data)
    assert profile.audit(data, timing)["candidate"]
    assert not profile.audit(data)["candidate"]
    row = data["configs"]["14"]["contexts"]["512"]["graph"]
    row["release_nonzero"][2][0] = 1
    row["checks"]["static_zeroed"] = False
    data["verdicts"] = bench.summarize(data["configs"])
    assert not profile.audit(data, timing)["candidate"]


@pytest.mark.parametrize("path", [
    "configs.7", "configs.mono.contexts.128", "verdicts.sequence", "choices_match_e1.512",
    "configs.14.bounds.0", "configs.7.contexts.512.input_tokens_sha256",
    "configs.21.contexts.128.comparisons.graph_after_cancel",
    "configs.mono.contexts.512.eager.abort_between_layers.0",
    "configs.14.contexts.2048.graph.cancel.3", "configs.14.contexts.128.graph.release_nonzero.1",
    "configs.7.contexts.128.eager.phases.running.3.0", "configs.7.contexts.128.graph.checks.suffix_zeroed",
    "configs.7.contexts.128.graph.phases.destroyed_trimmed",
])
def test_incomplete(path):
    data, _ = synthetic()
    obj = data
    *parts, last = path.split(".")
    for part in parts:
        obj = obj[int(part) if isinstance(obj, list) else part]
    obj.pop(int(last) if isinstance(obj, list) else last)
    with pytest.raises(ValueError):
        profile.audit(data)


@pytest.mark.parametrize("field,value", [
    ("positions", 159), ("first", 0), ("diverging", -1), ("max_abs_diff", float("nan")),
    ("sequence_equal", 1), ("sequence_equal", False), ("diverging_prefill", True),
])
def test_invalid_comparison(field, value):
    data = profile.read(LOGITS)
    data["configs"]["mono"]["contexts"]["128"]["comparisons"]["graph_vs_eager"][field] = value
    with pytest.raises(ValueError):
        profile.audit(data)


def test_same_choices_do_not_prove_identical_logits():
    data, timing = synthetic()
    result = data["configs"]["7"]["contexts"]["128"]["comparisons"]["graph_after_cancel"]
    result.update(logits_equal=False, diverging=1, diverging_prefill=1, first=0, max_abs_diff=0.)
    with pytest.raises(ValueError, match="verdicts"):
        profile.audit(data, timing)
    data["verdicts"] = bench.summarize(data["configs"])
    assert profile.audit(data, timing)["blockers"] == ["7 logits graph_after_cancel"]


@pytest.mark.parametrize("key", ["itl", "ttft"])
def test_missing_timing(key):
    data, timing = synthetic()
    runs = timing["contexts"]["2048"][key]["runs_ms"]
    (runs[0] if key == "itl" else runs).pop()
    with pytest.raises(ValueError):
        profile.audit(data, timing)


def test_memory_and_trials():
    data = profile.read(LOGITS)
    graph = data["configs"]["21"]["contexts"]["512"]["graph"]
    graph["phases"]["released_trimmed"][1] += 512
    with pytest.raises(ValueError, match="checks"):
        profile.audit(data)
    graph["phases"]["released_trimmed"][1] -= 512
    graph["cancel"][0]["pending"] = False
    with pytest.raises(ValueError, match="rejeu"):
        profile.audit(data)


def test_purge_in_place_cpu():
    for cls in (bench.StageGraph, DecodeGraph):
        stage = cls.__new__(cls)
        stage.n = 2
        stage.cache = _cache(1, 4, "cpu")
        storage = stage.cache.layers[0].storage
        storage.fill_(1)
        token = torch.ones(1, dtype=torch.long)
        stage.input = stage.token = token
        outputs = [torch.ones(4, dtype=torch.bfloat16) for _ in range(2)]
        stage.steps = [(Mock(), out) for out in outputs]
        if cls is bench.StageGraph:
            stage.crop(2)
            assert storage[:, :, :, :2].all() and not storage[:, :, :, 2:].any()
            assert not token.any() and not any(out.any() for out in outputs)
            for out in outputs:
                out.fill_(1)
            pipe = bench.AuditedGraphPipeline([stage], 4)
            pipe.release()
            assert pipe.residuals == [[0, 0]]
        else:
            stage.clear()
        assert not storage.any() and not token.any()
        for i, out in enumerate(outputs):
            assert not out.any() and stage.steps[i][1] is out


def test_no_broadcast_or_truncated_choices(monkeypatch):
    monkeypatch.setattr(bench, "QWEN_VOCAB", 4)
    pipe = Mock()
    pipe.step.return_value = torch.ones(1, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="sortie"):
        bench.run_session(pipe, [1, 2])
    with pytest.raises(ValueError, match="incomplet"):
        bench.run_session(pipe, [1, 2], [])


def test_stability_recomputed_from_raw_runs():
    data, timing = synthetic()
    itl = timing["contexts"]["128"]["itl"]
    itl["runs_ms"] = [[10.] * 16 + [12.] * 16 for _ in range(30)]
    itl.update(median_ms=11., p95_ms=12., iqr_ms=2., iqr_over_median=2/11)
    with pytest.raises(ValueError, match="stabilité"):
        profile.audit(data, timing)
    itl["stable"] = False
    timing["verdict"], timing["reasons"] = profile.timing.verdict(timing["contexts"])
    assert profile.audit(data, timing)["blockers"] == ["128 ITL instable"]


def test_cli(tmp_path):
    assert profile.main([str(LOGITS), "--graph", str(TIMING)]) == 1
    path = tmp_path / "duplicate.json"
    path.write_text('{"configs": {}, "configs": {}}')
    with pytest.raises(SystemExit) as exc:
        profile.main([str(path)])
    assert exc.value.code == 2


def test_greedy_ties_and_rejections():
    from bench.t062_greedy import greedy
    assert greedy(torch.tensor([-1., 2., 2.], dtype=torch.bfloat16), 0) == 1
    for invalid in ([], [1], [[1.]], [float("nan")], [float("inf")], [-float("inf")]):
        with pytest.raises(ValueError):
            greedy(torch.tensor(invalid), 0)
