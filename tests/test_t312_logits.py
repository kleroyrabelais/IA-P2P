import copy
import json
from pathlib import Path

import pytest
import torch

from bench.t312_logits import (CANCELS, COMPARISONS, CONTEXTS, CUTS, STEPS, GraphPipeline, bounds,
                               compare, summarize)
from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.qwen_m1 import _cache

REPORT = Path(__file__).resolve().parents[1] / "bench/results/t312_logits_rtx5090.json"


def logits():
    return torch.arange(40, dtype=torch.bfloat16).view(5, 8).clone()


def test_compare_separates_sequence_and_logits():
    a = logits()
    same = compare(a, a.clone(), 3)
    assert same["logits_equal"] and same["sequence_equal"] and same["first"] is None
    b = a.clone()
    b[1, 0] += 2
    b[4, 2] -= 3  # le maximum reste en dernière colonne
    diff = compare(b, a, 3)
    assert not diff["logits_equal"] and diff["sequence_equal"]
    assert (diff["first"], diff["diverging"], diff["diverging_prefill"]) == (1, 2, 1)
    assert diff["max_abs_diff"] == 3
    b[4, 0] = 100
    assert not compare(b, a, 3)["sequence_equal"]


def test_compare_is_bitwise():
    a = torch.zeros(3, 4, dtype=torch.bfloat16)
    result = compare(-a, a, 2)
    assert not result["logits_equal"] and result["diverging"] == 3 and result["max_abs_diff"] == 0


def test_compare_refuses_incompatible_passes():
    a = logits()
    for other in (a[:4], a.float(), a.masked_fill(a == 3, float("nan"))):
        with pytest.raises(ValueError):
            compare(other, a, 3)
    with pytest.raises(ValueError):
        compare(a, a, 5)  # aucun Decode


class FakeStage:
    """Écrit le KV dès la soumission, comme un rejeu que rien n'interrompt."""

    def __init__(self):
        self.cache, self.launches = _cache(2, 6, "cpu"), 0

    def write(self, start, end):
        self.launches += 1
        for layer in self.cache.layers:
            layer.storage[:, :, :, start:end] = 1

    def prefill(self, x):
        self.write(0, len(x))
        return x

    def launch(self, x, position):
        self.write(position, position + 1)
        return x

    def crop(self, length):
        for layer in self.cache.layers:
            layer.crop(length)

    def clear(self):
        self.crop(0)


@pytest.mark.parametrize("at", [0, 1])
def test_graph_cancel_stops_at_stage_boundary(at):
    stages = [FakeStage(), FakeStage()]
    pipe = GraphPipeline(stages, 6)
    pipe.step(torch.arange(3))
    pipe.step(torch.tensor([1]))
    with pytest.raises(EngineError) as exc:
        pipe.step(torch.tensor([1]), lambda k: k == at and pipe.cancel())
    assert exc.value.code == ErrorCode.E_CANCELLED
    assert [s.launches for s in stages] == [3, 2 + at] and pipe.cursor == 4
    for b in pipe.storages():
        assert b[:, :, :, :4].all() and not b[:, :, :, 4:].any()
    with pytest.raises(EngineError):
        pipe.step(torch.tensor([1]))
    assert stages[0].launches == 3
    pipe.release()
    assert pipe.usage()[0] == [0, 0] and not any(b.any() for b in pipe.storages())
    pipe.step(torch.arange(6))
    with pytest.raises(EngineError) as exc:
        pipe.step(torch.tensor([1]))
    assert exc.value.code == ErrorCode.E_LIMIT


def published():
    return json.loads(REPORT.read_bytes())


def test_published_report():
    report = published()
    assert report["verdicts"] == summarize(report["configs"])
    assert report["cuts"] == list(CUTS) and all(report["choices_match_e1"].values())
    for name, config in report["configs"].items():
        cut = None if name == "mono" else int(name)
        assert config["bounds"] == [list(b) for b in bounds(cut)]
        for n in CONTEXTS:
            row = config["contexts"][str(n)]
            # Mêmes entrées imposées dans toutes les configurations.
            for key in ("input_tokens_sha256", "choices_sha256"):
                assert row[key] == report["configs"]["mono"]["contexts"][str(n)][key]
            for mode in ("eager", "graph"):
                assert len(row[mode]["cancel"]) == CANCELS
                assert row[mode]["phases"]["running"][3] == [n + 8] * len(config["bounds"])
                assert row[mode]["phases"]["opened"][4] == 28 * (n + STEPS) * 2048
            first = config["bounds"][0][1]
            assert {c["layers_run"] for c in row["graph"]["cancel"]} == {first}


def test_summary_refuses_missing_pass():
    configs = published()["configs"]
    broken = copy.deepcopy(configs)
    del broken["7"]
    with pytest.raises(ValueError):
        summarize(broken)
    broken = copy.deepcopy(configs)
    del broken["14"]["contexts"]["512"]["comparisons"][COMPARISONS[0]]
    with pytest.raises(ValueError):
        summarize(broken)
    broken = copy.deepcopy(configs)
    broken["mono"]["contexts"]["128"]["comparisons"][COMPARISONS[1]]["positions"] -= 1
    with pytest.raises(ValueError):
        summarize(broken)
    broken = copy.deepcopy(configs)
    broken["21"]["contexts"]["2048"]["control_first"] = None
    with pytest.raises(ValueError):
        summarize(broken)
