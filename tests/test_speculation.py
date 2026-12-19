"""T-344, T-345, T-362, T-363. Sessions locales CPU."""
import pytest
import torch

from p2pinfer.engine import Phase, TorchReferenceEngine
from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict
from p2pinfer.sampling import SamplingParams
from p2pinfer.speculation import MAX_BRANCHES, MAX_DEPTH, Trial, choose, select_depth, verify

SESSION = bytes(16)
SID = SESSION.hex()
HISTORY = (2, 4, 1)
GREEDY = SamplingParams(temperature=0, seed=79)


@pytest.fixture(scope="module", autouse=True)
def cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def pipeline():
    cfg = ModelConfig(n_layers=3, vocab_size=16, max_context=32)
    weights = init_state_dict(cfg, 344)
    stages = tuple(TorchReferenceEngine() for _ in range(3))
    packet = {"token_ids": torch.tensor(HISTORY[:-1])}
    for i, stage in enumerate(stages):
        stage.load_partition(cfg, PartitionSpec(i, i + 1, i == 0, i == 2), weights)
        stage.kv_reserve(SID, 32)
        packet = stage.forward(SID, packet, 0, Phase.PREFILL)
    return stages


def normal(n, params=GREEDY):
    stages = pipeline()
    out = ()
    for i in range(n):
        out += verify(stages, SESSION, HISTORY + out, i, params).tokens
    return out, stages


def check_cache(stages, reference, length):
    for stage, ref in zip(stages, reference, strict=True):
        got, want = stage.kv_snapshot(SID), ref.kv_snapshot(SID)
        assert got.length == want.length == length
        for a, b in ((got.k, want.k), (got.v, want.v)):
            assert not a[:, length:].count_nonzero()
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("rank", range(5))
@pytest.mark.parametrize("tree", [False, True])
def test_each_rejection_and_bonus(rank, tree):
    expected, ref = normal(rank + 1)
    draft = expected[:rank] + ((expected[-1] + 1) % 16,) * (4 - rank)
    stages = pipeline()
    step = verify(stages, SESSION, HISTORY, 0, GREEDY, draft, tree=(draft,) if tree else ())
    assert step.tokens == expected
    assert step.accepted == rank and step.rejected_work == 4 - rank
    assert step.passes == 1 and step.peak_length == 7
    check_cache(stages, ref, 3 + rank)
    assert verify(stages, SESSION, HISTORY + expected, rank + 1, GREEDY).tokens == verify(
        ref, SESSION, HISTORY + expected, rank + 1, GREEDY).tokens


def test_nested_switches_follow_target():
    params = SamplingParams(seed=362, presence_penalty=0.3)
    expected, ref = normal(4, params)
    a, b, c, _ = expected
    tree = (((a + 1) % 16, b, c), (a, (b + 1) % 16, c), (a, b, c))
    stages = pipeline()
    step = verify(stages, SESSION, HISTORY, 0, params, tree=tree)
    assert step.tokens == expected
    assert (step.switches, step.passes, step.rejected_work) == (2, 3, 5)
    check_cache(stages, ref, 6)


def test_empty_tree_and_cap():
    stages = pipeline()
    paths = tuple((i,) for i in range(MAX_BRANCHES))
    for tree, code in [(paths + ((9,),), ErrorCode.E_LIMIT),
                       (((0,) * (MAX_DEPTH + 1),), ErrorCode.E_LIMIT),
                       (((),), ErrorCode.E_MALFORMED),
                       (((True,),), ErrorCode.E_MALFORMED),
                       (((16,),), ErrorCode.E_MALFORMED)]:
        with pytest.raises(EngineError) as err:
            verify(stages, SESSION, HISTORY, 0, GREEDY, tree=tree)
        assert err.value.code == code
    check_cache(stages, pipeline(), 2)
    assert verify(stages, SESSION, HISTORY, 0, GREEDY, tree=()).tokens == normal(1)[0]
    draft = normal(1)[0]
    assert verify(pipeline(), SESSION, HISTORY, 0, GREEDY, draft, tree=()).accepted == 1
    verify(pipeline(), SESSION, HISTORY, 0, GREEDY, tree=paths)


def test_late_failure_restores_all_stages(monkeypatch):
    stages = pipeline()
    last = stages[-1]
    forward = last.forward

    def fail_second_pass(sid, packet, pos, phase):
        if pos > 2:
            raise EngineError(ErrorCode.E_CANCELLED)
        return forward(sid, packet, pos, phase)

    monkeypatch.setattr(last, "forward", fail_second_pass)
    a, = normal(1)[0]
    with pytest.raises(EngineError, match="E_CANCELLED"):
        verify(stages, SESSION, HISTORY, 0, GREEDY, tree=(((a + 1) % 16,), (a,)))
    check_cache(stages, pipeline(), 2)


def test_controller():
    assert select_depth([Trial(1, 1, 0, 1, 0, False)], 1) == 0
    assert select_depth([Trial(4, 0, 0, 1, 0, True)], 1) == 0
    assert select_depth([Trial(4, 1, 1, 1, 3, True)], 1) == 0
    assert select_depth([Trial(1, 1, 0, 1, 0, True), Trial(3, 1, 0, 1, 0, True)], 1) == 3


@pytest.mark.parametrize("proposal", [0, None], ids=["simple", "tree"])
def test_uniform_distribution(proposal):
    logits = torch.zeros(4)
    params = SamplingParams(seed=344)
    counts = [0] * 4
    for i in range(10_000):
        counts[choose(logits, params, SESSION, i, (), proposal)] += 1
    assert sum((n - 2500) ** 2 / 2500 for n in counts) < 16.267  # 3 ddl, 0,1 %


def test_missing_stage():
    stages = pipeline()
    with pytest.raises(EngineError, match="E_MANIFEST_MISMATCH"):
        verify(stages[::2], SESSION, HISTORY, 0, GREEDY, (1,))
    check_cache(stages, pipeline(), 2)


def test_truncation_failure_still_visits_other_stages(monkeypatch):
    stages = pipeline()
    truncate = stages[1].kv_truncate
    attempts = []

    def fail_once(sid, pos):
        attempts.append(pos)
        if len(attempts) == 1:
            raise EngineError(ErrorCode.E_INTERNAL)
        truncate(sid, pos)

    monkeypatch.setattr(stages[1], "kv_truncate", fail_once)
    a, = normal(1)[0]
    with pytest.raises(EngineError, match="E_INVALID_STATE"):
        verify(stages, SESSION, HISTORY, 0, GREEDY, ((a + 1) % 16,))
    assert attempts == [3, 2]
    check_cache(stages, pipeline(), 2)
