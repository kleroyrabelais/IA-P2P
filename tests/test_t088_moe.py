import pytest

torch = pytest.importorskip("torch")

from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.t088_moe import Oracle, PARTITIONS, Partitioned


@pytest.mark.parametrize("layout", [PARTITIONS, ((3, 2), (0, 1))])
def test_actual_dispatch(layout):
    oracle = Oracle()
    model = Partitioned(oracle, layout)
    seen = [0] * 4
    for shard in model.shards:
        for name, expert in shard.items():
            def record(module, inputs, i=int(name)):
                seen[i] += len(inputs[0])
            expert.register_forward_pre_hook(record)
    x = torch.randn(128, 32, generator=torch.Generator().manual_seed(356))
    a, b = oracle(x), model(x)
    assert torch.equal(a.ids, b.ids) and torch.equal(a.weights, b.weights)
    assert tuple(seen) == a.load == b.load
    assert sum(seen) == 256 and min(seen) > 0
    torch.testing.assert_close(a.logits, b.logits, atol=1e-6, rtol=0)


def test_tie_failure_and_replay():
    oracle = Oracle()
    model = Partitioned(oracle)
    x = torch.zeros(1, 32)
    expected = oracle(x)
    assert expected.ids.tolist() == [[0, 1]]
    assert model(x, unavailable=3).load == (1, 1, 0, 0)
    with pytest.raises(EngineError) as err:
        model(x, unavailable=1)
    assert err.value.code == ErrorCode.E_PEER_LOST
    assert not err.value.fatal and err.value.recovery == "select_other_node"
    torch.testing.assert_close(model(x).logits, expected.logits, atol=1e-6, rtol=0)


@pytest.mark.parametrize("layout", [((0, 1), (1, 3)), ((False, 1), (2, 3)), ((0, 1), (2, 4)), ()])
def test_invalid_layout(layout):
    with pytest.raises(EngineError) as err:
        Partitioned(Oracle(), layout)
    assert err.value.code == ErrorCode.E_MANIFEST_MISMATCH


@pytest.mark.parametrize("x", [torch.zeros(0, 32), torch.zeros(4097, 32), torch.zeros(1, 31),
                               torch.full((1, 32), torch.nan), torch.zeros(1, 32).double()])
def test_bad_input(x):
    with pytest.raises(EngineError) as err:
        Partitioned(Oracle())(x)
    assert err.value.code == ErrorCode.E_MALFORMED
