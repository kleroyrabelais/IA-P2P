import pytest
import torch

from bench.t075_mixed import engine, MixedEngine
from p2pinfer.chunks import Chunk
from p2pinfer.errors import EngineError


def test_cancel_middle_and_rollback():
    m = engine(MixedEngine)
    jobs = []
    for sid in ("a", "b", "c"):
        m.kv_reserve(sid, 8)
        jobs.append((Chunk(sid, 0, 3, False, 0), {"token_ids": torch.arange(3)}))

    def cancel(sid, layer):
        if sid == "b" and layer == 1:
            m.cancel(sid)

    m._between_layers_hook = cancel
    result = m.forward_batch(jobs)
    assert list(result) == ["a", "c"]
    a, c = result["a"]["logits"], result["c"]["logits"]
    assert torch.allclose(a, c, rtol=0, atol=1e-4)
    assert torch.equal(a.argmax(-1), c.argmax(-1))
    assert m._session("b").length == 0
    assert not m._session("b").k.any() and not m._session("b").v.any()
    assert m._session("a").length == m._session("c").length == 3
    assert "packed-v1" in m.numerical_class()

    def fail(sid, layer):
        if layer == 2:
            raise RuntimeError

    m._between_layers_hook = fail
    with pytest.raises(RuntimeError):
        m.forward_batch([jobs[1]])
    assert not m._session("b").k.any()
    assert m._session("b").length == 0


def test_duplicate_session_rejected_before_forward():
    m = engine(MixedEngine)
    m.kv_reserve("s", 4)
    job = Chunk("s", 0, 1, False, 0), {"token_ids": torch.tensor([2])}
    with pytest.raises(EngineError):
        m.forward_batch([job, job])
    assert m._session("s").length == 0
