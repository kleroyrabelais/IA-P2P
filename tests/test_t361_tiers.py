"""T-361. Doubles CPU de T-360, y compris les écritures partielles."""
import pytest
import torch

from test_t360_kv_tiers import FakeEngine, MemoryFile, N, saved, seal, t360
from p2pinfer.errors import EngineError


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    # Le double CPU emprunte deux méthodes M1 qui synchronisent CUDA sans condition.
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)


def test_partial_save(saved, monkeypatch):
    x = saved
    t360.load(x.engine, x.meta, x.slot, x.buffers.stage, N + 1, x.t)
    x.slot.zero()
    layers = x.engine._sessions["s"].cache.layers
    with monkeypatch.context() as patch:
        patch.setattr(layers[1], "storage", None)
        with pytest.raises(TypeError):
            t360.save(x.engine, "s", x.slot, x.buffers.stage, x.t)
    assert x.buffers.clean()
    x.engine.kv_release("s")
    x.ref.close()


@pytest.mark.parametrize("incident", ["tags", "read", "auth", "none"])
def test_disk_wipe(saved, incident):
    x = saved
    sealed, file = seal(x)
    assert not any(x.buffers.io[:])
    if incident == "tags":
        sealed.tags.pop()
    elif incident == "read":
        file.data.pop()
    elif incident == "auth":
        file.data[t360.stride(N)] ^= 1
    try:
        if incident == "none":
            t360.unseal(sealed, x.meta, x.slot, x.buffers.io, x.t)
            assert x.slot.raw.any()
            x.slot.zero()
        else:
            with pytest.raises(EngineError):
                t360.unseal(sealed, x.meta, x.slot, x.buffers.io, x.t)
        assert x.buffers.clean() and not any(x.buffers.io[:])
    finally:
        sealed.close()
        x.ref.close()
    assert file.closed and not any(sealed.key)


def test_eviction_before_reuse(monkeypatch):
    engine = FakeEngine()
    erased = []
    erase = t360.Pool._erase_slot

    def inspect(pool, slot):
        assert slot.raw.any()
        erase(pool, slot)
        assert pool.free[-1] is slot and not slot.raw.any()
        erased.append(1)

    monkeypatch.setattr(t360.Pool, "_erase_slot", inspect)
    t360.protocol_b(engine, N, 24, 1, MemoryFile, "cpu", False)
    assert len(erased) > t360.SESSIONS


def test_eviction_and_abort(monkeypatch):
    engine = FakeEngine()
    copies = []
    close = t360.Reference.close

    def observe(ref):
        copies.extend(ref.kv)
        close(ref)

    class Full(MemoryFile):
        def write(self, *args):
            raise OSError("incident")

    monkeypatch.setattr(t360.Reference, "close", observe)
    with pytest.raises(OSError):
        t360.protocol_b(engine, N, 24, 1, Full, "cpu", False)
    assert not engine._sessions and copies and all(not x.any() for x in copies)
