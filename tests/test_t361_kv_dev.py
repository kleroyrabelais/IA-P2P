"""T-090/T-361. Inspecter le stockage conservé par alias après restitution."""
import pytest
import torch

from bench.t090_kv_dev import dev_engine, step
from p2pinfer import kv_dev_formats as formats
from p2pinfer.errors import EngineError


@pytest.mark.parametrize("bits,size", [(32, 61440), (8, 19200), (4, 11520)])
@pytest.mark.parametrize("incident", ["none", "pack", "restore"])
@torch.inference_mode()
def test_wipe(monkeypatch, bits, size, incident):
    engine = dev_engine()
    engine.kv_reserve("dev", 40)
    step(engine, torch.arange(32), 0).zero_()
    original = engine._sessions["dev"]
    owned = []
    own = formats._own

    def track(stack, x):
        owned.append(x)
        return own(stack, x)

    monkeypatch.setattr(formats, "_own", track)
    if incident == "pack":
        original.v.fill_(float("nan"))
    restore = engine.kv_restore

    def inspect(sid, snap):
        assert snap.k.any() and snap.v.any()
        if incident == "restore":
            raise RuntimeError("incident")
        restore(sid, snap)

    monkeypatch.setattr(engine, "kv_restore", inspect)

    def transfer():
        with formats.retained_page(engine, "dev", bits) as page:
            assert page.nbytes == size
            assert not owned[0].any() and not owned[1].any()
            engine.kv_release("dev")
            assert not original.k.any() and not original.v.any()
            page.restore(engine, "dev")
        assert engine._sessions["dev"].k.any()
        engine.kv_release("dev")

    if incident == "none":
        transfer()
    else:
        with pytest.raises(EngineError if incident == "pack" else RuntimeError):
            transfer()
        if incident == "pack":
            engine.kv_release("dev")
    assert not engine._sessions and owned
    assert all(not x.view(torch.uint8).any() for x in owned)


@pytest.mark.parametrize("bits", [4, 8, 32])
@torch.inference_mode()
def test_decode_error_bound(bits):
    engine = dev_engine()
    engine.kv_reserve("dev", 40)
    step(engine, torch.arange(32), 0).zero_()
    with formats.retained_page(engine, "dev", bits) as page:
        expected = step(engine, torch.tensor([32]), 32)
        engine.kv_release("dev")
        page.restore(engine, "dev")
        actual = step(engine, torch.tensor([32]), 32)
        assert (expected - actual).abs().max() <= {32: 0, 8: .1, 4: 2}[bits]
        engine.kv_release("dev")
        expected.zero_()
        actual.zero_()
