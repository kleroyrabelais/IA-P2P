from dataclasses import replace

import pytest
import torch

from bench.t077_retention import setup
from p2pinfer.errors import AdmissionError, EngineError


def test_scope_and_exact_expiry():
    now = [0]
    c, s = setup(now)
    c.turn(s, (), (1, 2))
    kv, = c.engine._sessions.values()
    assert kv.k.any()
    now[0] = 599
    for field in ("network", "identity", "manifest", "session", "route"):
        other = replace(s, **{field: b"x"*len(getattr(s, field))})
        with pytest.raises(AdmissionError):
            c.turn(other, (1, 2), (3,))
        c.purge(other)
    with pytest.raises(AdmissionError):
        c.turn(s, (2, 1), (3,))
    assert c.stats()["sessions"] == 1
    now[0] = 600
    with pytest.raises(AdmissionError):
        c.turn(s, (1, 2), (3,))
    assert not kv.k.any() and not kv.v.any()
    assert c.stats() == dict(sessions=0, retained_bytes=0, purges=1)


def test_resume_resets_ttl_and_matches_reference():
    now = [0]
    c, s = setup(now)
    c.turn(s, (), (1, 2))
    now[0] = 590
    out = c.turn(s, (1, 2), (3,))
    ref, _ = setup(now)
    expected = ref.turn(s, (), (1, 2, 3))[-1:]
    assert torch.allclose(out, expected, rtol=0, atol=1e-4)
    now[0] = 600
    assert c.stats()["sessions"] == 1
    c.purge()
    assert c.stats()["retained_bytes"] == 0


def test_pressure_and_failure_purge():
    c, s = setup([0], 196608)
    c.turn(s, (), (1,))
    kv, = c.engine._sessions.values()
    other = replace(s, identity=b"x"*32)
    c.turn(other, (), (2,))
    assert not kv.k.any() and c.stats()["purges"] == 1

    def fail(*args):
        raise RuntimeError

    c.engine._between_layers_hook = fail
    with pytest.raises(EngineError):
        c.turn(other, (2,), (3,))
    assert c.stats()["purges"] == 2 and not c.engine._sessions
