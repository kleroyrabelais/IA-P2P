import json
from dataclasses import replace
from pathlib import Path

import pytest

from p2pinfer.errors import SessionError
from p2pinfer.health import HealthDetector
from p2pinfer.hedging import StageIdentity, Winner
from p2pinfer.session import Session, SessionState
from p2pinfer.supervisor import Supervisor


def setup_control():
    session = Session("s", 0, {}, 1, max_tokens=64)
    for state in ("ADMITTING", "LOADING", "READY", "PREFILL", "DECODE"):
        session.transition(SessionState[state], "test", 0)
    clock = [0.]
    return Supervisor(session, "p", health=HealthDetector(clock=lambda: clock[0])), clock


def identity(i):
    return StageIdentity("s", 1, 2, "f"*64, "fp32", i, "b"*64)


def test_drain_retry_and_budget():
    c, _ = setup_control()
    step = c.begin(identity(0))
    assert c.drain() == ("p",)
    assert c.drain() == ()
    assert c.accept(step, "p", 1) is None
    with pytest.raises(SessionError):
        c.begin(identity(0))
    with pytest.raises(SessionError):
        c.recover(identity(1), "m", mirror=identity(1))
    assert c.recover(identity(0), "m", mirror=identity(0)) == "mirror"
    with pytest.raises(SessionError):
        c.begin(identity(1))
    retry = c.begin(identity(0))
    assert retry.token_index == step.token_index and retry.operation_id != step.operation_id
    assert c.accept(step, "p", 2) is None
    assert c.accept(retry, "m", 1) == Winner("m", None)
    assert c.drain() == ()
    with pytest.raises(SessionError):
        c.recover(identity(1), "j", restore=lambda: identity(1))


@pytest.mark.parametrize("change", [dict(session_id="other"), dict(kv_position=1),
                                     dict(kv_hash="c"*64), dict(numeric_class="fp16"),
                                     dict(weights_hash="e"*64), dict(end=3)])
def test_wrong_mirror_or_replay(change):
    c, _ = setup_control()
    c.drain()
    bad = replace(identity(0), **change)
    for options in (dict(mirror=bad), dict(restore=lambda: bad), {}):
        with pytest.raises(SessionError):
            c.recover(identity(0), "m", **options)
    assert c.recover(identity(0), "j", restore=lambda: identity(0)) == "journal"


@pytest.mark.parametrize("first,loser", [("p", "m"), ("m", "p"), (None, None)])
def test_slow_duplicate_and_cancellation(first, loser):
    c, clock = setup_control()
    for i in range(20):
        step = c.begin(identity(i))
        clock[0] += .02
        assert not c.hedge("m", identity(i))
        c.accept(step, "p", 1)
    step = c.begin(identity(20))
    assert not c.hedge("m", identity(20))
    clock[0] += .05
    assert not c.hedge("m", identity(19))
    assert c.hedge("m", identity(20))
    assert not c.hedge("x", identity(20))
    if first is None:
        assert c.drain() == ("p", "m")
        assert c.session.ledger.next_index == 20
    else:
        assert c.accept(step, first, 3) == Winner(first, loser)
        assert c.accept(step, loser, 4) is None
        assert c.active == first and c.session.ledger.next_index == 21
        assert c.drain() == ()


def test_two_host_evidence():
    path = Path(__file__).parents[1] / "bench/results/t081_lan_windows.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["cases"]
    assert sorted(row["case"] for row in rows) == ["dual", "journal", "late", "mirror", "planned"]
    for row in rows:
        case = row["case"]
        replay = case in ("dual", "journal")
        assert row["generated_count"] == 64 and row["same_as_reference"]
        assert row["contiguous_indices"] and row["journal_zeroed"]
        assert row["resume_index"] == (24 if case == "late" else 16)
        assert row["cancel"] == ([] if case == "planned" else ["remote"])
        assert row["replayed_entries"] == (16 if replay else 0)
        assert row["hedges"] == int(case == "late")
        if case == "late":
            assert row["late_ignored"] and row["injected_ms"] > 0
        if case in ("planned", "late"):
            assert row["ryzen"] == {"stop_complete": True, "kv_after_stop": 0}
        else:
            assert row["ryzen"] == {"worker_stopped": True, "delivered": 16, "withheld_index": 16}
