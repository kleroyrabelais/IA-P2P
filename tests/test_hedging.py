from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from p2pinfer.errors import ErrorCode, SessionError
from p2pinfer.hedging import (
    MAX_RETRIES, MAX_STAGES, DecodeStep, HedgeController, StageIdentity, Winner,
)
from p2pinfer.session import Session, SessionState


def setup_session(limit=1000, decode=True, **kwargs):
    session = Session("s", 0, {}, 1, max_tokens=limit)
    for state in ("ADMITTING", "LOADING", "READY", "PREFILL"):
        session.transition(SessionState[state], "test", 0)
    if decode:
        session.transition(SessionState.DECODE, "test", 0)
    return session, HedgeController(session, **kwargs)


def step(i, work=1):
    identity = StageIdentity("s", 0, 4, "a" * 64, "fp32", 10 + i, "b" * 64)
    return DecodeStep(f"op{i}", i, "p", identity, work, True)


def warm(c, n=20, work=1):
    for i in range(n):
        s = step(i, work)
        assert c.begin(s)
        assert c.accept(s, "p", valid=True, elapsed_ms=i + 1, token_id=i) == Winner("p", None)
    s = step(n)
    assert c.begin(s)
    return s


def hedge(c, s, ms=50, peer="m", replica="mirror", identity=None):
    return c.try_hedge(s, peer, identity or s.identity, replica=replica, elapsed_ms=ms)


def test_strict_p95_window_and_cold_start():
    _, c = setup_session(window=20)
    s = warm(c, 19, work=2)
    assert c.p95_ms(s.identity) is None and not hedge(c, s)
    c.accept(s, "p", valid=True, elapsed_ms=999, token_id=0)
    s = step(20)
    c.begin(s)
    assert c.p95_ms(s.identity) == 19
    assert not hedge(c, s, 18) and not hedge(c, s, 19)
    assert hedge(c, s, 20)
    assert c.accept(s, "p", valid=True, elapsed_ms=25, token_id=1) == Winner("p", "m")
    assert c.p95_ms(s.identity) == 25


def test_mirror_identity():
    _, c = setup_session()
    s = warm(c)
    for key, value in dict(weights_hash="c"*64, numeric_class="bf16", session_id="t",
                           kv_position=31, kv_hash="d"*64, start=1, end=5).items():
        assert not hedge(c, s, identity=replace(s.identity, **{key: value}))
    assert not hedge(c, s, peer="p")
    for kind in ("journal", "cold"):
        assert not hedge(c, s, replica=kind)
    assert c.work == (20, 0)
    assert hedge(c, s)
    assert not hedge(c, s, peer="other")


def test_sequential_stages_one_claim():
    session, c = setup_session(min_samples=1)
    first = replace(step(0), final=False)
    second = replace(step(0), primary="q", identity=replace(first.identity, start=4, end=8))
    assert c.begin(first) and not c.begin(first)
    claim = session.ledger.active_claim(0)
    with pytest.raises(SessionError):
        c.accept(first, "p", valid=True, elapsed_ms=10, token_id=0)
    assert c.accept(first, "p", valid=True, elapsed_ms=10)
    assert not c.begin(first)
    for patch in (dict(kv_position=11), dict(start=5)):
        with pytest.raises(SessionError):
            c.begin(replace(second, identity=replace(second.identity, **patch)))
    assert c.begin(second)
    assert session.ledger.active_claim(0) is claim
    assert c.p95_ms(second.identity) is None
    assert c.accept(first, "p", valid=True, elapsed_ms=1) is None
    assert c.accept(second, "q", valid=True, elapsed_ms=30, token_id=4)
    assert session.ledger.confirmed == (4,)
    assert (c.p95_ms(first.identity), c.p95_ms(second.identity)) == (10, 30)


@pytest.mark.parametrize("percent,units", [(5, 20), (10, 10)])
def test_weighted_budget_and_abort(percent, units):
    session, c = setup_session(budget_percent=percent, min_samples=1)
    s = warm(c, 1, units - 1)
    assert not hedge(c, s)
    c.accept(s, "p", valid=True, elapsed_ms=2, token_id=0)
    heavy = step(2, 2)
    assert c.begin(heavy) and not hedge(c, heavy)
    assert c.abort(heavy.operation_id) == ("p",)
    assert not c.begin(heavy)
    retry = replace(step(2), operation_id="retry")
    assert c.begin(retry) and hedge(c, retry)
    assert c.abort("retry") == ("p", "m")
    assert c.abort("retry") == ()
    assert session.ledger.active_claim(2) is None
    retry2 = replace(retry, operation_id="retry2")
    assert c.begin(retry2) and not hedge(c, retry2)
    assert c.work == (units, 1)


def race(fn):
    barrier = Barrier(8)

    def run(i):
        barrier.wait(timeout=5)
        return fn(i)

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(run, range(8)))


def test_racing_dispatch_and_responses():
    session, c = setup_session()
    s = warm(c, work=10)
    assert sum(race(lambda _: hedge(c, s))) == 1
    assert session.ledger.active_claim(20).owner == "p"
    results = race(lambda i: c.accept(s, "pm"[i % 2], valid=True, elapsed_ms=60, token_id=7))
    assert results.count(None) == 7
    assert next(filter(None, results)) in (Winner("p", "m"), Winner("m", "p"))
    assert session.ledger.confirmed == (*range(20), 7)
    assert c.work == (201, 1)
    assert not c.begin(s) and not hedge(c, s)


def test_invalid_then_mirror_wins():
    session, c = setup_session()
    s = warm(c)
    with pytest.raises(SessionError):
        c.accept(s, "m", valid=True, elapsed_ms=1, token_id=1)
    assert hedge(c, s)
    assert c.accept(s, "p", valid=False, elapsed_ms=50) is None
    with pytest.raises(SessionError):
        c.accept(s, "p", valid=True, elapsed_ms=50, token_id=True)
    assert c.accept(s, "m", valid=True, elapsed_ms=51, token_id=1) == Winner("m", "p")
    assert c.accept(s, "p", valid=True, elapsed_ms=52, token_id=2) is None
    assert session.ledger.confirmed[-1] == 1


def test_state_and_revocation():
    session, c = setup_session(decode=False)
    with pytest.raises(SessionError):
        c.begin(step(0))
    session.transition(SessionState.DECODE, "test", 0)
    s = warm(c)
    session.ledger.revoke_all()
    session.claim_token(20, "p", s.operation_id)
    with pytest.raises(SessionError):
        hedge(c, s)
    with pytest.raises(SessionError):
        c.accept(s, "p", valid=True, elapsed_ms=1, token_id=7)
    c.abort(s.operation_id)
    assert session.ledger.active_claim(20) is not None


@pytest.mark.parametrize("kwargs", [dict(budget_percent=p) for p in (4, 11, True, 5.0)]
                         + [dict(window=4097), dict(min_samples=0), dict(window=19)])
def test_bad_configuration(kwargs):
    with pytest.raises(SessionError):
        setup_session(**kwargs)


def test_malformed():
    _, c = setup_session()
    s = step(0)
    for patch in (dict(kv_position=-1), dict(end=0), dict(weights_hash="x"*64),
                  dict(numeric_class=""), dict(kv_hash="")):
        with pytest.raises(SessionError):
            replace(s.identity, **patch)
    for value in (True, -1, float("nan"), 2**63):
        with pytest.raises(SessionError):
            hedge(c, s, value)
        with pytest.raises(SessionError):
            replace(s, work=value)


@pytest.mark.parametrize("many_stages", [True, False])
def test_bounds_after_aborts(many_stages):
    session, c = setup_session(limit=1)
    s = step(0)
    count = MAX_STAGES if many_stages else MAX_RETRIES + 1
    for i in range(count + 1):
        request = replace(s, operation_id=str(i),
                          identity=replace(s.identity, end=i + 1) if many_stages else s.identity)
        if i == count:
            with pytest.raises(SessionError) as exc:
                c.begin(request)
            assert exc.value.code == ErrorCode.E_LIMIT
            assert session.ledger.active_claim(0) is None
        else:
            assert c.begin(request)
            c.abort(str(i))
