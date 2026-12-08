"""Tests de la machine à états de session (§8.7, §8.9, §2.6, §20.1, §20.6)."""

from __future__ import annotations

import itertools
import math

import pytest

from p2pinfer.errors import ErrorCode, SessionError
from p2pinfer.session import (
    ALLOWED_TRANSITIONS,
    DEFAULT_RETENTION_TTL_S,
    TERMINAL_STATES,
    DegradedDeclaration,
    Session,
    SessionState as S,
    TokenLedger,
)

DECL = DegradedDeclaration(
    cause="node_slow", estimated_duration_s=30.0,
    performance_change="itl_x2", privacy_change="none",
)

# Chemin minimal (cible, déclaration) pour atteindre chaque état.
PATHS: dict[S, list[S]] = {
    S.CREATED: [],
    S.ADMITTING: [S.ADMITTING],
    S.LOADING: [S.ADMITTING, S.LOADING],
    S.READY: [S.ADMITTING, S.LOADING, S.READY],
    S.PREFILL: [S.ADMITTING, S.LOADING, S.READY, S.PREFILL],
    S.DECODE: [S.ADMITTING, S.LOADING, S.READY, S.PREFILL, S.DECODE],
    S.RETAINED: [S.ADMITTING, S.LOADING, S.READY, S.PREFILL, S.DECODE, S.RETAINED],
    S.DEGRADED: [S.ADMITTING, S.LOADING, S.READY, S.PREFILL, S.DECODE, S.DEGRADED],
    S.RECOVERING: [S.ADMITTING, S.LOADING, S.READY, S.PREFILL, S.RECOVERING],
    S.DRAINING: [S.ADMITTING, S.LOADING, S.READY, S.PREFILL, S.DRAINING],
    S.CLOSED: [S.ADMITTING, S.LOADING, S.READY, S.PREFILL, S.DRAINING, S.CLOSED],
    S.REJECTED: [S.ADMITTING, S.REJECTED],
    S.FAILED: [S.ADMITTING, S.LOADING, S.READY, S.PREFILL, S.RECOVERING, S.FAILED],
}


def new_session(**kw) -> Session:
    return Session("sess-1", 0.0, {"temperature": 0.7, "top_k": 40}, 1234, **kw)


def reach(state: S, **kw) -> Session:
    s = new_session(**kw)
    for i, to in enumerate(PATHS[state]):
        s.transition(to, "step", float(i + 1), degraded=DECL if to is S.DEGRADED else None)
    assert s.state is state
    return s


def code_of(excinfo) -> ErrorCode:
    return excinfo.value.code


# ------------------------------------------------------------------ table de transitions


def test_table_matches_spec_exactly():
    expected = {
        S.CREATED: {S.ADMITTING},
        S.ADMITTING: {S.LOADING, S.REJECTED},
        S.LOADING: {S.READY, S.REJECTED},
        S.READY: {S.PREFILL},
        S.PREFILL: {S.DECODE, S.RECOVERING, S.DRAINING},
        S.DECODE: {S.DECODE, S.DEGRADED, S.RECOVERING, S.DRAINING, S.RETAINED},
        S.RETAINED: {S.PREFILL, S.DRAINING},
        S.DEGRADED: {S.DECODE, S.RECOVERING},
        S.RECOVERING: {S.PREFILL, S.DECODE, S.FAILED},
        S.DRAINING: {S.CLOSED},
        S.CLOSED: set(), S.REJECTED: set(), S.FAILED: set(),
    }
    assert {k: set(v) for k, v in ALLOWED_TRANSITIONS.items()} == expected
    assert len(S) == 13


ALL_PAIRS = list(itertools.product(list(S), list(S)))


@pytest.mark.parametrize("src,dst", [p for p in ALL_PAIRS if p[1] in ALLOWED_TRANSITIONS[p[0]]])
def test_allowed_transition_passes(src, dst):
    s = reach(src)
    ev = s.transition(dst, "go", 100.0, degraded=DECL if dst is S.DEGRADED else None)
    assert s.state is dst
    assert (ev.from_state, ev.to_state, ev.reason, ev.time, ev.kind) == (src, dst, "go", 100.0, "transition")


@pytest.mark.parametrize("src,dst", [p for p in ALL_PAIRS if p[1] not in ALLOWED_TRANSITIONS[p[0]]])
def test_disallowed_transition_raises(src, dst):
    s = reach(src)
    before = len(s.journal)
    with pytest.raises(SessionError) as ei:
        s.transition(dst, "go", 100.0, degraded=DECL if dst is S.DEGRADED else None)
    assert code_of(ei) is ErrorCode.E_INVALID_STATE
    assert s.state is src and len(s.journal) == before


def test_decode_self_loop_rearms_timeout():
    s = reach(S.DECODE, timeouts={S.DECODE: 10.0})
    s.transition(S.DECODE, "token", 14.0)
    assert s.check_timeouts(23.9) is None
    assert s.check_timeouts(24.0).to_state is S.FAILED


def test_invalid_target_and_reason():
    s = new_session()
    with pytest.raises(SessionError) as ei:
        s.transition("ADMITTING", "go", 1.0)
    assert code_of(ei) is ErrorCode.E_MALFORMED
    for bad in ["", "Prompt: hello world", "x" * 65, 3, None]:
        with pytest.raises(SessionError) as ei:
            s.transition(S.ADMITTING, bad, 1.0)
        assert code_of(ei) is ErrorCode.E_MALFORMED
    assert s.state is S.CREATED and s.journal == ()


@pytest.mark.parametrize("bad", [math.nan, math.inf, "1", True, None])
def test_invalid_clock(bad):
    s = new_session()
    with pytest.raises(SessionError) as ei:
        s.transition(S.ADMITTING, "go", bad)
    assert code_of(ei) is ErrorCode.E_MALFORMED


def test_clock_must_be_monotonic():
    s = new_session()
    s.transition(S.ADMITTING, "go", 5.0)
    with pytest.raises(SessionError):
        s.transition(S.LOADING, "go", 4.0)
    assert s.state is S.ADMITTING


# ------------------------------------------------------------------ journal


def test_journal_append_only_and_complete():
    s = reach(S.CLOSED)
    j = s.journal
    assert [e.seq for e in j] == list(range(len(PATHS[S.CLOSED])))
    assert [e.to_state for e in j] == PATHS[S.CLOSED]
    assert all(a.to_state is b.from_state for a, b in zip(j, j[1:]))
    assert isinstance(j, tuple)
    with pytest.raises(Exception):
        j[0].reason = "x"  # type: ignore[misc]


# ------------------------------------------------------------------ annulation / fatal


@pytest.mark.parametrize("src", [st for st in S if st not in TERMINAL_STATES and st is not S.DRAINING])
def test_cancel_from_active_goes_draining(src):
    s = reach(src)
    ev = s.cancel("client_cancel", 100.0)
    assert s.state is S.DRAINING and ev.kind == "cancel"
    s.transition(S.CLOSED, "drained", 101.0)


def test_cancel_idempotent_in_draining():
    s = reach(S.DRAINING)
    n = len(s.journal)
    assert s.cancel("client_cancel", 100.0) is None
    assert len(s.journal) == n


@pytest.mark.parametrize("src", sorted(TERMINAL_STATES))
def test_cancel_and_fail_from_terminal_raise(src):
    s = reach(src)
    with pytest.raises(SessionError) as ei:
        s.cancel("client_cancel", 100.0)
    assert code_of(ei) is ErrorCode.E_INVALID_STATE
    with pytest.raises(SessionError):
        s.fail("fatal", 100.0)


@pytest.mark.parametrize("src", [st for st in S if st not in TERMINAL_STATES])
def test_fail_from_any_non_terminal(src):
    s = reach(src)
    ev = s.fail("manifest_mismatch", 100.0)
    assert s.state is S.FAILED and ev.kind == "fatal"
    assert s.export_state()["state"] == "FAILED"


# ------------------------------------------------------------------ timeouts


def test_default_timeouts_cover_all_non_terminal_states():
    s = new_session()
    assert set(s.timeouts) == set(S) - TERMINAL_STATES
    assert s.timeouts[S.RETAINED] == DEFAULT_RETENTION_TTL_S == 600.0


@pytest.mark.parametrize("src", [st for st in S if st not in TERMINAL_STATES and st is not S.RETAINED])
def test_timeout_leads_to_failed(src):
    s = reach(src)
    t0 = s.entered_at
    limit = s.timeouts[src]
    assert s.check_timeouts(t0 + limit - 0.001) is None
    ev = s.check_timeouts(t0 + limit)
    assert s.state is S.FAILED and ev.kind == "timeout"
    assert ev.reason == f"timeout:{src.value.lower()}"


def test_retention_ttl_expiry_goes_draining():
    s = reach(S.RETAINED, retention_ttl_s=120.0)
    t0 = s.entered_at
    assert s.deadline() == t0 + 120.0
    assert s.check_timeouts(t0 + 119.0) is None
    ev = s.check_timeouts(t0 + 120.0)
    assert s.state is S.DRAINING and ev.reason == "retention_ttl_expired"


def test_retained_next_turn_before_ttl():
    s = reach(S.RETAINED)
    s.transition(S.PREFILL, "next_turn", s.entered_at + 599.0)
    assert s.state is S.PREFILL


@pytest.mark.parametrize("src", sorted(TERMINAL_STATES))
def test_terminal_has_no_timeout(src):
    s = reach(src)
    assert s.deadline() is None
    assert s.check_timeouts(1e9) is None


def test_custom_timeouts_validation():
    s = new_session(timeouts={S.LOADING: 5.0})
    assert s.timeouts[S.LOADING] == 5.0
    for bad in [{S.CLOSED: 5.0}, {S.RETAINED: 5.0}, {"LOADING": 5.0}, {S.LOADING: 0},
                {S.LOADING: -1.0}, {S.LOADING: math.inf}, {S.LOADING: 1e12}, {S.LOADING: True}]:
        with pytest.raises(SessionError):
            new_session(timeouts=bad)
    for bad_ttl in [0, -5, math.nan, 1e12]:
        with pytest.raises(SessionError):
            new_session(retention_ttl_s=bad_ttl)


# ------------------------------------------------------------------ mode dégradé


def test_degraded_requires_declaration():
    s = reach(S.DECODE)
    with pytest.raises(SessionError) as ei:
        s.transition(S.DEGRADED, "slow", 50.0)
    assert code_of(ei) is ErrorCode.E_INVALID_STATE
    with pytest.raises(SessionError):
        s.transition(S.DEGRADED, "slow", 50.0, degraded={"cause": "x"})  # type: ignore[arg-type]
    assert s.state is S.DECODE
    s.transition(S.DEGRADED, "slow", 50.0, degraded=DECL)
    assert s.degraded_declaration is DECL
    assert s.export_state()["degraded"]["cause"] == "node_slow"
    s.transition(S.DECODE, "recovered", 51.0)
    assert s.degraded_declaration is None


def test_declaration_outside_degraded_refused():
    s = reach(S.DECODE)
    with pytest.raises(SessionError) as ei:
        s.transition(S.DRAINING, "done", 50.0, degraded=DECL)
    assert code_of(ei) is ErrorCode.E_MALFORMED


def test_declaration_validation():
    with pytest.raises(SessionError) as ei:
        DegradedDeclaration("relay", 10.0, "slower", "relay_sees_ciphertext", increases_exposure=True)
    assert code_of(ei) is ErrorCode.E_UNTRUSTED
    ok = DegradedDeclaration("relay", 10.0, "slower", "more_hops",
                             increases_exposure=True, explicit_consent=True)
    assert ok.explicit_consent
    for args in [("", 1.0, "a", "b"), ("c", 0.0, "a", "b"), ("c", math.nan, "a", "b"),
                 ("c", 1.0, "", "b"), ("c", 1.0, "a", "b" * 300), ("c", "1", "a", "b")]:
        with pytest.raises(SessionError):
            DegradedDeclaration(*args)


# ------------------------------------------------------------------ registre de tokens


def test_claim_dedup_and_single_owner():
    led = TokenLedger()
    assert led.claim(0, "node-a", "op-1") is True
    assert led.claim(0, "node-a", "op-1") is False  # retry dédupliqué
    with pytest.raises(SessionError) as ei:
        led.claim(0, "node-b", "op-2")
    assert code_of(ei) is ErrorCode.E_INVALID_STATE
    with pytest.raises(SessionError):
        led.claim(0, "node-b", "op-1")  # même op, autre propriétaire
    with pytest.raises(SessionError):
        led.claim(0, "node-a", "op-3")  # même propriétaire, autre opération
    assert led.active_claim(0).owner == "node-a"


def test_confirm_contiguous_and_immutable():
    led = TokenLedger()
    led.claim(0, "a", "op-0")
    led.claim(1, "a", "op-1")
    with pytest.raises(SessionError):
        led.confirm(1, 7)  # non contigu
    assert led.confirm(0, 42) is True
    assert led.confirm(0, 42) is False  # re-confirmation identique
    with pytest.raises(SessionError) as ei:
        led.confirm(0, 43)
    assert code_of(ei) is ErrorCode.E_INVALID_STATE
    assert led.confirm(1, 7, "op-1") is True
    assert led.confirmed == (42, 7) and led.next_index == 2
    assert led.active_claim(0) is None


def test_confirm_requires_owner_and_matching_op():
    led = TokenLedger()
    with pytest.raises(SessionError):
        led.confirm(0, 1)
    led.claim(0, "a", "op-0")
    with pytest.raises(SessionError):
        led.confirm(0, 1, "op-other")
    assert led.confirmed == ()


def test_claim_on_confirmed_index():
    led = TokenLedger()
    led.claim(0, "a", "op-0")
    led.confirm(0, 5)
    assert led.claim(0, "a", "op-0") is False  # retry tardif dédupliqué
    with pytest.raises(SessionError):
        led.claim(0, "b", "op-x")


def test_release_and_reassign():
    led = TokenLedger()
    led.claim(0, "a", "op-0")
    with pytest.raises(SessionError):
        led.release(0, "op-zz")
    led.release(0, "op-0")
    assert led.claim(0, "b", "op-1") is True


def test_ledger_input_validation_and_limits():
    led = TokenLedger(max_tokens=8, max_pending=2)
    for args in [(-1, "a", "op"), (8, "a", "op"), (True, "a", "op"), (1.0, "a", "op"),
                 (0, "", "op"), (0, "a b", "op"), (0, "a", "x" * 200), (0, None, "op")]:
        with pytest.raises(SessionError):
            led.claim(*args)
    led.claim(0, "a", "op-0")
    led.claim(1, "a", "op-1")
    with pytest.raises(SessionError) as ei:
        led.claim(2, "a", "op-2")
    assert code_of(ei) is ErrorCode.E_LIMIT
    for bad_tok in [-1, 2**31, True, 1.5]:
        with pytest.raises(SessionError):
            led.confirm(0, bad_tok)
    with pytest.raises(SessionError):
        TokenLedger(max_tokens=0)
    with pytest.raises(SessionError):
        TokenLedger(max_pending=10**6)


def test_session_token_flow_and_state_gating():
    s = reach(S.READY)
    with pytest.raises(SessionError):
        s.claim_token(0, "a", "op-0")
    s.transition(S.PREFILL, "go", 10.0)
    s.claim_token(0, "a", "op-0")
    s.confirm_token(0, 11)
    s.transition(S.DECODE, "go", 11.0)
    s.claim_token(1, "a", "op-1")
    s.confirm_token(1, 12)
    s.claim_token(2, "a", "op-2")
    s.transition(S.RECOVERING, "node_lost", 12.0)
    # l'ancien propriétaire est révoqué : il ne peut plus confirmer
    assert s.ledger.active_claim(2) is None
    with pytest.raises(SessionError):
        s.confirm_token(2, 13)  # confirmation interdite en RECOVERING
    s.claim_token(2, "b", "op-2b")
    s.transition(S.DECODE, "replica", 13.0)
    s.confirm_token(2, 13, "op-2b")
    s.transition(S.RETAINED, "turn_end", 14.0)
    with pytest.raises(SessionError):
        s.confirm_token(3, 1)
    assert s.ledger.confirmed == (11, 12, 13)


def test_failure_keeps_exportable_history():
    s = reach(S.PREFILL)
    s.transition(S.DECODE, "go", 10.0)
    for i, tok in enumerate([3, 1, 4]):
        s.claim_token(i, "a", f"op-{i}")
        s.confirm_token(i, tok)
    s.claim_token(3, "a", "op-3")
    s.fail("numeric_class", 20.0)
    st = s.export_state()
    assert st == {
        "session_id": "sess-1", "state": "FAILED", "confirmed_tokens": [3, 1, 4],
        "next_token_index": 3, "params": {"temperature": 0.7, "top_k": 40},
        "seed": 1234, "degraded": None,
    }
    st["confirmed_tokens"].append(9)
    st["params"]["temperature"] = 2.0
    assert s.ledger.confirmed == (3, 1, 4) and s.params["temperature"] == 0.7


def test_session_constructor_validation():
    for kw in [dict(session_id="bad id"), dict(seed=-1), dict(seed=2**64), dict(seed=True),
               dict(params=[1, 2]), dict(params={"t": math.nan}), dict(params={"t": [1]}),
               dict(params={f"k{i}": 1 for i in range(65)}), dict(now=math.inf)]:
        args = dict(session_id="s", now=0.0, params={}, seed=0)
        args.update(kw)
        with pytest.raises(SessionError):
            Session(**args)


def test_journal_has_no_token_content():
    s = reach(S.PREFILL)
    s.claim_token(0, "a", "op-0")
    s.confirm_token(0, 987654)
    s.transition(S.DECODE, "go", 10.0)
    assert all("987654" not in repr(e) for e in s.journal)


# ------------------------------------------------------------------ régressions (revue T-017)


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_huge_int_clock_refused_without_overflow(huge):
    s = new_session()
    with pytest.raises(SessionError) as ei:
        s.transition(S.ADMITTING, "go", huge)
    assert code_of(ei) is ErrorCode.E_MALFORMED
    with pytest.raises(SessionError):
        s.check_timeouts(huge)
    with pytest.raises(SessionError):
        Session("sess-1", huge, {}, 1)
    assert s.state is S.CREATED and s.journal == ()


def test_huge_int_durations_and_params_refused():
    with pytest.raises(SessionError) as ei:
        new_session(retention_ttl_s=10**400)
    assert code_of(ei) is ErrorCode.E_MALFORMED
    with pytest.raises(SessionError):
        new_session(timeouts={S.DECODE: 10**400})
    with pytest.raises(SessionError):
        DegradedDeclaration("c", 10**400, "p", "none")
    with pytest.raises(SessionError) as ei:
        Session("sess-1", 0.0, {"top_k": 10**400}, 1)
    assert code_of(ei) is ErrorCode.E_MALFORMED


def test_clock_monotonic_across_non_transition_calls():
    s = reach(S.DECODE)  # dernière transition à t=5
    assert s.check_timeouts(20.0) is None  # instant observé sans transition
    with pytest.raises(SessionError) as ei:
        s.transition(S.DECODE, "tok", 10.0)  # retour en arrière refusé
    assert code_of(ei) is ErrorCode.E_MALFORMED
    assert s.entered_at == 5.0
    d = reach(S.DRAINING)
    assert d.cancel("again", 50.0) is None
    with pytest.raises(SessionError):
        d.transition(S.CLOSED, "done", 40.0)


def test_late_retry_on_confirmed_index_requires_same_owner():
    led = TokenLedger()
    led.claim(0, "a", "op-0")
    led.confirm(0, 5)
    assert led.claim(0, "a", "op-0") is False
    with pytest.raises(SessionError) as ei:
        led.claim(0, "b", "op-0")  # même opération, autre propriétaire
    assert code_of(ei) is ErrorCode.E_INVALID_STATE
    assert led.confirmed == (5,)


def test_timeouts_mapping_read_only():
    s = new_session()
    with pytest.raises(TypeError):
        s.timeouts[S.DECODE] = math.nan  # type: ignore[index]
    assert s.timeouts[S.DECODE] == 60.0
