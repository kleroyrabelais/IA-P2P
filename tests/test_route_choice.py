from dataclasses import replace

import pytest

from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.route_choice import (
    MAX_ROUTES, MAX_STEPS, MAX_US, ActiveRoute, RouteEstimate, choose_route,
)

A = RouteEstimate("a", "private", "model1", 900, 100, 0, 0, 0)
B = replace(A, route_id="b", itl_p95_us=700)
ACTIVE = ActiveRoute("a", True, True, 1)


def pick(routes, active=ACTIVE, steps=10):
    return choose_route(routes, trust_scope="private", compatibility_id="model1",
                        active=active, expected_steps=steps)


def test_initial_cost_trace_and_tie():
    cold = replace(B, queue_us=1, ready_us=1999)
    routes = [cold, A]
    decision = pick(routes, None)
    assert routes == [cold, A]
    assert decision == pick((A, cold), None)
    assert decision.version == "interactive-v1"
    assert decision.weights == (1, 1, 1, 1, 1)
    assert (decision.chosen_id, decision.reason, decision.reroutes_left) == ("a", "initial", None)
    score = decision.scores[1]
    assert (score.step_us, score.fixed_us, score.total_us) == (800, 2000, 10000)
    assert pick(routes, None, 11).chosen_id == "b"


@pytest.mark.parametrize("changes,reason", [
    ({"degraded": False}, "stable"),
    ({"at_sync_point": False}, "outside_sync"),
    ({"reroutes_left": 0}, "budget_exhausted"),
])
def test_sticky(changes, reason):
    active = replace(ACTIVE, **changes)
    decision = pick([A, B], active)
    assert decision.scores[1].blockers == (reason,)
    assert (decision.chosen_id, decision.reason) == ("a", "keep")
    assert decision.reroutes_left == active.reroutes_left


def test_strict_gain_includes_head_and_filters_before_minimum():
    borderline = replace(B, head_us=150)
    assert pick([A, borderline]).scores[1].blockers == ("gain_le_15pct",)
    eligible = replace(borderline, route_id="c", head_us=149, migration_us=100)
    result = pick([A, borderline, eligible])
    assert (result.chosen_id, result.reason, result.reroutes_left) == ("c", "reroute", 0)
    assert ACTIVE.reroutes_left == 1


def test_amortization_strict_and_remaining_queue():
    target = replace(B, queue_us=100, ready_us=900, migration_us=1000)
    for steps in (9, 10):
        decision = pick([A, target], steps=steps)
        assert decision.scores[1].blockers == ("not_amortized",)
        assert decision.chosen_id == "a"
    assert pick([A, target], steps=11).chosen_id == "b"
    assert pick([replace(A, queue_us=1), target]).chosen_id == "b"


@pytest.mark.parametrize("active", [None, ACTIVE])
@pytest.mark.parametrize("changes,code", [
    ({"trust_scope": "other"}, ErrorCode.E_UNTRUSTED),
    ({"compatibility_id": "other"}, ErrorCode.E_INVALID_STATE),
    ({"route_id": "a"}, ErrorCode.E_MALFORMED),
    ({"route_id": "bad\n"}, ErrorCode.E_MALFORMED),
    ({"head_us": True}, ErrorCode.E_MALFORMED),
    ({"ready_us": float("inf")}, ErrorCode.E_MALFORMED),
    ({"queue_us": float("nan")}, ErrorCode.E_MALFORMED),
    ({"itl_p95_us": 0}, ErrorCode.E_LIMIT),
    ({"migration_us": -1}, ErrorCode.E_LIMIT),
    ({"head_us": 10**500}, ErrorCode.E_LIMIT),
])
def test_invalid_candidate(changes, code, active):
    with pytest.raises(AdmissionError) as caught:
        pick([A, replace(B, **changes)], active)
    assert caught.value.code == code


@pytest.mark.parametrize("routes,active,steps,code", [
    ([], None, 1, ErrorCode.E_NO_CAPACITY),
    ([A] * (MAX_ROUTES + 1), None, 1, ErrorCode.E_LIMIT),
    ([None], None, 1, ErrorCode.E_MALFORMED),
    ([B], ACTIVE, 1, ErrorCode.E_INVALID_STATE),
    ([replace(A, ready_us=1)], ACTIVE, 1, ErrorCode.E_INVALID_STATE),
    ([replace(A, migration_us=1)], None, 1, ErrorCode.E_INVALID_STATE),
    ([A], replace(ACTIVE, at_sync_point=1), 1, ErrorCode.E_MALFORMED),
    ([A], replace(ACTIVE, reroutes_left=-1), 1, ErrorCode.E_LIMIT),
    ([A], ACTIVE, True, ErrorCode.E_MALFORMED),
    ([A], ACTIVE, 0, ErrorCode.E_LIMIT),
    ([A], ACTIVE, MAX_STEPS + 1, ErrorCode.E_LIMIT),
])
def test_invalid_context(routes, active, steps, code):
    with pytest.raises(AdmissionError) as caught:
        pick(routes, active, steps)
    assert caught.value.code == code


def test_exact_large_cost():
    decision = pick([replace(A, itl_p95_us=MAX_US)], steps=MAX_STEPS)
    assert decision.scores[0].total_us == (MAX_US + 100) * MAX_STEPS
