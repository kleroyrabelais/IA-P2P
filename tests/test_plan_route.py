from dataclasses import replace

import pytest

from bench.t074_lan import RAM, plan
from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.plan_route import Allocation, RouteCursor, admitted_route
from p2pinfer.ready import PartitionState, ReadyRates, estimate_t_ready
from p2pinfer.route_choice import RouteEstimate
from p2pinfer.worker import local_fingerprint
from scripts.test_lan_cpu import MODEL


def candidate(host, cost, *, state=PartitionState.ACTIF, limit=10_000_000, size=RAM,
              confirmed=True, modify=lambda p: None):
    p = plan(host)
    modify(p)
    rates = ReadyRates(1000, 1000, 1000, 1, 1, 8000)
    ready = estimate_t_ready(1000, state, rates)
    estimate = RouteEstimate(host, "trust", "compat", cost, 0, 0, 0, 0)
    return admitted_route(p, {host: Allocation(host, size, ready, confirmed)}, estimate,
                          fingerprint=local_fingerprint(MODEL, 7), layers=MODEL.n_layers,
                          context=80, ready_limit_us=limit)


def cursor(*routes):
    return RouteCursor(routes, trust_scope="trust", compatibility_id="compat", expected_steps=64)


def test_cold_plan_and_ready_limit():
    cold = candidate("cold", 10, state=PartitionState.ABSENT)
    assert cold.ready_us == 6_000_000
    assert cursor(cold, candidate("hot", 100)).begin() == "hot"
    with pytest.raises(AdmissionError) as err:
        candidate("cold", 10, state=PartitionState.ABSENT, limit=5_999_999)
    assert err.value.code == ErrorCode.E_NO_CAPACITY


@pytest.mark.parametrize("kw", [dict(confirmed=False), dict(size=1), dict(size=RAM+1),
                               dict(modify=lambda p: p.update(feasible=False)),
                               dict(modify=lambda p: p.update(manifest_sha256="b"*64)),
                               dict(modify=lambda p: p.update(context=32)),
                               dict(modify=lambda p: p["slices"][0].update(layer_range=[1, 6]))])
def test_unusable_plan(kw):
    with pytest.raises(AdmissionError):
        candidate("x", 10, **kw)


def test_exact_threshold_sync_and_budget():
    active = candidate("first", 100)
    other = candidate("second", 85)
    c = cursor(active)
    def score(a, b):
        return c.reconsider([a, b], degraded=True, expected_steps=63)
    assert score(active, other).chosen_id == "first"
    assert c.begin() == "first"
    faster = replace(other, itl_p95_us=84)
    attempt = score(active, faster)
    assert attempt.chosen_id == "first" and "outside_sync" in attempt.scores[1].blockers
    with pytest.raises(AdmissionError):
        c.begin()
    c.confirmed()
    assert score(active, faster).chosen_id == "second"
    assert score(replace(active, itl_p95_us=10), faster).chosen_id == "second"
    with pytest.raises(AdmissionError):
        c.confirmed()
