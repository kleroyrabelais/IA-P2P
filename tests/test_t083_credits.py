"""T-083 : invariants de la simulation des crédits."""
from dataclasses import replace

import pytest

from bench.t083_credits import (ATTACKS, CANDIDATE, NAIVE, SUSPECTS, duplicate_claims, flood, replication_cost, simulate,
                                summarize, wfq)


@pytest.mark.parametrize("attack", ATTACKS)
def test_reproducible(attack):
    assert simulate(CANDIDATE, attack, 1) == simulate(CANDIDATE, attack, 1)


def test_without_policy_honest_work_is_paid_exactly():
    r = simulate(NAIVE, "none", 3)
    assert r["honest_unpaid_share"] == r["newcomer_unpaid_share"] == r["unearned_share"] == 0
    assert r["audit_cost"] == 0 and r["honest_excluded"] == 0 and r["idle_balance_kept"] == 1


def test_naive_policy_pays_fraud_and_candidate_limits_it():
    for attack in ATTACKS[1:]:
        naive, candidate = simulate(NAIVE, attack, 2), simulate(CANDIDATE, attack, 2)
        assert naive["detected_day"] is None and naive["unearned_share"] > 0.05
        assert candidate["unearned_share"] < naive["unearned_share"] / 4
        assert candidate["detected_day"] is not None


def test_contest_window_matters_when_detection_is_quick():
    without = simulate(replace(CANDIDATE, contest_days=0, audit_new=0.02), "falsify_100", 5)
    kept = simulate(replace(CANDIDATE, contest_days=3, audit_new=0.02), "falsify_100", 5)
    assert kept["unearned_share"] <= without["unearned_share"]


def test_pair_cap_clips_honest_work():
    loose, tight = (simulate(replace(CANDIDATE, pair_cap=c), "none", 1)["honest_unpaid_share"] for c in (24, 2))
    assert loose < tight


def test_sybil_renews_identities():
    assert simulate(CANDIDATE, "sybil", 1)["identities_used"] > SUSPECTS


def test_duplicate_is_paid_once_and_mirror_cost():
    assert duplicate_claims(1) == duplicate_claims(3) == 1
    assert replication_cost(1.0, 0.1) == pytest.approx(2.1)


@pytest.mark.parametrize("bonus", [0.0, 1.0, 4.0])
def test_wfq_shares_and_bounded_wait(bonus):
    r = wfq(bonus, 4)
    assert r["jain_weighted"] > 0.99
    assert r["top_user_share"] <= r["top_weight_share"] + 0.02
    assert r["occasional_wait_max"] <= r["wait_bound"]


def test_flood_slows_others_without_starving_them():
    r = flood(0.5, 1)
    assert r["flood_others_wait_p95"] > r["calm_others_wait_p95"]
    assert min(r["flood_others_served"], r["calm_others_served"]) > 0.95


def test_pair_cap_is_the_only_barrier_when_audits_are_evaded():
    blind = replace(CANDIDATE, audit_new=0.0, audit_floor=0.0)
    capped, free = (simulate(replace(blind, pair_cap=c), "ring", 1)["unearned_share"] for c in (12, float("inf")))
    assert 0.1 < capped < free


def test_summary_ignores_missing_values():
    assert "x" not in summarize([{"x": None}])
    assert summarize([{"x": 1}, {"x": None}, {"x": 3}])["x"]["median"] == 2
