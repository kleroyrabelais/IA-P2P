"""Coupure contiguë vérifiée hôte par hôte et verdict M2 v9 (CDC v9 §1.6, §10.1)."""

import itertools
import random
from fractions import Fraction

import pytest

from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.memory import (
    GIB, MAX_GROUPS, MIB, contiguous_plan, host_budget, m2_is_valid, m2_plan_verdict,
    usable_vram,
)


def _check_plan(plan, groups, budgets, overhead=0, tied=0, margin=Fraction(1, 10)):
    """Invariants : plages contiguës couvrant [0, n), budgets respectés, charges exactes."""
    assert plan.feasible
    pos, prev_host = 0, -1
    for s in plan.slices:
        assert s.start == pos and s.end > s.start and s.host > prev_host
        extra = tied if (s.end == len(groups) and s.start > 0) else 0
        assert s.subtotal == sum(groups[s.start:s.end]) + overhead + extra
        assert s.margin == -((-s.subtotal * margin.numerator) // margin.denominator)
        assert s.budget == budgets[s.host] and s.total <= s.budget
        pos, prev_host = s.end, s.host
    assert pos == len(groups)


# --- Exemple normatif de la v9 §1.6 ---------------------------------------------------------

def test_v9_example_sum_passes_but_no_contiguous_cut():
    gib = GIB
    groups = [15 * gib // 2, 5 * gib // 2]      # 7,5 et 2,5 Gio, tous frais compris
    budgets = [7 * gib, 7 * gib]
    assert sum(budgets) >= sum(groups) * 11 // 10  # le premier filtre (somme) passe
    plan = contiguous_plan(groups, budgets)
    assert not plan.feasible and plan.slices == ()
    v = m2_plan_verdict(groups, budgets)
    assert not v.valid and v.single_hosts == ()
    assert any("contiguë" in r for r in v.reasons)


def test_sum_filter_alone_accepts_what_plan_refuses():
    """m2_is_valid (somme) accepte un cas que la coupure par hôte refuse."""
    totals = [8 * GIB, 8 * GIB]                  # 7 Gio utiles chacun (8 − 1)
    budgets = [usable_vram(t) for t in totals]
    assert budgets == [7 * GIB, 7 * GIB]
    assert m2_is_valid(10 * GIB, 0, 0, totals).valid
    assert not m2_plan_verdict([15 * GIB // 2, 5 * GIB // 2], budgets).valid


# --- Plans admissibles ----------------------------------------------------------------------

def test_two_host_split_valid():
    groups = [GIB] * 12                          # 12 groupes de 1 Gio
    budgets = [7 * GIB, 7 * GIB]
    v = m2_plan_verdict(groups, budgets)
    assert v.valid, v.reasons
    _check_plan(v.plan, groups, budgets)
    assert [(s.host, s.start, s.end) for s in v.plan.slices] == [(0, 0, 6), (1, 6, 12)]


def test_single_host_sufficient_is_not_m2():
    groups = [GIB] * 8
    v = m2_plan_verdict(groups, [16 * GIB, 7 * GIB])
    assert not v.valid and v.single_hosts == (0,)
    assert len(v.plan.slices) == 1               # le plan existe, mais sur un seul hôte


def test_single_host_list_covers_every_host_regardless_of_order():
    v = m2_plan_verdict([GIB] * 4, [2 * GIB, 16 * GIB])
    assert v.single_hosts == (1,) and not v.valid


def test_one_host_only_refused():
    v = m2_plan_verdict([GIB], [GIB // 2])
    assert not v.valid
    assert any("deux hôtes" in r for r in v.reasons)


def test_host_overhead_charged_per_used_host():
    groups = [GIB] * 10
    budgets = [7 * GIB, 7 * GIB]
    assert contiguous_plan(groups, budgets).feasible
    # 1,5 Gio de frais fixes par hôte : 5 + 1,5 = 6,5 → 7,15 Gio avec la marge > 7 Gio
    assert not contiguous_plan(groups, budgets, host_overhead=3 * GIB // 2).feasible
    plan = contiguous_plan(groups, budgets, host_overhead=GIB)
    _check_plan(plan, groups, budgets, overhead=GIB)


def test_host_overhead_per_host_list():
    groups = [GIB] * 10
    plan = contiguous_plan(groups, [7 * GIB, 7 * GIB], host_overhead=[0, 2 * GIB])
    assert plan.feasible
    assert [s.end - s.start for s in plan.slices] == [6, 4]


def test_tied_copy_charged_when_head_on_another_host():
    groups = [GIB] * 10
    cap = 6 * GIB + -(-6 * GIB // 10)            # 6 Gio + marge 10 % arrondie
    budgets = [cap, cap]
    assert contiguous_plan(groups, budgets).feasible
    # la copie de 3 Gio de la tête liée rend la seconde plage (4 + 3 Gio) trop lourde
    assert not contiguous_plan(groups, budgets, tied_copy_bytes=3 * GIB).feasible
    plan = contiguous_plan(groups, budgets, tied_copy_bytes=GIB)
    _check_plan(plan, groups, budgets, tied=GIB)
    assert plan.slices[-1].subtotal == 5 * GIB    # 4 groupes + copie de 1 Gio


def test_tied_copy_not_charged_on_single_host():
    plan = contiguous_plan([GIB] * 4, [5 * GIB], tied_copy_bytes=10 * GIB)
    assert plan.feasible and plan.slices[0].subtotal == 4 * GIB


def test_chain_order_matters_and_hosts_may_be_skipped():
    groups = [6 * GIB, GIB]
    assert contiguous_plan(groups, [7 * GIB, 2 * GIB]).feasible
    assert not contiguous_plan(groups, [2 * GIB, 7 * GIB]).feasible
    plan = contiguous_plan(groups, [7 * GIB, 100 * MIB, 2 * GIB])   # hôte 1 trop petit
    assert [s.host for s in plan.slices] == [0, 2]


def test_margin_boundary_exact():
    sub = 10 * GIB + 7                            # ceil(10 %) sur un sous-total non divisible
    need = sub + -(-sub // 10)
    assert contiguous_plan([sub], [need]).feasible
    assert not contiguous_plan([sub], [need - 1]).feasible
    assert not contiguous_plan([sub], [need], margin="0.2").feasible


def test_zero_budget_host_unused():
    plan = contiguous_plan([GIB, GIB], [0, 3 * GIB])
    assert plan.feasible and [s.host for s in plan.slices] == [1]


# --- Exactitude : comparaison à une recherche exhaustive ------------------------------------

def _brute(groups, budgets, overhead, tied):
    n, hosts = len(groups), len(budgets)
    for cuts in itertools.combinations_with_replacement(range(n + 1), hosts - 1):
        bounds = (0, *cuts, n)
        ok = True
        for h in range(hosts):
            s, e = bounds[h], bounds[h + 1]
            if s == e:
                continue
            sub = sum(groups[s:e]) + overhead + (tied if e == n and s > 0 else 0)
            if sub + -(-sub // 10) > budgets[h]:
                ok = False
                break
        if ok:
            return True
    return False


def test_matches_exhaustive_search():
    rng = random.Random(28)
    for _ in range(600):
        n, hosts = rng.randint(1, 7), rng.randint(1, 4)
        groups = [rng.randint(0, 10) for _ in range(n)]
        budgets = [rng.randint(0, 40) for _ in range(hosts)]
        overhead, tied = rng.choice([0, 0, 1, 3]), rng.choice([0, 0, 2, 5])
        plan = contiguous_plan(groups, budgets, host_overhead=overhead, tied_copy_bytes=tied)
        assert plan.feasible == _brute(groups, budgets, overhead, tied), (groups, budgets)
        if plan.feasible:
            _check_plan(plan, groups, budgets, overhead=overhead, tied=tied)


# --- Budget local ---------------------------------------------------------------------------

def test_host_budget_quota_and_commitments():
    assert host_budget(16 * GIB) == 16 * GIB - 2 * GIB + 2 * GIB // 5  # réserve ceil(10 %)
    assert host_budget(16 * GIB) == usable_vram(16 * GIB)
    assert host_budget(16 * GIB, quota=8 * GIB) == 8 * GIB
    assert host_budget(16 * GIB, quota=8 * GIB, committed=3 * GIB) == 5 * GIB
    assert host_budget(8 * GIB, committed=100 * GIB) == 0
    assert host_budget(GIB // 2) == 0


# --- Entrées non fiables --------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, code", [
    (dict(group_bytes=[], host_budgets=[1]), ErrorCode.E_LIMIT),
    (dict(group_bytes=[1], host_budgets=[]), ErrorCode.E_LIMIT),
    (dict(group_bytes="12", host_budgets=[1]), ErrorCode.E_MALFORMED),
    (dict(group_bytes=[1], host_budgets=(x for x in [1])), ErrorCode.E_MALFORMED),
    (dict(group_bytes=[1.5], host_budgets=[1]), ErrorCode.E_MALFORMED),
    (dict(group_bytes=[True], host_budgets=[1]), ErrorCode.E_MALFORMED),
    (dict(group_bytes=[-1], host_budgets=[1]), ErrorCode.E_LIMIT),
    (dict(group_bytes=[1] * (MAX_GROUPS + 1), host_budgets=[1]), ErrorCode.E_LIMIT),
    (dict(group_bytes=[1 << 49, 1 << 49, 1 << 49], host_budgets=[1]), ErrorCode.E_LIMIT),
    (dict(group_bytes=[1], host_budgets=[1, 1], host_overhead=[0]), ErrorCode.E_MALFORMED),
    (dict(group_bytes=[1], host_budgets=[1], host_overhead=-1), ErrorCode.E_LIMIT),
    (dict(group_bytes=[1], host_budgets=[1], tied_copy_bytes=None), ErrorCode.E_MALFORMED),
    (dict(group_bytes=[1], host_budgets=[1], margin=0.05), ErrorCode.E_LIMIT),
    (dict(group_bytes=[1], host_budgets=[1], margin="1e9"), ErrorCode.E_MALFORMED),
])
@pytest.mark.parametrize("fn", [contiguous_plan, m2_plan_verdict])
def test_rejects_invalid_inputs(fn, kwargs, code):
    kw = dict(kwargs)
    with pytest.raises(AdmissionError) as e:
        fn(kw.pop("group_bytes"), kw.pop("host_budgets"), **kw)
    assert e.value.code == code


def test_host_budget_rejects_invalid():
    with pytest.raises(AdmissionError) as e:
        host_budget(GIB, quota=-1)
    assert e.value.code == ErrorCode.E_LIMIT
    with pytest.raises(AdmissionError):
        host_budget(GIB, committed=1.0)
