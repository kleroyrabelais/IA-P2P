"""T-083 : simulation des crédits avant activation privée (CDC §13).

py -m bench.t083_credits --report bench/results/t083_credits.json

Tirages reproductibles. Aucun reçu réel, aucune signature, aucun crédit distribué. La simulation
compare des politiques sur les mêmes attaques ; elle ne prédit pas le comportement d'un vrai réseau.
"""
import argparse
import itertools
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

HONEST, SUSPECTS, DAYS, DAILY_WORK = 40, 4, 60, 4000
MIRROR_SHARES, HEDGE_BUDGETS = (0.0, 0.1, 0.25, 1.0), (0.0, 0.05, 0.10)
FALSE_ALARM = 1e-5  # audit honnête signalé à tort (tolérance numérique), hypothèse non mesurée


@dataclass(frozen=True)
class Policy:
    pair_cap: float = math.inf       # W payés par jour et par paire orientée
    probation_days: int = 0
    probation_cap: float = math.inf  # W payés par jour à une identité en probation
    audit_new: float = 0.0
    audit_floor: float = 0.0
    contest_days: int = 0
    half_life_days: float = math.inf
    strikes: int = 2                 # signaux requis avant exclusion (§12.5)


NAIVE = Policy()
CANDIDATE = Policy(pair_cap=12, probation_days=14, probation_cap=100, audit_new=0.15, audit_floor=0.05,
                   contest_days=3, half_life_days=28)
# ring : reçus mutuels fictifs à volonté. ring_under_cap : mêmes reçus, sous le plafond connu.
# sybil : comme le précédent, identités renouvelées à chaque exclusion ou fin de probation.
# falsify_x : vrai trafic, x % des sorties fausses. none : quatre nouveaux venus honnêtes.
ATTACKS = ("none", "ring", "ring_under_cap", "sybil", "falsify_100", "falsify_10")


def simulate(policy, attack, seed):
    """Un réseau pendant ``DAYS`` jours. Les quantités sont en unités W."""
    rng = np.random.default_rng(seed)
    n = HONEST + SUSPECTS
    suspect = np.arange(n) >= HONEST
    real_worker = attack in ("none", "falsify_100", "falsify_10")
    speed = rng.lognormal(0, 0.5, n)
    speed[suspect] = np.median(speed[:HONEST]) if real_worker else 0.0
    false_share = {"falsify_100": 1.0, "falsify_10": 0.1}.get(attack, 0.0)
    demand = rng.dirichlet(np.full(HONEST, 2.0))
    born = np.where(suspect, 0, -10_000)
    strikes, excluded = np.zeros(n, int), np.zeros(n, bool)
    confirmed, balance, useful = np.zeros(n), np.zeros(n), np.zeros(n)
    pending, audited, total, identities, detected = [], 0.0, 0.0, SUSPECTS, None
    for day in range(DAYS):
        if attack == "sybil":
            renew = suspect & (excluded | (day - born >= max(1, policy.probation_days)))
            born[renew], strikes[renew], excluded[renew] = day, 0, False
            identities += int(renew.sum())
        active = np.where(excluded, 0.0, speed)
        work = np.zeros((n, n), int)  # [demandeur, exécutant]
        for r, count in enumerate(rng.multinomial(DAILY_WORK, demand)):
            odds = active.copy()
            odds[r] = 0               # on ne se paie pas soi-même
            work[r] = rng.multinomial(count, odds / odds.sum())
        fake = np.zeros((n, n), int)
        fake[:, suspect] = rng.binomial(work[:, suspect], false_share)
        if attack in ("ring", "ring_under_cap", "sybil"):
            volume = 5 * DAILY_WORK // HONEST // (SUSPECTS - 1)
            if attack != "ring":
                volume = int(min(volume, policy.pair_cap))
            ring = np.outer(suspect & ~excluded, suspect & ~excluded) & ~np.eye(n, dtype=bool)
            fake[ring] = volume
            work = work + fake
        age = day - born
        checks = rng.binomial(work, np.where(age < policy.probation_days, policy.audit_new, policy.audit_floor))
        caught = rng.hypergeometric(fake, work - fake, checks)
        flagged = caught + rng.binomial(checks - caught, FALSE_ALARM)
        audited, total = audited + checks.sum(), total + work.sum()
        useful += (work - fake).sum(axis=0)
        paid = np.minimum(work - flagged, policy.pair_cap).sum(axis=0)
        paid = np.where(age < policy.probation_days, np.minimum(paid, policy.probation_cap), paid)
        strikes += flagged.sum(axis=0)
        excluded |= strikes >= policy.strikes
        if detected is None and excluded[suspect].any():
            detected = day
        # L'exclusion annule les crédits encore contestables, jamais les crédits confirmés.
        pending = [(d, np.where(excluded, 0, v)) for d, v in pending]
        pending.append((day + policy.contest_days, np.where(excluded, 0, paid)))
        balance *= 0.5 ** (1 / policy.half_life_days)
        for _, value in [p for p in pending if p[0] <= day]:
            confirmed += value
            balance += value
        pending = [p for p in pending if p[0] > day]
    waiting = sum(v for _, v in pending) if pending else np.zeros(n)
    honest = confirmed[:HONEST]
    ratio = (honest + waiting[:HONEST]) / useful[:HONEST]
    unearned = max(0.0, float(confirmed[suspect].sum() - useful[suspect].sum()))
    return {"unearned_share": unearned / SUSPECTS / float(np.median(honest)),
            "honest_unpaid_share": 1 - float((honest + waiting[:HONEST]).sum() / useful[:HONEST].sum()),
            "worst_honest_unpaid_share": 1 - float(ratio.min()),
            "newcomer_unpaid_share": None if attack != "none" else
            1 - float((confirmed + waiting)[suspect].sum() / useful[suspect].sum()),
            "honest_excluded": int(excluded[:HONEST].sum()), "audit_cost": float(audited / total),
            "detected_day": detected, "identities_used": identities,
            "idle_balance_kept": float(balance[:HONEST].sum() / honest.sum())}


def duplicate_claims(replicas, ops=1000):
    """Part payée quand ``replicas`` exécutants réclament la même opération : le premier seul compte."""
    paid = set()
    granted = 0
    for op in range(ops):
        for _ in range(replicas):
            granted += op not in paid
            paid.add(op)
    return granted / ops


def replication_cost(mirror_share, hedge_budget):
    """Calcul exécuté par unité W payée. Un miroir rejoue chaque token de son étage (§11.2)."""
    return round(1 + mirror_share + hedge_budget, 6)


def wfq(bonus_cap, seed, jobs=4000, users=8):
    """File équitable pondérée saturée. 0 : poids maximal. 1 : sans crédit, occasionnel. Autres : réguliers.

    Poids = 1 + bonus plafonné × crédit normalisé. Étiquettes de début et de fin virtuelles.
    """
    rng = np.random.default_rng(seed)
    weight = 1 + bonus_cap * np.concatenate([[1.0, 0.0], rng.random(users - 2)])
    size = rng.uniform(0.5, 2.0, (users, jobs))
    start, served, index = np.zeros(users), np.zeros(users), np.zeros(users, int)
    clock = now = 0.0
    arrived, waits = None, []
    regular = [0, *range(2, users)]
    for _ in range(jobs):
        if arrived is None and rng.random() < 0.05:
            arrived, start[1] = now, max(clock, start[1])
        ready = regular if arrived is None else range(users)
        u = min(ready, key=lambda k: start[k])
        clock = start[u]
        if u == 1:
            waits.append(now - arrived)
            arrived = None
        work = size[u, index[u]]
        now, served[u], index[u] = now + work, served[u] + work, index[u] + 1
        start[u] += work / weight[u]
    share = served[regular] / weight[regular]
    return {"jain_weighted": float(share.sum() ** 2 / (len(share) * (share**2).sum())),
            "top_user_share": float(served[0] / served[regular].sum()),
            "share_deviation_max": float(abs(share / share.mean() - 1).max()),
            "top_weight_share": float(weight.max() / weight[regular].sum()),
            "occasional_wait_max": float(max(waits)),
            # L'étiquette de l'arrivant devance l'horloge d'au plus une de ses tâches (2 / son poids).
            # Chaque autre avance d'autant, selon son poids, puis finit une tâche de taille 2 au plus.
            "wait_bound": float(2 * weight[regular].sum() / weight[1] + 2 * (users - 1))}


def flood(bonus_cap, seed, users=8, jobs=300):
    """Arrivées finies : les autres demandent 50 % de la capacité, 0 les imite ou dépose tout d'un coup.

    Mesure ce que l'inondation coûte aux autres, au même poids maximal pour 0 dans les deux cas.
    """
    rng = np.random.default_rng(seed)
    weight = 1 + bonus_cap * np.concatenate([[1.0], rng.random(users - 1)])
    size = rng.uniform(0.5, 2.0, (users, jobs))
    gap = 1.25 * (users - 1) / 0.5  # tâche moyenne 1,25 ; charge totale des autres : 0,5
    arrival = np.cumsum(rng.exponential(gap, (users, jobs)), axis=1)
    horizon = float(arrival[1:, -1].min())
    out = {}
    for name in ("calm", "flood"):
        come, work = arrival.copy(), size
        if name == "flood":
            extra = int(2 * horizon / 1.25)  # deux fois la capacité, présent dès le départ
            come = [np.zeros(extra), *arrival[1:]]
            work = [rng.uniform(0.5, 2.0, extra), *size[1:]]
        index, finish = [0] * users, np.zeros(users)
        tag, now, clock, waits, offered, done = {}, 0.0, 0.0, [], 0.0, 0.0
        while now < horizon:
            for u in range(users):  # étiquette de début fixée quand la tâche atteint la tête de sa file
                if u not in tag and index[u] < len(come[u]) and come[u][index[u]] <= now:
                    tag[u] = max(clock, finish[u])
            if not tag:
                now = min(come[u][index[u]] for u in range(users) if index[u] < len(come[u]))
                continue
            u = min(tag, key=tag.get)
            clock, i = tag.pop(u), index[u]
            if u:
                waits.append(now - come[u][i])
                done += work[u][i]
            finish[u] = clock + work[u][i] / weight[u]
            now, index[u] = now + work[u][i], i + 1
        offered = sum(float(work[u][come[u] < horizon].sum()) for u in range(1, users))
        out |= {f"{name}_others_served": done / offered, f"{name}_others_wait_p95": float(np.percentile(waits, 95))}
    return out


def summarize(runs):
    out = {}
    for key in runs[0]:
        values = [r[key] for r in runs if r[key] is not None]
        if values:
            out[key] = {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)),
                        "min": float(min(values)), "max": float(max(values))}
    return out


# Seuils proposés ici, à valider avant activation : le CDC ne les chiffre pas.
LIMITS = {"unearned_p95": 0.10, "honest_unpaid_p95": 0.05, "newcomer_unpaid_p95": 0.20, "audit_cost_p95": 0.20,
          "jain_min": 0.95, "zero_credit_wait_growth_max": 1.5,
          "flood_served_min": 0.95, "replication_max": 1.20}


def evaluate(policy, seeds):
    attacks = {a: summarize([simulate(policy, a, s) for s in seeds]) for a in ATTACKS}
    calm = attacks["none"]
    checks = {f"{a}_unprofitable": attacks[a]["unearned_share"]["p95"] <= LIMITS["unearned_p95"] for a in ATTACKS[1:]}
    checks.update(honest_paid=calm["honest_unpaid_share"]["p95"] <= LIMITS["honest_unpaid_p95"],
                  newcomer_paid=calm["newcomer_unpaid_share"]["p95"] <= LIMITS["newcomer_unpaid_p95"],
                  honest_never_excluded=all(a["honest_excluded"]["max"] == 0 for a in attacks.values()),
                  audit_affordable=calm["audit_cost"]["p95"] <= LIMITS["audit_cost_p95"])
    return {"policy": {k: None if v == math.inf else v for k, v in asdict(policy).items()},
            "attacks": attacks, "checks": checks, "passed": all(checks.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    seeds = range(args.seeds)
    policies = {"naive": evaluate(NAIVE, seeds), "candidate": evaluate(CANDIDATE, seeds)}
    grid = []
    for cap, floor, contest in itertools.product((6, 12, 24, math.inf), (0.01, 0.05, 0.10), (0, 3)):
        r = evaluate(replace(CANDIDATE, pair_cap=cap, audit_floor=floor, contest_days=contest), seeds[:10])
        grid.append({"pair_cap": None if cap == math.inf else cap, "audit_floor": floor, "contest_days": contest,
                     "passed": r["passed"], "failed_checks": [k for k, ok in r["checks"].items() if not ok],
                     "worst_unearned_p95": max(r["attacks"][a]["unearned_share"]["p95"] for a in ATTACKS[1:]),
                     "honest_unpaid_p95": r["attacks"]["none"]["honest_unpaid_share"]["p95"]})
    fairness = {str(b): summarize([{**wfq(b, s), **flood(b, s)} for s in seeds]) for b in (0.0, 0.5, 1.0, 4.0)}
    reference = fairness["0.0"]["occasional_wait_max"]["max"]
    for f in fairness.values():
        f["zero_credit_wait_growth"] = f["occasional_wait_max"]["max"] / reference
        f["passed"] = (f["jain_weighted"]["min"] >= LIMITS["jain_min"]
                       and f["flood_others_served"]["min"] >= LIMITS["flood_served_min"]
                       and f["zero_credit_wait_growth"] <= LIMITS["zero_credit_wait_growth_max"])
    # Audits contournés (auditeur complice ou prévisible, limite du §12.5) : seuls les plafonds restent.
    blind = []
    for cap in (6, 12, 24, math.inf):
        policy = replace(CANDIDATE, pair_cap=cap, audit_new=0.0, audit_floor=0.0)
        gain = summarize([simulate(policy, "ring", s) for s in seeds])["unearned_share"]["p95"]
        blind.append({"pair_cap": None if cap == math.inf else cap, "ring_unearned_p95": gain,
                      "passed": gain <= LIMITS["unearned_p95"]})
    replication = [{"mirror_share": m, "hedge_budget": h, "compute_per_paid_work": replication_cost(m, h),
                    "within_limit": replication_cost(m, h) <= LIMITS["replication_max"]}
                   for m, h in itertools.product(MIRROR_SHARES, HEDGE_BUDGETS)]
    report = {"task": "T-083", "cdc": "v9 §13, §12.5, §11.2", "scope": "simulation only, no real receipt or credit",
              "seeds": args.seeds, "population": {"honest": HONEST, "suspects": SUSPECTS, "days": DAYS,
                                                  "daily_work": DAILY_WORK, "audit_false_alarm": FALSE_ALARM},
              "limits_proposed": LIMITS, "policies": policies, "grid": grid, "audits_evaded": blind, "fairness": fairness,
              "replication": replication, "paid_share_for_duplicated_operation": duplicate_claims(2)}
    args.report.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, p in policies.items():
        print(name, "échecs :", [k for k, ok in p["checks"].items() if not ok])
        for a, r in p["attacks"].items():
            print("  ", a, {k: round(v["p95"], 3) for k, v in r.items()})
    for g in grid:
        print(g)
    print("audits contournés", blind)
    for b, f in fairness.items():
        print("bonus", b, f["passed"], {k: round(v["max"] if isinstance(v, dict) else v, 3) for k, v in f.items()})


if __name__ == "__main__":
    main()
