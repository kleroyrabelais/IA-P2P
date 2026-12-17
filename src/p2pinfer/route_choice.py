"""Choix interactif parmi des routes déjà admises (CDC v8 §8.2–8.6)."""

from dataclasses import dataclass
import re

from p2pinfer.errors import AdmissionError, ErrorCode

MAX_ROUTES = 4096
MAX_STEPS = 2**31 - 1
MAX_US = 30 * 24 * 3600 * 1_000_000
_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")


@dataclass(frozen=True)
class RouteEstimate:
    route_id: str
    trust_scope: str
    compatibility_id: str
    itl_p95_us: int  # chemin, transferts inclus, hors tête
    head_us: int
    queue_us: int
    ready_us: int
    migration_us: int


@dataclass(frozen=True)
class ActiveRoute:
    route_id: str
    degraded: bool
    at_sync_point: bool
    reroutes_left: int


@dataclass(frozen=True)
class RouteScore:
    route: RouteEstimate
    step_us: int
    fixed_us: int
    total_us: int
    blockers: tuple[str, ...]


@dataclass(frozen=True)
class RouteDecision:
    chosen_id: str
    reason: str
    expected_steps: int
    active: ActiveRoute | None
    reroutes_left: int | None
    scores: tuple[RouteScore, ...]
    version: str = "interactive-v1"
    # Poids dans l'ordre des composantes temporelles de RouteEstimate.
    weights: tuple[int, ...] = (1, 1, 1, 1, 1)


def _identifier(value: str) -> None:
    if type(value) is not str or not _ID.fullmatch(value):
        raise AdmissionError(ErrorCode.E_MALFORMED, "identifiant de routage invalide")


def _integer(value: int, low: int, high: int) -> None:
    if type(value) is not int:
        raise AdmissionError(ErrorCode.E_MALFORMED, "entier de routage attendu")
    if not low <= value <= high:
        raise AdmissionError(ErrorCode.E_LIMIT, "paramètre de routage hors limites")


def choose_route(
    routes: list[RouteEstimate] | tuple[RouteEstimate, ...],
    *,
    trust_scope: str,
    compatibility_id: str,
    expected_steps: int,
    active: ActiveRoute | None = None,
) -> RouteDecision:
    """Compare un instantané complet, route active comprise. N'effectue aucune migration."""
    _identifier(trust_scope)
    _identifier(compatibility_id)
    _integer(expected_steps, 1, MAX_STEPS)
    if type(routes) not in (list, tuple):
        raise AdmissionError(ErrorCode.E_MALFORMED, "liste ou tuple de routes attendu")
    if not routes:
        raise AdmissionError(ErrorCode.E_NO_CAPACITY, "aucune route admise")
    _integer(len(routes), 1, MAX_ROUTES)
    if active is not None:
        if (type(active) is not ActiveRoute or type(active.degraded) is not bool
                or type(active.at_sync_point) is not bool):
            raise AdmissionError(ErrorCode.E_MALFORMED, "état de routage invalide")
        _identifier(active.route_id)
        _integer(active.reroutes_left, 0, MAX_STEPS)

    estimates = {}
    for route in tuple(routes):
        if type(route) is not RouteEstimate:
            raise AdmissionError(ErrorCode.E_MALFORMED, "estimation de route attendue")
        for key in (route.route_id, route.trust_scope, route.compatibility_id):
            _identifier(key)
        if route.trust_scope != trust_scope:
            raise AdmissionError(ErrorCode.E_UNTRUSTED, "périmètre de confiance différent")
        if route.compatibility_id != compatibility_id:
            raise AdmissionError(ErrorCode.E_INVALID_STATE, "route incompatible")
        if route.route_id in estimates:
            raise AdmissionError(ErrorCode.E_MALFORMED, "route en double")
        _integer(route.itl_p95_us, 1, MAX_US)
        for value in (route.head_us, route.queue_us, route.ready_us, route.migration_us):
            _integer(value, 0, MAX_US)
        if route.migration_us and (active is None or route.route_id == active.route_id):
            raise AdmissionError(ErrorCode.E_INVALID_STATE, "migration sans changement")
        estimates[route.route_id] = route

    current = None
    if active is not None:
        current = estimates.get(active.route_id)
        if current is None or current.ready_us:
            raise AdmissionError(ErrorCode.E_INVALID_STATE, "route active absente ou froide")

    scores = []
    for key in sorted(estimates):
        route = estimates[key]
        step = route.itl_p95_us + route.head_us
        fixed = route.queue_us + route.ready_us + route.migration_us
        total = expected_steps * step + fixed
        blockers = []
        if active is not None and current is not None and route != current:
            baseline = current.itl_p95_us + current.head_us
            if not active.degraded:
                blockers.append("stable")
            if not active.at_sync_point:
                blockers.append("outside_sync")
            if not active.reroutes_left:
                blockers.append("budget_exhausted")
            if 100 * step >= 85 * baseline:
                blockers.append("gain_le_15pct")
            if total >= expected_steps * baseline + current.queue_us:
                blockers.append("not_amortized")
        scores.append(RouteScore(route, step, fixed, total, tuple(blockers)))

    best = min((s for s in scores if not s.blockers), key=lambda s: s.total_us)
    chosen = best.route.route_id
    if active is None:
        return RouteDecision(chosen, "initial", expected_steps, None, None, tuple(scores))
    changed = chosen != active.route_id
    return RouteDecision(chosen, "reroute" if changed else "keep", expected_steps,
                         active, active.reroutes_left - int(changed), tuple(scores))
