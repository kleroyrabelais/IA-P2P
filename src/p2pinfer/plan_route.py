"""Adaptateur de plans locaux vérifiés et baux confirmés vers le sélecteur interactif."""
from dataclasses import dataclass, replace
from math import ceil, isfinite

from .errors import AdmissionError, ErrorCode
from .launch_plan import PLAN_SCHEMA_VERSION
from .ready import ReadyEstimate
from .route_choice import ActiveRoute, MAX_US, RouteEstimate, choose_route


@dataclass(frozen=True)
class Allocation:
    host: str
    reserved_bytes: int
    ready: ReadyEstimate
    confirmed: bool


def check(ok, code=ErrorCode.E_MALFORMED):
    if not ok:
        raise AdmissionError(code, "plan de routage refusé")


def admitted_route(plan, allocations, estimate, *, fingerprint, layers, context, ready_limit_us):
    """Instantané de baux pour un plan issu de build_plan. Chargements parallèles."""
    check(type(plan) is dict and type(estimate) is RouteEstimate and estimate.ready_us == 0)
    check(type(ready_limit_us) is int and 0 <= ready_limit_us <= MAX_US)
    check(type(layers) is int and layers > 0 and type(context) is int and context > 0)
    check(type(plan.get("plan_schema_version")) is int and plan["plan_schema_version"] == PLAN_SCHEMA_VERSION,
          ErrorCode.E_VERSION)
    check(plan.get("feasible") is True and type(plan.get("context")) is int
          and plan["context"] >= context, ErrorCode.E_NO_CAPACITY)
    check(type(fingerprint) is str and len(fingerprint) == 64
          and plan.get("manifest_sha256") == fingerprint, ErrorCode.E_UNTRUSTED)
    parts = plan.get("slices")
    check(type(parts) is list and type(allocations) is dict and 0 < len(parts) == len(allocations) <= 256)
    seen = set()
    end = delay = 0
    for part in parts:
        check(type(part) is dict)
        host = part.get("host_id")
        check(type(host) is str and host and host not in seen)
        seen.add(host)
        lease = allocations.get(host)
        check(type(lease) is Allocation and lease.host == host and lease.confirmed is True,
              ErrorCode.E_NO_CAPACITY)
        span = part.get("layer_range")
        check(type(span) is list and len(span) == 2 and all(type(i) is int for i in span)
              and span[0] == end < span[1] <= layers)
        end = span[1]
        total, budget = part.get("total_bytes"), part.get("budget_bytes")
        check(all(type(i) is int and i > 0 for i in (total, budget, lease.reserved_bytes)))
        check(total <= lease.reserved_bytes <= budget, ErrorCode.E_NO_CAPACITY)
        ready = lease.ready
        check(type(ready) is ReadyEstimate)
        for seconds in (ready.download_s, ready.verify_s, ready.disk_to_device_s,
                        ready.init_s, ready.warmup_s):
            check(type(seconds) in (float, int) and 0 <= seconds <= MAX_US / 1e6 and isfinite(seconds))
        delay = max(delay, ceil(ready.total_s * 1e6))
    check(end == layers)
    check(delay <= ready_limit_us, ErrorCode.E_NO_CAPACITY)
    return replace(estimate, ready_us=delay)


class RouteCursor:
    """Décision sérialisée par session. Un pas commencé épingle sa route."""

    def __init__(self, routes, *, trust_scope, compatibility_id, expected_steps, reroutes=1):
        check(type(reroutes) is int and 0 <= reroutes < 2**31)
        self._scope = trust_scope
        self._compatibility = compatibility_id
        self.decision = choose_route(routes, trust_scope=trust_scope,
                                     compatibility_id=compatibility_id, expected_steps=expected_steps)
        self._remaining = reroutes
        self._pending = False

    def begin(self):
        check(not self._pending, ErrorCode.E_INVALID_STATE)
        self._pending = True
        return self.decision.chosen_id

    def confirmed(self):
        check(self._pending, ErrorCode.E_INVALID_STATE)
        self._pending = False

    def reconsider(self, routes, *, degraded, expected_steps):
        active = ActiveRoute(self.decision.chosen_id, degraded, not self._pending, self._remaining)
        self.decision = choose_route(routes, trust_scope=self._scope,
                                     compatibility_id=self._compatibility, expected_steps=expected_steps,
                                     active=active)
        self._remaining = self.decision.reroutes_left
        return self.decision
