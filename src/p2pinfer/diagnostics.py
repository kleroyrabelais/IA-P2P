"""Indicateurs locaux, alertes et export de diagnostic sans contenu (T-086, CDC §15).

Seuls des nombres portant un nom connu d'avance entrent ici : il n'existe aucun champ de texte
libre, donc aucun prompt, token, clé, adresse ou identifiant de session ne peut être enregistré.
L'export est contrôlé une seconde fois par ``check_export`` avant de sortir.
"""
from __future__ import annotations

import math
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass

from .errors import ErrorCode

SCHEMA = 3  # T-070 : motifs et phases du relais
OUTCOMES = frozenset({"ok", "client_gone", "unauthorized", *(c.value for c in ErrorCode)})
SERIES = ("ttft_ms", "itl_ms", "prompt_tokens", "completion_tokens")
GAUGES = ("kv_reserved_bytes", "kv_sessions", "stages_reachable", "stages_expected", "start_ms")
PATHS = ("direct", "relay")
REASONS = ("tcp_timeout", "tcp_refused", "tcp_unreachable")
FALLBACK = "not_attempted"
CONNECTIONS = ("ok", "local_refused", "unsupported", "tcp_timeout", "tcp_refused", "tcp_unreachable",
               "handshake_timeout", "handshake_closed", "identity_refused", "other")
PHASES = ("tcp_ms", "handshake_ms")
ALERTS = ("node_unavailable", "capacity_refused", "peer_refused", "repeated_errors", "itl_over_budget",
          "ttft_over_budget", "itl_degraded", "kv_not_released")
# Alertes du §15.5 sans source locale : l'export le dit au lieu de laisser croire que tout va bien.
NOT_MEASURED = ("temperature", "suspect_node", "known_answer_test", "t_ready_deviation", "network_path")
# Demandes refusées avant la chaîne : comptées, mais hors de la fenêtre d'alerte, sinon un client
# sans clé pourrait en chasser une erreur de pair.
REFUSED_EARLY = {"unauthorized", "E_MALFORMED", "E_LIMIT", "E_UNSUPPORTED"}


@dataclass(frozen=True)
class Thresholds:
    """Seuils locaux. Les valeurs par défaut sont des points de départ, pas des SLO publiés."""

    recent_requests: int = 20
    repeated_errors: int = 5
    itl_p95_ms: float = 250.0     # 4 tokens/s, seuil de décision du §17.3
    ttft_p95_ms: float = 8000.0   # cible régionale du §4.2
    itl_degraded_ratio: float = 1.5
    min_samples: int = 40


def percentile(values, q):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def summary(values):
    return {"count": len(values), "p50": percentile(values, 0.5), "p95": percentile(values, 0.95), "max": max(values)}


def measure(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


class Metrics:
    def __init__(self, thresholds=Thresholds(), window=2048, clock=time.monotonic):
        self.thresholds, self._clock, self._start = thresholds, clock, clock()
        self._lock = threading.Lock()
        self._outcomes = Counter()
        self._recent = deque(maxlen=thresholds.recent_requests)
        self._series = {name: deque(maxlen=window) for name in SERIES}
        # Latences des dernières requêtes seulement : une panne ne se dilue pas, une guérison se voit.
        self._recent_ttft = deque(maxlen=thresholds.recent_requests)
        self._recent_itl = deque(maxlen=thresholds.recent_requests)
        self._window = window
        self._attempts = {path: Counter() for path in PATHS}
        # Durées rangées par issue : un TCP réussi avant un échec Noise ne dilue pas un délai TCP expiré.
        self._fallback = Counter()
        self._phases = {path: {label: {name: deque(maxlen=window) for name in PHASES}
                               for label in CONNECTIONS} for path in PATHS}

    def outcome(self, label):
        if label not in OUTCOMES:
            raise ValueError("issue de requête inconnue")
        with self._lock:
            self._outcomes[label] += 1
            if label not in REFUSED_EARLY:
                self._recent.append(label)

    def observe(self, name, value):
        if name not in SERIES or not measure(value):
            raise ValueError("mesure refusée")
        with self._lock:
            self._series[name].append(float(value))
            if name == "ttft_ms":
                self._recent_ttft.append(float(value))
            if name == "ttft_ms" or not self._recent_itl:
                self._recent_itl.append(deque(maxlen=self._window))
            if name == "itl_ms":
                self._recent_itl[-1].append(float(value))

    def connection(self, path, outcome, tcp_ms=None, handshake_ms=None, reason=None):
        """Une tentative vers un pair. ``None`` : phase non atteinte."""
        durations = (tcp_ms, handshake_ms)
        if (path not in PATHS or outcome not in CONNECTIONS
                or (reason not in REASONS if path == "relay" else reason is not None)
                or any(v is not None and not measure(v) for v in durations)
                or (outcome == "ok" and None in durations)):
            raise ValueError("connexion refusée")
        with self._lock:
            self._attempts[path][outcome] += 1
            if reason is not None:
                self._fallback[reason] += 1
            for name, value in zip(PHASES, durations):
                if value is not None:
                    self._phases[path][outcome][name].append(float(value))

    def timed(self, tokens):
        """Relève TTFT et ITL d'un flux de tokens, sans regarder leur valeur."""
        previous, name = time.perf_counter(), "ttft_ms"
        for token in tokens:
            self.observe(name, 1000 * (time.perf_counter() - previous))
            name = "itl_ms"
            yield token
            previous = time.perf_counter()  # le temps passé chez le lecteur ne compte pas

    def _alerts(self, gauges):
        t, recent = self.thresholds, list(self._recent)
        itl, ttft = [v for request in self._recent_itl for v in request], list(self._recent_ttft)
        found = {
            "node_unavailable": "E_PEER_LOST" in recent
            or gauges.get("stages_reachable", 0) < gauges.get("stages_expected", 0),
            "capacity_refused": "E_NO_CAPACITY" in recent,
            "peer_refused": "E_UNTRUSTED" in recent,
            "repeated_errors": sum(x not in ("ok", "client_gone") for x in recent) >= t.repeated_errors,
            "kv_not_released": gauges.get("kv_sessions", 0) > 0,
            "ttft_over_budget": bool(ttft) and percentile(ttft, 0.95) > t.ttft_p95_ms,
        }
        if len(itl) >= t.min_samples:
            half = len(itl) // 2
            found["itl_over_budget"] = percentile(itl, 0.95) > t.itl_p95_ms
            found["itl_degraded"] = percentile(itl[half:], 0.5) > t.itl_degraded_ratio * percentile(itl[:half], 0.5)
        return [name for name in ALERTS if found.get(name)]

    def export(self, gauges=None):
        """``gauges`` : état relevé au repos, hors génération."""
        gauges = dict(gauges or {})
        with self._lock:
            series = {name: summary(v) for name, v in self._series.items() if v}
            def timings(path):
                phases = {label: {name: summary(v) for name, v in kept.items() if v}
                          for label, kept in self._phases[path].items()}
                return {"ok": phases.pop("ok"), "failed": {label: v for label, v in phases.items() if v}}

            connections = {"attempts": {path: dict(c) for path, c in self._attempts.items() if c},
                           **timings("direct"), "fallback": dict(self._fallback) or FALLBACK}
            if self._fallback:
                connections["relay"] = timings("relay")
            out = {"schema": SCHEMA, "uptime_s": self._clock() - self._start, "outcomes": dict(self._outcomes),
                   "series": series, "connections": connections, "gauges": gauges, "alerts": self._alerts(gauges),
                   "thresholds": asdict(self.thresholds), "not_measured": list(NOT_MEASURED)}
        return check_export(out)


def check_export(value):
    """Refuse toute clé, tout texte ou tout type hors du schéma fermé."""
    def table(x, names):
        return isinstance(x, dict) and set(x) <= set(names) and all(measure(v) for v in x.values())

    def summaries(x, names):
        return (isinstance(x, dict) and set(x) <= set(names)
                and all(table(v, ("count", "p50", "p95", "max")) for v in x.values()))

    def timings(x):
        return (summaries(x["ok"], PHASES) and isinstance(x["failed"], dict)
                and set(x["failed"]) <= set(CONNECTIONS) - {"ok"}
                and all(summaries(v, PHASES) for v in x["failed"].values()))

    def links(x):
        if not isinstance(x, dict) or not isinstance(x.get("attempts"), dict):
            return False
        attempts = x["attempts"]
        keys = {"attempts", "ok", "failed", "fallback"}
        if "relay" in attempts:
            keys.add("relay")
        if (set(x) != keys or not set(attempts) <= set(PATHS) or not timings(x)
                or not all(table(v, CONNECTIONS) for v in attempts.values())):
            return False
        if "relay" not in attempts:
            return x["fallback"] == FALLBACK
        return (isinstance(x["relay"], dict) and set(x["relay"]) == {"ok", "failed"}
                and timings(x["relay"]) and table(x["fallback"], REASONS)
                and sum(x["fallback"].values()) == sum(attempts["relay"].values()) > 0)

    ok = (isinstance(value, dict)
          and set(value) == {"schema", "uptime_s", "outcomes", "series", "connections", "gauges", "alerts",
                             "thresholds", "not_measured"}
          and value["schema"] == SCHEMA and measure(value["uptime_s"])
          and table(value["outcomes"], OUTCOMES) and table(value["gauges"], GAUGES)
          and table(value["thresholds"], Thresholds.__dataclass_fields__)
          and summaries(value["series"], SERIES) and links(value["connections"])
          and isinstance(value["alerts"], list) and set(value["alerts"]) <= set(ALERTS)
          and value["not_measured"] == list(NOT_MEASURED))
    if not ok:
        raise ValueError("export de diagnostic hors schéma")
    return value
