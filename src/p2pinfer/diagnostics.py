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

SCHEMA = 1
OUTCOMES = frozenset({"ok", "client_gone", "unauthorized", *(c.value for c in ErrorCode)})
SERIES = ("ttft_ms", "itl_ms", "prompt_tokens", "completion_tokens")
GAUGES = ("kv_reserved_bytes", "kv_sessions", "stages_reachable", "stages_expected", "start_ms")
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

    def outcome(self, label):
        if label not in OUTCOMES:
            raise ValueError("issue de requête inconnue")
        with self._lock:
            self._outcomes[label] += 1
            if label not in REFUSED_EARLY:
                self._recent.append(label)

    def observe(self, name, value):
        if name not in SERIES or type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("mesure refusée")
        with self._lock:
            self._series[name].append(float(value))
            if name == "ttft_ms":
                self._recent_ttft.append(float(value))
            if name == "ttft_ms" or not self._recent_itl:
                self._recent_itl.append(deque(maxlen=self._window))
            if name == "itl_ms":
                self._recent_itl[-1].append(float(value))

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
            series = {name: {"count": len(v), "p50": percentile(v, 0.5), "p95": percentile(v, 0.95), "max": max(v)}
                      for name, v in self._series.items() if v}
            out = {"schema": SCHEMA, "uptime_s": self._clock() - self._start, "outcomes": dict(self._outcomes),
                   "series": series, "gauges": gauges, "alerts": self._alerts(gauges),
                   "thresholds": asdict(self.thresholds), "not_measured": list(NOT_MEASURED)}
        return check_export(out)


def check_export(value):
    """Refuse toute clé, tout texte ou tout type hors du schéma fermé."""
    def number(x):
        return type(x) in (int, float) and math.isfinite(x) and x >= 0

    def table(x, names):
        return isinstance(x, dict) and set(x) <= set(names) and all(number(v) for v in x.values())

    ok = (isinstance(value, dict)
          and set(value) == {"schema", "uptime_s", "outcomes", "series", "gauges", "alerts", "thresholds",
                             "not_measured"}
          and value["schema"] == SCHEMA and number(value["uptime_s"])
          and table(value["outcomes"], OUTCOMES) and table(value["gauges"], GAUGES)
          and table(value["thresholds"], Thresholds.__dataclass_fields__)
          and isinstance(value["series"], dict) and set(value["series"]) <= set(SERIES)
          and all(table(v, ("count", "p50", "p95", "max")) for v in value["series"].values())
          and isinstance(value["alerts"], list) and set(value["alerts"]) <= set(ALERTS)
          and value["not_measured"] == list(NOT_MEASURED))
    if not ok:
        raise ValueError("export de diagnostic hors schéma")
    return value
