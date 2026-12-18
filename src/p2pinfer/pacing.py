"""Ordonnanceur mono-émetteur. Le producteur conserve les données jusqu'au crédit."""
from enum import IntEnum
from math import isfinite

from .errors import ErrorCode, P2PError


class Priority(IntEnum):
    URGENT = 0
    DECODE = 1
    PREFILL = 2
    STORAGE = 3


def _positive(value):
    return type(value) in (float, int) and 0 < value <= 1e15 and isfinite(value)


class FairPacer:
    """Un crédit en attente par session. Horloge monotone en secondes."""

    def __init__(self, uplink_mbps, *, fraction=0.8, burst_bytes=32768,
                 max_flows=64, manual=False):
        if not (_positive(uplink_mbps) and 0.001 <= uplink_mbps <= 1e6
                and _positive(fraction) and 0.70 <= fraction <= 0.85
                and type(burst_bytes) is int and 1 <= burst_bytes <= 2**20
                and type(max_flows) is int and 1 <= max_flows <= 1024):
            raise ValueError("budget invalide")
        self.rate = uplink_mbps * 125000 * fraction
        self.burst = burst_bytes
        self.limit = max_flows
        self.manual = manual
        self._credit = burst_bytes
        self._last = None
        self._pending = {}
        self._served = {}
        self._level = self._good = 0

    def request(self, flow, size, priority=Priority.PREFILL):
        if (type(flow) is not int or not 0 <= flow < 2**64
                or type(size) is not int or not 1 <= size <= self.burst
                or not isinstance(priority, Priority)):
            raise ValueError("demande invalide")
        if flow in self._pending or len(self._pending) >= self.limit:
            raise P2PError(ErrorCode.E_BACKPRESSURE)
        self._pending[flow] = priority, size

    def cancel(self, flow):
        self._pending.pop(flow, None)
        self._served.pop(flow, None)

    def observe(self, baseline_ms, loaded_ms):
        """Deux fenêtres basses consécutives pour restaurer un palier."""
        if not (_positive(baseline_ms) and _positive(loaded_ms)):
            raise ValueError("RTT manquant ou invalide")
        if self.manual:
            return
        delta = loaded_ms - baseline_ms
        if delta > min(25, baseline_ms * 0.5):
            self._level = min(2, self._level + 1)
            self._good = 0
        elif delta <= min(12.5, baseline_ms * 0.25):
            self._good += 1
            if self._good == 2:
                self._level = max(0, self._level - 1)
                self._good = 0
        else:
            self._good = 0

    def poll(self, now):
        """Renvoie (session, 0), (None, attente_s) ou (None, None).

        Renouveler la demande avant le prochain poll si le flux reste actif.
        Urgent et Decode passent immédiatement et consomment le crédit disponible.
        """
        if (type(now) not in (int, float) or not 0 <= now <= 1e15
                or (self._last is not None and now < self._last)):
            raise ValueError("horloge invalide")
        rate = self.rate * (0.75 if self._level == 2 else 1)
        if self._last is not None:
            self._credit = min(self.burst, self._credit + (now - self._last) * rate)
        self._last = now
        # Un flux inactif ne conserve ni dette ni avance sur les autres.
        active = {}
        for flow, (priority, _) in self._pending.items():
            previous = self._served.get(flow)
            if previous and previous[0] == priority:
                active[flow] = previous
        floors = {}
        for priority, count in active.values():
            floors[priority] = min(count, floors.get(priority, count))
        self._served = {
            flow: (p, active.get(flow, (p, floors.get(p, 0)))[1] - floors.get(p, 0))
            for flow, (p, _) in self._pending.items()
        }
        if not self._pending:
            return None, None
        flow = min(self._pending, key=self._served.get)
        priority, size = self._pending[flow]
        if self._level and priority == Priority.STORAGE:
            return None, None
        if priority >= Priority.PREFILL and size > self._credit:
            return None, (size - self._credit) / rate
        self._credit = max(0, self._credit - size)
        self._served[flow] = priority, self._served[flow][1] + size
        del self._pending[flow]
        return flow, 0.0
