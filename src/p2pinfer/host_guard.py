"""T-065. Gouverneur applicatif partagé entre les sessions d'un hôte."""
from collections import deque
from math import isfinite
from threading import Lock
from time import monotonic

from .errors import AdmissionError, ErrorCode


def _check(ok, code=ErrorCode.E_MALFORMED):
    if not ok:
        raise AdmissionError(code, "garde de contribution")


def _number(value, low, high):
    return type(value) in (float, int) and low <= value <= high and isfinite(value)


class HostGuard:
    """Budget montant en bits/s, fenêtre glissante de 1 s avant chiffrement.

    L'agent appelle sample une fois par seconde et admet chaque nouvelle
    session via admit. Les transferts ordinaires passent tous par send.
    Les messages locaux de sécurité et d'arrêt ont leur propre canal.
    """

    def __init__(self, uplink_bps, target_c, *, clock=monotonic):
        _check(type(uplink_bps) is int and 8 <= uplink_bps <= 10**12)
        _check(_number(target_c, 5, 120))
        self._limit = uplink_bps // 8
        self._target = target_c
        self._clock = clock
        self._lock = Lock()
        self._last = self._sampled = None
        self._window = deque()
        self._bytes = self._charged = 0
        self._hot = self._cool = 0
        self._state = "missing"

    def _now(self):
        now = self._clock()
        _check(_number(now, 0, 1e15) and (self._last is None or now >= self._last),
               ErrorCode.E_INVALID_STATE)
        self._last = now
        if self._sampled is not None and now - self._sampled > 2:
            self._state = "missing"
            self._hot = self._cool = 0
        return now

    def sample(self, probe):
        """Une erreur de lecture invalide aussi la dernière mesure valide."""
        try:
            temp = probe()
        except (OSError, ValueError, TimeoutError):
            temp = None
        with self._lock:
            now = self._now()
            if not _number(temp, -40, 150):
                self._state = "missing"
                self._hot = self._cool = 0
                self._sampled = now
                raise AdmissionError(ErrorCode.E_UNSUPPORTED, "sonde thermique indisponible")
            if temp >= self._target:
                self._cool = 0
                self._hot += 1
                if (self._state == "suspended" or self._hot >= 3
                        or (self._state == "missing" and self._sampled is not None)):
                    self._state = "suspended"
                else:
                    self._state = "limited"
            elif self._state == "normal" or self._sampled is None:
                self._state = "normal"
            else:
                self._hot = 0
                if temp > self._target - 3:
                    self._cool = 0
                elif self._sampled is not None and now - self._sampled >= 0.9:
                    self._cool += 1
                if self._cool >= 2:
                    self._state = "normal"
                    self._cool = 0
            self._sampled = now
            return self._state

    def admit(self):
        with self._lock:
            self._now()
            _check(self._state != "missing", ErrorCode.E_UNSUPPORTED)
            _check(self._state == "normal", ErrorCode.E_NO_CAPACITY)

    @property
    def charged_bytes(self):
        with self._lock:
            return self._charged

    def send(self, channel, data):
        """Débiter avant l'envoi. Une erreur peut suivre un envoi partiel."""
        _check(type(data) is bytes and 0 < len(data) <= self._limit, ErrorCode.E_LIMIT)
        with self._lock:
            now = self._now()
            _check(self._state != "missing", ErrorCode.E_UNSUPPORTED)
            _check(self._state != "suspended", ErrorCode.E_NO_CAPACITY)
            while self._window and now - self._window[0][0] >= 1:
                self._bytes -= self._window.popleft()[1]
            _check(len(self._window) < 65536 and self._bytes + len(data) <= self._limit,
                   ErrorCode.E_BACKPRESSURE)
            self._bytes += len(data)
            self._charged += len(data)
            self._window.append((now, len(data)))
        channel.sendall(data)
