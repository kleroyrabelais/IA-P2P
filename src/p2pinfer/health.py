"""Local, single-owner health observations for one peer session (CDC §11.1)."""

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from statistics import fmean, pstdev
from typing import Literal


def _number(value: float, low: float, high: float) -> float:
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError("invalid health parameter or clock reading")
    return float(value)


@dataclass(frozen=True)
class Health:
    link: Literal["unknown", "active", "expired"]
    agent: Literal["unknown", "ready", "busy", "late", "suspect"]
    phi: float | None
    samples: int
    ready: bool

    @property
    def available(self) -> bool:
        return self.link == "active" and self.ready and self.agent in ("ready", "late")


@dataclass(frozen=True)
class TaskTiming:
    started: float
    budget: float
    elapsed: float

    @property
    def overdue(self) -> bool:
        return self.elapsed >= self.budget


class HealthDetector:
    """All times in seconds. Use a fresh instance when sequence numbers reset."""

    def __init__(
        self, *, clock: Callable[[], float] = time.monotonic,
        period: float = 2, threshold: float = 8, window: int = 128,
        keepalive: float = 15, idle_timeout: float = 45,
        cold_budget: float = 10,
    ):
        if type(window) is not int or not 5 <= window <= 1024:
            raise ValueError("invalid history size")
        self.period = _number(period, 1, 3)
        self.threshold = _number(threshold, 1, 100)
        self.idle_timeout = _number(idle_timeout, 0.001, 86400)
        self.keepalive = _number(keepalive, 0.001, 86400)
        if self.keepalive >= self.idle_timeout:
            raise ValueError("keepalive must precede idle timeout")
        self._cold = _number(cold_budget, 0.001, 86400)
        self._clock = clock
        self._last_read = 0.0
        self._rx: float | None = None
        self._beat: float | None = None
        self._seq = -1
        self._ready = False
        self._gaps: deque[float] = deque(maxlen=window)
        self._mean = self.period
        self._sigma = self.period / 4
        self._durations: dict[tuple[str, str], deque[float]] = {}
        self._active: dict[str, tuple[tuple[str, str], float, float]] = {}

    def _now(self) -> float:
        self._last_read = _number(self._clock(), self._last_read, 1e12)
        return self._last_read

    def received(self) -> None:
        """Inbound authenticated transport activity, including keep-alive replies."""
        self._rx = self._now()

    def _phi(self, age: float) -> float:
        tail = 0.5 * math.erfc((age - self._mean) / (math.sqrt(2) * self._sigma))
        return -math.log10(max(tail, 1e-300))

    def _suspect(self, age: float, phi: float) -> bool:
        return age > 2.25 * max(self.period, self._mean) and phi >= self.threshold

    def heartbeat(self, sequence: int, *, ready: bool = True) -> bool:
        """Reject stale or duplicate observations without refreshing either timer."""
        if type(sequence) is not int or not 0 <= sequence < 2**64 or type(ready) is not bool:
            raise ValueError("invalid heartbeat")
        if sequence <= self._seq:
            return False
        now = self._now()
        if self._beat is not None:
            gap = now - self._beat
            if (sequence == self._seq + 1 and 0 < gap <= 3 * self.period
                    and not self._suspect(gap, self._phi(gap))):
                self._gaps.append(gap)
                self._mean = fmean(self._gaps)
                self._sigma = max(self.period / 4, pstdev(self._gaps))
        self._seq, self._ready = sequence, ready
        self._beat = self._rx = now
        return True

    def snapshot(self) -> Health:
        now = self._now()
        link = "unknown"
        if self._rx is not None:
            link = "expired" if now - self._rx >= self.idle_timeout else "active"
        if self._beat is None:
            return Health(link, "unknown", None, 0, False)
        age = now - self._beat
        phi = self._phi(age)
        agent = "ready" if self._ready else "busy"
        if self._suspect(age, phi):
            agent = "suspect"
        elif age > 1.5 * max(self.period, self._mean):
            agent = "late"
        return Health(link, agent, phi, len(self._gaps), self._ready)

    @staticmethod
    def _label(value: str) -> str:
        if type(value) is not str or not 1 <= len(value) <= 128 or not value.isprintable():
            raise ValueError("invalid health identifier")
        return value

    def start(self, task: str, stage: str, phase: str) -> TaskTiming:
        """Freeze the budget at dispatch. Identifiers must be unique per operation."""
        task = self._label(task)
        key = self._label(stage), self._label(phase)
        if task in self._active or len(self._active) >= 1024:
            raise ValueError("duplicate task or active task limit")
        if key not in self._durations and len(self._durations) >= 256:
            raise ValueError("stage/phase limit")
        now = self._now()
        history = self._durations.setdefault(key, deque(maxlen=self._gaps.maxlen))
        budget = self._cold
        if len(history) >= 5:
            p95 = sorted(history)[math.ceil(0.95 * len(history)) - 1]
            budget = min(86400, max(0.001, p95 * 1.5))
        self._active[task] = key, now, budget
        return TaskTiming(now, budget, 0)

    def timing(self, task: str) -> TaskTiming:
        _, started, budget = self._active[self._label(task)]
        return TaskTiming(started, budget, self._now() - started)

    def finish(self, task: str, *, success: bool) -> TaskTiming:
        if type(success) is not bool:
            raise ValueError("invalid outcome")
        timing = self.timing(task)
        key, _, _ = self._active.pop(task)
        if success and 0 < timing.elapsed <= 86400:
            self._durations[key].append(timing.elapsed)
        return timing
