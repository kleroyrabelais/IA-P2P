"""Run from the checkout with py bench/t080_health.py."""

import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))

from p2pinfer.health import HealthDetector


def simulate(seed=80):
    rng = random.Random(seed)
    now = 0.0
    detector = HealthDetector(clock=lambda: now)
    events = []

    def record(event):
        state = detector.snapshot()
        events.append(dict(event=event, seconds=round(now, 3), **asdict(state),
                           available=state.available, overdue=detector.timing("work").overdue))
        events[-1]["phi"] = round(state.phi, 6)

    for i in range(32):
        detector.start("sample", "0", "decode")
        now += rng.randint(80, 120) / 1000
        detector.finish("sample", success=True)
        now += rng.randint(1700, 2100) / 1000
        detector.heartbeat(i)
    budget = detector.start("work", "0", "decode").budget
    record("baseline")
    now += 0.25
    record("blocked_task")
    now += 3.75
    record("one_loss")
    detector.heartbeat(33)
    record("resumed")
    last = now
    for tick in range(1, 101):
        now = last + tick / 10
        detector.received()
        if detector.snapshot().agent == "suspect":
            record("silent_agent")
            break
    else:
        raise AssertionError("silence undetected")
    now += 46
    record("link_timeout")
    detector.heartbeat(65, ready=False)
    record("busy")
    now += 2
    detector.heartbeat(66)
    detector.finish("work", success=False)
    return dict(seed=seed, task_budget_s=round(budget, 6), detection_s=tick / 10,
                events=events, recovered=detector.snapshot().available)


if __name__ == "__main__":
    path = ROOT / "bench/results/t080_health.json"
    path.write_text(json.dumps(simulate(), indent=2) + "\n", encoding="utf-8", newline="\n")
