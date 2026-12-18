import json
import math
import runpy
from pathlib import Path

import pytest

from p2pinfer.health import HealthDetector


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def test_loss_silence_replay_and_recovery():
    clock = Clock()
    d = HealthDetector(clock=clock, threshold=1)
    assert d.snapshot().link == "unknown"
    d.received()
    assert d.snapshot().agent == "unknown"
    assert not d.snapshot().available
    d.heartbeat(0)
    clock.now = 4.1
    assert d.snapshot().agent == "late"
    assert d.snapshot().available
    d.heartbeat(2)
    assert d.snapshot().samples == 0
    clock.now = 10
    d.received()
    assert d.snapshot().agent == "suspect"
    assert d.snapshot().link == "active"
    assert not d.snapshot().available
    clock.now = 55
    assert not d.heartbeat(1)
    assert not d.heartbeat(2)
    assert d.snapshot().link == "expired"
    assert d.snapshot().phi == 300
    d.heartbeat(3, ready=False)
    assert d.snapshot().samples == 0
    assert d.snapshot().agent == "busy"
    clock.now += 4
    assert not d.snapshot().available
    d.heartbeat(5)
    assert d.snapshot().available


def test_phi_tracks_recent_jitter_and_mean():
    clock = Clock()
    regular = HealthDetector(clock=clock, window=6)
    jitter = HealthDetector(clock=clock, window=6)
    for i in range(9):
        clock.now = i * 2
        regular.heartbeat(i)
        clock.now += i % 2
        jitter.heartbeat(i)
    clock.now += 2
    assert regular.snapshot().phi == pytest.approx(math.log10(2))
    clock.now += 3
    assert regular.snapshot().samples == 6
    assert regular.snapshot().agent == "suspect"
    assert jitter.snapshot().phi < regular.snapshot().phi
    assert jitter.snapshot().agent == "late"


def test_deadlines_are_local_frozen_and_bounded():
    clock = Clock()
    d = HealthDetector(clock=clock, window=5)
    d.start("old", "a", "decode")
    for i in range(6):
        d.start(str(i), "a", "decode")
        clock.now += 20 if i == 0 else 1
        d.finish(str(i), success=True)
    assert d.timing("old").budget == 10
    assert d.finish("old", success=False).overdue
    assert d.start("x", "a", "decode").budget == 1.5
    assert d.start("y", "b", "decode").budget == 10
    assert d.start("z", "a", "prefill").budget == 10
    d.heartbeat(1)
    clock.now += 1.5
    assert d.timing("x").overdue and not d.timing("y").overdue
    assert d.snapshot().available
    d.finish("x", success=True)
    with pytest.raises(KeyError):
        d.timing("x")


@pytest.mark.parametrize("kwargs", [
    {"period": False}, {"period": 0}, {"threshold": math.nan}, {"window": 1025},
    {"idle_timeout": 15}, {"cold_budget": math.inf}, {"window": 4},
])
def test_config(kwargs):
    with pytest.raises(ValueError):
        HealthDetector(**kwargs)


def test_invalid_input_and_clock():
    clock = Clock()
    d = HealthDetector(clock=clock)
    for seq in [-1, True, 2**64, 1.5]:
        with pytest.raises(ValueError):
            d.heartbeat(seq)
    with pytest.raises(ValueError):
        d.heartbeat(0, ready=1)
    assert d.snapshot().phi is None
    clock.now = 5
    d.heartbeat(0)
    for clock.now in [4, math.nan, math.inf]:
        with pytest.raises(ValueError):
            d.snapshot()


def test_resource_limits():
    d = HealthDetector(clock=Clock())
    with pytest.raises(ValueError):
        d.start("x" * 129, "a", "decode")
    for i in range(256):
        d.start(str(i), str(i), "decode")
    with pytest.raises(ValueError):
        d.start("new", "new", "decode")
    with pytest.raises(ValueError):
        d.start("0", "0", "decode")
    for i in range(256, 1024):
        d.start(str(i), "0", "decode")
    with pytest.raises(ValueError):
        d.start("extra", "0", "decode")


def test_reproducible_simulation():
    bench = Path(__file__).resolve().parents[1] / "bench"
    simulate = runpy.run_path(str(bench / "t080_health.py"))["simulate"]
    expected = json.loads((bench / "results/t080_health.json").read_text())
    assert simulate() == simulate() == expected
    assert expected["recovered"]
    assert 4.5 < expected["detection_s"] <= 6
