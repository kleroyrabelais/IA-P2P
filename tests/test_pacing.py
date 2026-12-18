from concurrent.futures import ThreadPoolExecutor
from queue import Queue

import pytest

from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.pacing import FairPacer, Priority


def test_budget_and_idle():
    p = FairPacer(25, burst_bytes=25000, max_flows=1)
    assert p.rate == 2_500_000
    assert p.poll(0) == (None, None)
    p.request(1, 25000)
    with pytest.raises(P2PError) as exc:
        p.request(2, 1)
    assert exc.value.code == ErrorCode.E_BACKPRESSURE
    assert p.poll(5) == (1, 0)
    p.request(2, 25000)
    assert p.poll(5) == (None, .01)
    assert p.poll(100) == (2, 0)
    p.request(1, 25000)
    assert p.poll(100) == (None, .01)
    with pytest.raises(ValueError):
        p.poll(99)


def test_bytes_and_reactivation():
    p = FairPacer(25)
    sizes = [10, 20, 40]
    totals = [0]*3
    for i, size in enumerate(sizes):
        p.request(i, size)
    for _ in range(70):
        i, _ = p.poll(0)
        totals[i] += sizes[i]
        p.request(i, sizes[i])
    assert totals == [400]*3
    p.cancel(0)
    p.cancel(2)
    for _ in range(50):
        assert p.poll(0)[0] == 1
        p.request(1, 20)
    p.request(2, 20)
    assert {p.poll(0)[0], p.poll(0)[0]} == {1, 2}


def test_feedback_and_priorities():
    p = FairPacer(1, burst_bytes=100)
    p.request(1, 100, Priority.STORAGE)
    p.observe(10, 16)
    assert p.poll(0) == (None, None)
    p.observe(100, 126)
    p.request(2, 100)
    assert p.poll(0)[0] == 2
    p.request(2, 100)
    assert p.poll(0)[1] == pytest.approx(100 / 75000)
    p.request(3, 10, Priority.DECODE)
    p.request(4, 10, Priority.URGENT)
    assert [p.poll(0)[0], p.poll(0)[0]] == [4, 3]
    p.cancel(2)
    for _ in range(3):
        p.observe(10, 11)
        assert p.poll(1)[0] is None
    p.observe(10, 11)
    assert p.poll(1)[0] == 1
    manual = FairPacer(1, manual=True)
    manual.observe(10, 100)
    manual.request(1, 1, Priority.STORAGE)
    assert manual.poll(0)[0] == 1


@pytest.mark.parametrize("bad", [None, 0, -1, True, float("nan"), float("inf")])
def test_invalid(bad):
    with pytest.raises(ValueError):
        FairPacer(bad)
    p = FairPacer(1)
    with pytest.raises(ValueError):
        p.request(1, bad)
    with pytest.raises(ValueError):
        p.observe(1, bad)


@pytest.fixture
def bench():
    pytest.importorskip("cryptography")
    from bench import t071_lan
    return t071_lan


def test_metrics(bench):
    idle = bench.stats([2, 4])
    result = bench.sample([100, 100, 0], 2, list(range(1, 21)), idle)
    assert result["total_mbps"] == 13.1072
    assert result["jain"] == pytest.approx(2/3)
    assert result["delta_median_ms"] == 7.5
    assert result["delta_p95_ms"] == 15
    assert bench.jain([3, 3, 3]) == 1
    for missing in ([], [0, 0], [1, None], [float("nan")]):
        with pytest.raises(ValueError):
            bench.jain(missing)
    for counts, rtt in (([1, 1], [1]), ([1]*3, []), ([321, 0, 0], [1]),
                        (None, [1]), ([1]*3, [None])):
        with pytest.raises(P2PError):
            bench.sample(counts, 2, rtt, idle)


def test_bounds():
    for fraction in (.69, .86):
        with pytest.raises(ValueError):
            FairPacer(25, fraction=fraction)
    p = FairPacer(25, burst_bytes=100)
    with pytest.raises(ValueError):
        p.request(1, 101)
    p.request(1, 100)
    with pytest.raises(P2PError):
        p.request(1, 100)
    assert p.poll(0)[0] == 1
    p.request(1, 100)
    assert p.poll(.00002)[1] == pytest.approx(.00002)
    assert p.poll(.00004)[0] == 1


class MemoryLink:
    def __init__(self):
        self.queue = Queue()
        self.pending = b""

    def recv(self, n):
        data = self.pending or self.queue.get(timeout=2)
        self.pending = data[n:]
        return data[:n]


def test_exchange_without_network(bench, monkeypatch):
    monkeypatch.setattr(bench, "SECONDS", .15)
    monkeypatch.setattr(bench, "MODES", ("fifo", "equitable"))
    left = [MemoryLink() for _ in range(4)]
    right = [MemoryLink() for _ in range(4)]
    for a, b in zip(left, right):
        a.sendall = b.queue.put
        b.sendall = a.queue.put
    with ThreadPoolExecutor(6) as pool:
        receiver = pool.submit(bench.direction, right[:3], right[3], pool, False)
        result = bench.direction(left[:3], left[3], pool, True)
        assert receiver.result() == result
    assert result["fifo"]["jain"]["median"] == pytest.approx(49/63)
    assert result["equitable"]["jain"]["median"] > .95
