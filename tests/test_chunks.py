import pytest

from p2pinfer.chunks import ChunkQueue
from p2pinfer.errors import EngineError


def take(q):
    return q.take(decode_us=10, prefill_us_per_token=1)


def test_partial_tail_and_credit():
    q = ChunkQueue(credits=1, block=4)
    q.submit("p", 0, 10, decode=False)
    for position, size in [(0, 4), (4, 4), (8, 2)]:
        job, = take(q)
        assert (job.position, job.count) == (position, size)
        assert take(q) == ()
        assert q.finish(job)
        with pytest.raises(EngineError):
            q.finish(job)
    assert not q.flight and not q.waiting


def test_decode_first_and_adaptive():
    q = ChunkQueue(credits=3, block=128, target_us=24)
    q.submit("p", 0, 500, decode=False)
    q.submit("a", 9, 1, decode=True)
    q.submit("b", 8, 1, decode=True)
    jobs = take(q)
    assert [(j.sid, j.count) for j in jobs] == [("a", 1), ("b", 1), ("p", 4)]
    q.cancel("b")
    assert [j.sid for j in jobs if q.finish(j)] == ["a", "p"]
    assert take(q)[0].count == 12


def test_cancellation_and_queue_bound():
    q = ChunkQueue(credits=1, block=2, capacity=2)
    q.submit("p", 0, 4, decode=False)
    job, = take(q)
    q.submit("a", 1, 1, decode=True)
    q.cancel("p")
    with pytest.raises(EngineError):
        q.submit("b", 1, 1, decode=True)
    assert take(q) == () and not q.finish(job)
    assert take(q)[0].sid == "a"
    q.submit("c", 1, 1, decode=True)
    q.cancel("c")
    assert not q.waiting


def test_decode_never_waits_behind_new_prefill():
    q = ChunkQueue(credits=1, block=128)
    q.submit("p", 0, 1000, decode=False)
    for p in range(16):
        q.submit("d", p, 1, decode=True)
        job, = take(q)
        assert job.sid == "d"
        q.finish(job)
    assert take(q)[0].sid == "p"
