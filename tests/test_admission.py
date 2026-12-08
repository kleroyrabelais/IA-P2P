"""Tests de l'admission atomique par baux (CDC §10.1, §20.2, §8.9)."""

import threading

import pytest

from p2pinfer.admission import LeaseState, ResourceBudget
from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.memory import GIB, kv_bytes, kv_bytes_per_token, partition_vram_required


def test_reserve_confirm_release():
    b = ResourceBudget(1000)
    lease = b.reserve("s1", 400, ttl_s=5, now=0)
    assert lease.state is LeaseState.RESERVED and b.used() == 400
    b.confirm(lease.lease_id, now=1)
    assert lease.state is LeaseState.CONFIRMED
    b.release(lease.lease_id)
    assert lease.state is LeaseState.RELEASED and b.used() == 0


def test_no_capacity():
    b = ResourceBudget(1000)
    b.reserve("s1", 700, 5, 0)
    with pytest.raises(AdmissionError) as ei:
        b.reserve("s2", 400, 5, 0)
    assert ei.value.code is ErrorCode.E_NO_CAPACITY
    assert not ei.value.fatal and ei.value.recovery == "select_other_node"
    assert b.used() == 700
    with pytest.raises(AdmissionError):
        b.reserve("s3", 2000, 5, 0)


def test_same_session_twice_refused():
    b = ResourceBudget(1000)
    b.reserve("s1", 100, 5, 0)
    with pytest.raises(AdmissionError) as ei:
        b.reserve("s1", 100, 5, 0)
    assert ei.value.code is ErrorCode.E_INVALID_STATE


def test_double_release():
    b = ResourceBudget(1000)
    lease = b.reserve("s1", 100, 5, 0)
    b.release(lease.lease_id)
    with pytest.raises(AdmissionError) as ei:
        b.release(lease.lease_id)
    assert ei.value.code is ErrorCode.E_INVALID_STATE
    assert b.used() == 0
    with pytest.raises(AdmissionError):
        b.release("nope")


def test_expiry():
    b = ResourceBudget(1000)
    l1 = b.reserve("s1", 600, ttl_s=10, now=0)
    l2 = b.reserve("s2", 300, ttl_s=10, now=0)
    b.confirm(l2.lease_id, now=5)
    assert b.expire(now=9.99) == []
    assert b.expire(now=10) == [l1.lease_id]
    assert l1.state is LeaseState.EXPIRED and b.used() == 300
    with pytest.raises(AdmissionError):
        b.confirm(l1.lease_id, now=11)


def test_confirm_after_ttl_refused_and_freed():
    b = ResourceBudget(1000)
    lease = b.reserve("s1", 600, ttl_s=2, now=0)
    with pytest.raises(AdmissionError):
        b.confirm(lease.lease_id, now=3)
    assert lease.state is LeaseState.EXPIRED and b.used() == 0


def test_reserve_purges_expired_first():
    b = ResourceBudget(1000)
    b.reserve("s1", 900, ttl_s=1, now=0)
    lease = b.reserve("s2", 900, ttl_s=1, now=5)
    assert lease.active and b.used() == 900


def test_confirm_twice_refused():
    b = ResourceBudget(1000)
    lease = b.reserve("s1", 100, 5, 0)
    b.confirm(lease.lease_id, 1)
    with pytest.raises(AdmissionError):
        b.confirm(lease.lease_id, 1)


def test_concurrent_last_slot_exactly_one_wins():
    for _ in range(20):
        b = ResourceBudget(1000)
        b.reserve("base", 600, 60, 0)
        n = 16
        barrier = threading.Barrier(n)
        wins, losses = [], []

        def worker(i):
            barrier.wait()
            try:
                wins.append(b.reserve(f"s{i}", 400, 60, 0))
            except AdmissionError as e:
                assert e.code is ErrorCode.E_NO_CAPACITY
                losses.append(i)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(wins) == 1 and len(losses) == n - 1
        assert b.used() == 1000


def test_concurrent_release_and_reserve_consistent():
    b = ResourceBudget(10_000)
    errors = []

    def worker(i):
        try:
            for j in range(200):
                try:
                    lease = b.reserve(f"t{i}-{j}", 1000, 60, 0)
                except AdmissionError:
                    continue
                assert b.used() <= b.capacity
                b.release(lease.lease_id)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and b.used() == 0


def _retained(b, sid, size, t):
    lease = b.reserve(sid, size, 5, t)
    b.confirm(lease.lease_id, t)
    b.retain(lease.lease_id, t)
    return lease


def test_eviction_oldest_first():
    b = ResourceBudget(1000)
    a = _retained(b, "a", 300, 1)
    c = _retained(b, "c", 300, 3)
    bb = _retained(b, "b", 300, 2)
    assert b.retained_bytes() == 900
    lease = b.reserve("new", 500, 5, 4)
    assert lease.evicted == (a.lease_id, bb.lease_id)
    assert a.state is LeaseState.EVICTED and bb.state is LeaseState.EVICTED
    assert c.state is LeaseState.RETAINED
    assert b.used() == 800


def test_eviction_skipped_when_insufficient():
    b = ResourceBudget(1000)
    r = _retained(b, "r", 200, 0)
    b.reserve("busy", 700, 60, 0)
    with pytest.raises(AdmissionError) as ei:
        b.reserve("big", 400, 5, 1)
    assert ei.value.code is ErrorCode.E_NO_CAPACITY
    assert r.state is LeaseState.RETAINED  # rien évincé inutilement
    assert b.used() == 900


def test_eviction_disabled():
    b = ResourceBudget(1000)
    _retained(b, "r", 800, 0)
    with pytest.raises(AdmissionError):
        b.reserve("new", 500, 5, 1, evict_retained=False)


def test_evict_retained_for_policy():
    b = ResourceBudget(1000)
    x = _retained(b, "x", 400, 0)
    y = _retained(b, "y", 400, 1)
    assert b.evict_retained_for(100) == []   # place suffisante
    assert b.evict_retained_for(2000) == []  # impossible
    assert b.evict_retained_for(500) == [x.lease_id]
    assert y.state is LeaseState.RETAINED and b.available() == 600


def test_retention_ttl_and_resume():
    b = ResourceBudget(1000)
    lease = _retained(b, "r", 300, 0)
    b.resume(lease.lease_id, 100)
    assert lease.state is LeaseState.CONFIRMED
    b.retain(lease.lease_id, 200, retention_ttl_s=600)
    assert b.expire(799) == []
    assert b.expire(800) == [lease.lease_id]
    assert b.used() == 0
    other = _retained(b, "o", 100, 0)
    with pytest.raises(AdmissionError):
        b.resume(other.lease_id, 601)


def test_retain_requires_confirmed():
    b = ResourceBudget(1000)
    lease = b.reserve("s", 100, 5, 0)
    with pytest.raises(AdmissionError):
        b.retain(lease.lease_id, 0)


def test_zeroizer_called_before_reuse():
    zeroed = []
    b = ResourceBudget(1000, zeroizer=lambda l: zeroed.append((l.lease_id, b._used)))
    l1 = b.reserve("s1", 600, 5, 0)
    b.release(l1.lease_id)
    l2 = b.reserve("s2", 600, 1, 0)
    b.expire(2)
    assert zeroed == [(l1.lease_id, 600), (l2.lease_id, 600)]


@pytest.mark.parametrize("kwargs", [
    dict(session_id="", breakdown=10, ttl_s=5, now=0),
    dict(session_id="a b", breakdown=10, ttl_s=5, now=0),
    dict(session_id=5, breakdown=10, ttl_s=5, now=0),
    dict(session_id="s", breakdown=-1, ttl_s=5, now=0),
    dict(session_id="s", breakdown=1.5, ttl_s=5, now=0),
    dict(session_id="s", breakdown=10, ttl_s=0, now=0),
    dict(session_id="s", breakdown=10, ttl_s=1e9, now=0),
    dict(session_id="s", breakdown=10, ttl_s=5, now=float("nan")),
    dict(session_id="s", breakdown=10, ttl_s=True, now=0),
])
def test_reserve_validation(kwargs):
    b = ResourceBudget(1000)
    with pytest.raises(AdmissionError):
        b.reserve(**kwargs)
    assert b.used() == 0


def test_budget_rejects_bad_capacity():
    with pytest.raises(AdmissionError):
        ResourceBudget(-1)


def test_cdc_kv_admission_example():
    """§10.2 : 2,5 Gio à 8192 tokens, 40 Gio à 131072 tokens (modèle complet)."""
    per = kv_bytes_per_token(80, 8, 128, 2)
    assert kv_bytes(per, 8192) == int(2.5 * GIB)
    assert kv_bytes(per, 131072) == 40 * GIB
    bd = partition_vram_required(weights=10 * GIB, kv_per_token=per, context=8192)
    assert bd.kv == int(2.5 * GIB)
    b = ResourceBudget(14 * GIB)
    lease = b.reserve("ok", bd, 5, 0)
    assert lease.nbytes == bd.total and lease.breakdown is bd
    big = partition_vram_required(weights=10 * GIB, kv_per_token=per, context=131072)
    with pytest.raises(AdmissionError) as ei:
        ResourceBudget(48 * GIB).reserve("big", big, 5, 0)
    assert ei.value.code is ErrorCode.E_NO_CAPACITY


# --- régressions revue adversariale ---

def test_session_id_trailing_newline_refused():
    b = ResourceBudget(1000)
    with pytest.raises(AdmissionError) as ei:
        b.reserve("abc\n", 10, 5, 0)
    assert ei.value.code is ErrorCode.E_MALFORMED


@pytest.mark.parametrize("field", ["now", "ttl_s"])
def test_huge_int_time_refused_explicitly(field):
    b = ResourceBudget(1000)
    kwargs = dict(session_id="s", breakdown=10, ttl_s=5, now=0)
    kwargs[field] = 10 ** 400
    with pytest.raises(AdmissionError):
        b.reserve(**kwargs)
    with pytest.raises(AdmissionError):
        b.expire(10 ** 400)


def test_mutating_returned_lease_does_not_corrupt_accounting():
    b = ResourceBudget(1000)
    lease = b.reserve("s", 400, 5, 0)
    lease.nbytes = 0  # appelant malveillant / maladroit
    b.release(lease.lease_id)
    assert b.used() == 0 and b.available() == 1000


def test_forged_breakdown_refused():
    from p2pinfer.memory import VramBreakdown
    b = ResourceBudget(10 ** 6)
    neg = VramBreakdown(1000, -500, 0, 0, 0, 100)
    no_margin = VramBreakdown(1000, 0, 0, 0, 0, 0)
    for bd in (neg, no_margin):
        with pytest.raises(AdmissionError):
            b.reserve("s", bd, 5, 0)
    assert b.used() == 0


def test_retained_bytes_and_eviction_use_internal_size():
    b = ResourceBudget(1000)
    l1 = b.reserve("a", 600, 5, 0)
    b.confirm(l1.lease_id, 1)
    b.retain(l1.lease_id, 2)
    l1.nbytes = 1
    assert b.retained_bytes() == 600
    l2 = b.reserve("b", 900, 5, 3)
    assert l2.evicted == (l1.lease_id,) and b.used() == 900
