import threading
from unittest.mock import Mock

import pytest

from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.worker import BlockingCredit, _Connection


def connection():
    worker = Mock(credit=1, timeout_s=10)
    return _Connection(worker, Mock(), 1)


def test_full_queue_refuses_work_without_waiting():
    conn = connection()
    for _ in range(conn.q.maxsize):
        conn._enqueue("open", None)
    with pytest.raises(P2PError) as error:
        conn._enqueue("open", None)
    assert error.value.code is ErrorCode.E_BACKPRESSURE


def test_shutdown_waits_for_inflight_allocation_and_discards_queue():
    conn = connection()
    conn.down_credit = BlockingCredit(1)
    conn.down_credit.acquire(1)
    started = threading.Event()
    late_session = Mock(key="late-allocation", lease=None, deadline=None)
    handled = []

    def open_session(frame):
        handled.append(frame)
        started.set()
        try:
            conn.down_credit.acquire(10)
        except P2PError:
            with conn.lock:
                conn.sessions[b"late"] = late_session

    conn._do_open = open_session
    conn._enqueue("open", 1)
    conn._enqueue("open", 2)
    compute = threading.Thread(target=conn._compute_loop)
    compute.start()
    try:
        assert started.wait(3)
    finally:
        conn._shutdown(compute, None)
    assert handled == [1]
    assert not conn.sessions
    conn.w.engine.kv_release.assert_called_once_with("late-allocation")
