from concurrent.futures import ThreadPoolExecutor

import pytest

from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.host_guard import HostGuard


class Sink:
    def __init__(self):
        self.payload = []

    def sendall(self, data):
        self.payload.append(data)


def refused(code, fn):
    with pytest.raises(AdmissionError) as err:
        fn()
    assert err.value.code == code


@pytest.fixture
def setup():
    now = [0.]
    guard = HostGuard(80, 75, clock=lambda: now[0])
    guard.sample(lambda: 60)
    return now, guard, Sink()


def test_rolling_window_is_shared(setup):
    now, g, a = setup
    b = Sink()
    g.send(a, bytes(6))
    now[0] = .99
    g.send(b, bytes(4))
    refused(ErrorCode.E_BACKPRESSURE, lambda: g.send(a, b"x"))
    now[0] = 1
    refused(ErrorCode.E_BACKPRESSURE, lambda: g.send(a, bytes(7)))
    g.send(b, bytes(6))
    refused(ErrorCode.E_LIMIT, lambda: g.send(a, bytes(11)))
    assert g.charged_bytes == 16 and len(a.payload) == 1 and len(b.payload) == 2


def test_concurrent_producers(setup):
    _, g, sink = setup
    def submit(_):
        try:
            g.send(sink, b"ab")
            return 1
        except AdmissionError as exc:
            assert exc.code == ErrorCode.E_BACKPRESSURE
            return 0
    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(submit, range(50))) == 5
    assert len(sink.payload) == 5


def test_overheat_and_hysteresis(setup):
    now, g, sink = setup
    for i, t in enumerate([75, 76, 80, 72, 74, 72, 72], 1):
        now[0] = i
        g.sample(lambda: t)
        if i < 7:
            refused(ErrorCode.E_NO_CAPACITY, g.admit)
        if 3 <= i < 7:
            refused(ErrorCode.E_NO_CAPACITY, lambda: g.send(sink, b"x"))
    g.admit()
    g.send(sink, b"y")
    assert sink.payload == [b"y"]


@pytest.mark.parametrize("value", [None, True, float("nan"), float("inf"), -41, 151])
def test_missing_then_recovery(setup, value):
    now, g, sink = setup
    refused(ErrorCode.E_UNSUPPORTED, lambda: g.sample(lambda: value))
    refused(ErrorCode.E_UNSUPPORTED, g.admit)
    refused(ErrorCode.E_UNSUPPORTED, lambda: g.send(sink, b"x"))
    now[0] = 1
    assert g.sample(lambda: 60) == "missing"
    now[0] = 2
    assert g.sample(lambda: 60) == "normal"
    g.admit()
    now[0] = 4.01
    refused(ErrorCode.E_UNSUPPORTED, g.admit)


def test_failed_send_stays_charged(setup):
    _, g, sink = setup
    def fail(_):
        raise ConnectionError
    sink.sendall = fail
    with pytest.raises(ConnectionError):
        g.send(sink, bytes(10))
    assert g.charged_bytes == 10
