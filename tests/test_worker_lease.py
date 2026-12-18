import pytest

from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.worker_lease import WorkerSlot


class Worker:
    def __init__(self, slot, stuck=False):
        self.slot = slot
        self.proc = self
        self.stuck = stuck
        self.code = None

    def stop(self):
        assert self.slot.used == 100
        if not self.stuck:
            self.code = 0

    def poll(self):
        return self.code


def start(slot, worker, checkpoint=lambda _: None, **overrides):
    defaults = dict(launch=lambda: worker, open_session=lambda _: None, checkpoint=checkpoint)
    return slot.transaction("same", ttl=5, **(defaults | overrides))


@pytest.mark.parametrize("cut", ["reserved", "started", "opened", "confirmed", "serving"])
def test_cut_then_restart(cut):
    slot = WorkerSlot(100)
    worker = Worker(slot)

    def signal(stage):
        assert slot.used == 100
        with pytest.raises(AdmissionError) as err:
            with start(slot, worker):
                pytest.fail("double réservation")
        assert err.value.code == ErrorCode.E_BACKPRESSURE
        if stage == cut:
            raise ConnectionError

    with pytest.raises(ConnectionError):
        with start(slot, worker, signal):
            signal("serving")
    assert slot.used == 0
    assert worker.code == (None if cut == "reserved" else 0)
    replacement = Worker(slot)
    with start(slot, replacement):
        assert slot.used == 100
    assert replacement.code == 0 and slot.used == 0


@pytest.mark.parametrize("failure", ["launch", "open_session"])
def test_local_failure(failure):
    slot = WorkerSlot(100)
    worker = Worker(slot)

    def fail(*args):
        raise RuntimeError

    with pytest.raises(RuntimeError):
        with start(slot, worker, **{failure: fail}):
            pytest.fail()
    assert slot.used == 0 and worker.code == (None if failure == "launch" else 0)


def test_late_commit_and_dead_process():
    clock = [0]
    slot = WorkerSlot(100, clock=lambda: clock[0])
    worker = Worker(slot)

    def delay(stage):
        if stage == "opened":
            clock[0] += 5

    with pytest.raises(AdmissionError) as err:
        with start(slot, worker, delay):
            pytest.fail()
    assert err.value.code == ErrorCode.E_INVALID_STATE
    assert slot.used == 0 and worker.code == 0
    with pytest.raises(AdmissionError) as err:
        with start(slot, worker):
            pytest.fail()
    assert err.value.code == ErrorCode.E_PEER_LOST
    assert slot.used == 0


def test_stuck_worker_prevents_reuse():
    slot = WorkerSlot(100)
    with pytest.raises(AdmissionError) as err:
        with start(slot, Worker(slot, stuck=True)):
            pass
    assert err.value.code == ErrorCode.E_INTERNAL
    with pytest.raises(AdmissionError) as err:
        with start(slot, Worker(slot)):
            pytest.fail()
    assert err.value.code == ErrorCode.E_NO_CAPACITY
    assert slot.used == 100
