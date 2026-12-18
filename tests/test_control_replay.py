from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from p2pinfer.control import ControlVerifier, sign_control
from p2pinfer.errors import ErrorCode, ProtocolError

NET = b"n"*32
RECIPIENT = b"r"*32
KEY = Ed25519PrivateKey.generate()
PEER = KEY.public_key().public_bytes_raw()


def frame(key=KEY, timestamp=100, **kw):
    op = "cancelSession" if "session_id" in kw else "listModels"
    return sign_control(key, NET, RECIPIENT, op, now=timestamp, **kw)


def refused(fn, code=ErrorCode.E_UNTRUSTED):
    with pytest.raises(ProtocolError) as err:
        fn()
    assert err.value.code == code


def test_time_boundaries_and_version():
    with closing(ControlVerifier(NET, RECIPIENT)) as v:
        v.verify(frame(timestamp=105), PEER, now=100)
        refused(lambda: v.verify(frame(timestamp=106), PEER, now=100))
        refused(lambda: v.verify(frame(timestamp=40), PEER, now=100))
        refused(lambda: v.verify(frame().replace(b'"version":1', b'"version":9'), PEER, now=100),
                ErrorCode.E_VERSION)
        v.verify(frame(timestamp=99), PEER, now=99)
        refused(lambda: v.verify(frame(timestamp=94), PEER, now=94))


def test_persistent_concurrent_replay_and_clock(tmp_path):
    db = tmp_path / "nonce.db"
    message = frame()

    def race(_):
        with closing(ControlVerifier(NET, RECIPIENT, database=db)) as v:
            try:
                v.verify(message, PEER, now=100)
            except ProtocolError as exc:
                assert exc.code == ErrorCode.E_UNTRUSTED
                return 0
            return 1

    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(race, range(8))) == 1
    with closing(ControlVerifier(NET, RECIPIENT, database=db)) as v:
        v.verify(frame(timestamp=160), PEER, now=160)
    with closing(ControlVerifier(NET, RECIPIENT, database=db)) as v:
        refused(lambda: v.verify(message, PEER, now=159))
        refused(lambda: v.verify(message, PEER, now=100))
    refused(lambda: ControlVerifier(b"x"*32, RECIPIENT, database=db))


def test_pressure_isolation_and_cancel_reserve():
    other = Ed25519PrivateKey.generate()
    with closing(ControlVerifier(NET, RECIPIENT, capacity=8)) as v:
        first = frame()
        v.verify(first, PEER, now=100)
        refused(lambda: v.verify(frame(), PEER, now=100), ErrorCode.E_BACKPRESSURE)
        v.verify(frame(other), other.public_key().public_bytes_raw(), now=100)
        v.verify(frame(session_id="s"), PEER, now=100)
        refused(lambda: v.verify(first, PEER, now=100))
        refused(lambda: v.verify(frame(session_id="s"), PEER, now=100), ErrorCode.E_BACKPRESSURE)
        v.verify(frame(timestamp=160), PEER, now=160)
