from dataclasses import replace
import time

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.lan import CONTRIBUTOR, DAY, MEMBER, Route
from p2pinfer.membership import Authority
from p2pinfer.protocol import PrivacyProfile


def pair():
    private = Ed25519PrivateKey.generate(), X25519PrivateKey.generate()
    return private, tuple(k.public_key().public_bytes_raw() for k in private)


def denied(fn):
    with pytest.raises(ProtocolError) as caught:
        fn()
    assert caught.value.code == ErrorCode.E_UNTRUSTED


def test_reconnect_after_restart_and_rollback(tmp_path):
    db = tmp_path / "members"
    signer = Ed25519PrivateKey.generate()
    ca = Authority(db, signer)
    ca.initialize()
    private, server = pair()
    cert = ca.redeem(ca.invite(*server, CONTRIBUTOR))
    _, first = pair()
    _, next_pair = pair()
    invite = ca.invite(*first, MEMBER)
    old = ca.redeem(invite)
    net, _, stale = ca.snapshot()

    def route(peer):
        network, floor, latest = Authority(db, signer).snapshot()
        assert network == net
        return Route(net, ca.public, cert, peer, *private, lambda: latest,
                     PrivacyProfile.PRIVATE, minimum_generation=floor)

    assert route(old).check(False) == first
    new = ca.rotate(first[0], *next_pair)
    denied(lambda: Authority(db, signer).redeem(invite))
    denied(lambda: route(old).check(False))
    denied(lambda: replace(route(old), revocations=lambda: stale).check(False))
    assert route(new).check(False) == next_pair
    ca.revoke(next_pair[0])
    denied(lambda: route(new).check(False))
    denied(lambda: ca.renew(next_pair[0]))


def test_renewal_window_and_expiry(tmp_path, monkeypatch):
    ca = Authority(tmp_path / "state", Ed25519PrivateKey.generate())
    ca.initialize()
    now = int(time.time())
    monkeypatch.setattr(time, "time", lambda: now)
    _, keys = pair()
    first = ca.redeem(ca.invite(*keys, MEMBER))
    now += 6 * DAY - 1
    assert ca.renew(keys[0]) == first
    now += 1
    renewed = ca.renew(keys[0])
    assert renewed[:97] == first[:97] and renewed != first
    assert ca.certificate(keys[0]) == renewed == ca.renew(keys[0])
    now += 7 * DAY
    denied(lambda: ca.renew(keys[0]))
