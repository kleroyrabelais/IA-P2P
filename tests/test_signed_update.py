from dataclasses import replace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from p2pinfer.signed_update import Installation, LIMIT, STAGES, UpdateError, manifest


@pytest.fixture
def setup_app(tmp_path):
    key = Ed25519PrivateKey.generate()

    def pack(version, channel="stable"):
        data = bytes([version]) * 128
        header = manifest(channel, version, data)
        return header + key.sign(header) + data

    app = Installation(tmp_path, key.public_key())
    app.install(pack(1), initial=True)
    return app, pack


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("restore", [False, True])
def test_reopen(setup_app, stage, restore):
    app, pack = setup_app

    def stop(point):
        if point == stage:
            raise InterruptedError

    if restore:
        app.install(pack(2))
    with pytest.raises(InterruptedError):
        if restore:
            app.restore(checkpoint=stop)
        else:
            app.install(pack(2), checkpoint=stop)
    expected = 2 if restore != (stage == "committed") else 1
    assert replace(app).recover().package == pack(expected)


def test_policy(setup_app):
    app, pack = setup_app
    app.install(pack(3))
    for version in (1, 2, 3):
        with pytest.raises(UpdateError, match="E_VERSION"):
            app.install(pack(version))
    with pytest.raises(UpdateError, match="E_VERSION"):
        replace(app, revoked=frozenset({1})).restore()
    assert app.recover().version == 3
    app.restore()
    assert app.recover().package == pack(1)
    with pytest.raises(UpdateError):
        app.restore()
    with pytest.raises(UpdateError):
        app.install(pack(2))
    app.install(pack(4))
    assert app.recover().version == 4


def test_rejections_before_write(setup_app):
    app, pack = setup_app
    packet = pack(2)
    for data, code in (
        (packet[:60] + bytes([packet[60] ^ 1]) + packet[61:], "E_UNTRUSTED"),
        (packet[:-1] + b"x", "E_MANIFEST_MISMATCH"),
        (packet[:-1], "E_MANIFEST_MISMATCH"),
        (packet + packet, "E_MANIFEST_MISMATCH"),
        (pack(2, "beta"), "E_VERSION"),
        (bytes(2 * LIMIT + 500), "E_MANIFEST_MISMATCH"),
    ):
        with pytest.raises(UpdateError, match=code):
            app.install(data)
    with pytest.raises(UpdateError):
        app.install(packet, initial=True)
    with pytest.raises(UpdateError):
        replace(app, revoked=frozenset({2})).install(packet)
    assert not (app.root / "pending").exists()
    assert app.recover().package == pack(1)


def test_fail_closed(setup_app):
    app, pack = setup_app
    with pytest.raises(UpdateError):
        replace(app, revoked=frozenset({1})).recover()
    app.install(pack(2))
    state = app.root / "installed"
    state.write_bytes(state.read_bytes()[:-1])
    with pytest.raises(UpdateError):
        app.restore()
    with pytest.raises(UpdateError):
        app.recover()
