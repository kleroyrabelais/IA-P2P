import json
import socket
from contextlib import ExitStack
from dataclasses import replace
from functools import partial

import pytest

from bench.t070_paths import HOST, _routes, echo, listen, run
from p2pinfer.diagnostics import Metrics, check_export
from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.lan import connect_agent
from p2pinfer.protocol import PrivacyProfile
from p2pinfer.relay import Relay, splice


def test_authenticated_echo_both_paths():
    pytest.importorskip("noise.connection")
    report = run(2)
    assert HOST not in json.dumps(report)
    direct, relay = (report["cases"][p]["connections"] for p in ("direct", "relay"))
    assert direct["attempts"] == {"direct": {"ok": 2}}
    assert relay["attempts"]["direct"] == relay["fallback"]
    assert relay["relay"]["ok"]["handshake_ms"]["count"] == 2


def test_relay_unavailable_after_tcp_timeout(monkeypatch):
    client, _ = _routes()
    calls = []

    def fail(address, timeout):
        calls.append((address, timeout))
        if len(calls) == 1:
            raise TimeoutError
        raise ConnectionRefusedError

    monkeypatch.setattr(socket, "create_connection", fail)
    metrics = Metrics()
    with pytest.raises(ProtocolError) as err:
        connect_agent(client, HOST, 1, 10, client.profile, metrics.connection, relay=Relay(HOST, 2))
    assert err.value.code == ErrorCode.E_PEER_LOST
    assert calls == [((HOST, 1), 1), ((HOST, 2), 2)]
    out = metrics.export()
    info = out["connections"]
    assert info["attempts"] == {"direct": {"tcp_timeout": 1}, "relay": {"tcp_refused": 1}}
    assert info["fallback"] == {"tcp_timeout": 1}
    info["fallback"] = {HOST: 1}
    with pytest.raises(ValueError):
        check_export(out)


@pytest.mark.parametrize("case", ["local_refused", "handshake_closed", "identity_refused", "handshake_timeout"])
def test_no_retry_after_refusal_or_noise(case):
    pytest.importorskip("noise.connection")
    client, server = _routes()
    metrics = Metrics()
    if case == "local_refused":
        client = replace(client, profile=PrivacyProfile.TRUSTED)
    if case == "handshake_closed":
        server = replace(server, profile=PrivacyProfile.TRUSTED)

    def respond(sock):
        if case == "identity_refused":
            sock.recv(48)
            sock.sendall(b"x" * 48)
        elif case == "handshake_timeout":
            sock.settimeout(2)
            while sock.recv(128):
                pass
        else:
            echo(server, sock)

    with ExitStack() as stack:
        target = listen(stack, respond)
        proxy = listen(stack, partial(echo, server))
        with pytest.raises(ProtocolError):
            connect_agent(client, *target.address, 0.3, client.profile, metrics.connection,
                          relay=Relay(*proxy.address))
    assert not proxy.outcomes
    assert metrics.export()["connections"]["attempts"] == {"direct": {case: 1}}
    if case == "handshake_closed":
        assert target.outcomes == {"E_UNTRUSTED": 1}


@pytest.mark.parametrize("options,code", [({"max_bytes": 1}, "E_LIMIT"), ({"seconds": 0.1}, "E_PEER_LOST")])
def test_opaque_proxy_bounds(options, code):
    with ExitStack() as stack:
        target = stack.enter_context(socket.create_server((HOST, 0)))
        proxy = listen(stack, partial(splice, host=HOST, port=target.getsockname()[1], **options))
        with socket.create_connection(proxy.address, timeout=3) as sock:
            if "max_bytes" in options:
                sock.sendall(b"ab")
            assert not sock.recv(1)
    assert proxy.outcomes == {code: 1}


@pytest.mark.parametrize("args", [("example.org", 1), (HOST, 0), (HOST, 1, float("nan")), (HOST, True)])
def test_bad_policy(args):
    with pytest.raises(ProtocolError):
        Relay(*args)
