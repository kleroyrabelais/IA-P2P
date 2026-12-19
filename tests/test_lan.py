import json
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from p2pinfer.diagnostics import Metrics
from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.lan import (AgentServer, Route, MEMBER, CONTRIBUTOR, DAY, issue, revoke_list,
                          serve_agent, connect_agent, _Channel)
from p2pinfer.model import ModelConfig
from p2pinfer.pipeline_client import PipelineConfig, PipelineClient, reference_generate
from p2pinfer.protocol import PrivacyProfile as Profile
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import launch_worker


def public(key):
    return key.public_key().public_bytes_raw()


@pytest.fixture
def pair():
    network = bytes(range(32))
    ca = Ed25519PrivateKey.generate()
    now = int(time.time()) - 1
    ids = [Ed25519PrivateKey.generate() for _ in range(2)]
    keys = [X25519PrivateKey.generate() for _ in range(2)]
    certs = [issue(ca, network, public(ids[i]), public(keys[i]), role, now, now + 7 * DAY)
             for i, role in enumerate((MEMBER, CONTRIBUTOR))]
    lists = [revoke_list(ca, network, 1, now, now + DAY),
             revoke_list(ca, network, 2, now, now + DAY, [public(ids[1])]),
             revoke_list(ca, network, 3, now, now + DAY, [public(ids[0])])]
    routes = [Route(network, public(ca), certs[i], certs[1-i], ids[i], keys[i],
                    lambda: lists[0], Profile.TRUSTED, frozenset([public(ids[1-i])])) for i in range(2)]
    return *routes, lists


@pytest.mark.parametrize("case", ["revoked", "bad_list", "rollback", "bad_cert", "wrong_network",
                                  "wrong_identity", "wrong_transport", "unapproved", "public", "local", "downgrade"])
def test_before_dial(pair, monkeypatch, case):
    client, server, lists = pair
    changes = dict(revoked=dict(revocations=lambda: lists[1]), bad_list=dict(revocations=lambda: lists[0][:-1]),
                   rollback=dict(minimum_generation=2), bad_cert=dict(peer=client.peer[:-1]+bytes([client.peer[-1]^1])),
                   wrong_network=dict(network=bytes(32)), wrong_identity=dict(identity=server.identity),
                   wrong_transport=dict(transport=server.transport), unapproved=dict(approved=frozenset()),
                   public=dict(profile=Profile.PUBLIC), local=dict(profile=Profile.LOCAL), downgrade={})
    route = replace(client, **changes[case])
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("connexion prématurée"))
    with pytest.raises(P2PError) as err:
        connect_agent(route, "127.0.0.1", 1, 2, Profile.PRIVATE if case == "downgrade" else route.profile)
    assert err.value.code == ErrorCode.E_UNTRUSTED


@pytest.mark.parametrize("case", ["revoked_client", "profile_mismatch", "not_approved"])
def test_refuse_before_worker(pair, monkeypatch, case):
    client, server, lists = pair
    if case == "revoked_client":
        server = replace(server, revocations=lambda: lists[2])
    if case == "profile_mismatch":
        server = replace(server, profile=Profile.PRIVATE)
    if case == "not_approved":
        server = replace(server, approved=frozenset())
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("worker contacté"))
    a, b = socket.socketpair()
    with a, b, ThreadPoolExecutor(1) as pool:
        a.settimeout(3)
        f = pool.submit(serve_agent, b, server, 1, 3)
        with pytest.raises((P2PError, OSError)):
            _Channel(a, client, True)
        with pytest.raises(P2PError) as err:
            f.result(5)
        assert err.value.code == ErrorCode.E_UNTRUSTED


class Seen(list):
    def __call__(self, *record):
        self.append(record)


def dial(route, port, timeout=3.0, host="127.0.0.1"):
    """Une tentative observée : code levé (ou None) et relevé unique."""
    seen, code = Seen(), None
    try:
        connect_agent(route, host, port, timeout, route.profile, seen).close()
    except P2PError as exc:
        code = exc.code
    (record,) = seen  # exactement un relevé
    assert record[0] == "direct"
    return code, record[1], record[2] is not None, record[3] is not None


@pytest.mark.parametrize("case", ["ok", "identity"])
def test_observed_handshake_with_real_peer(pair, case):
    client, server, lists = pair
    if case == "identity":
        server = replace(server, revocations=lambda: lists[2])
    agent = AgentServer(socket.create_server(("127.0.0.1", 0)), lambda s: _Channel(s, server, False).recv(1))
    try:
        found = dial(client, agent.address[1])
    finally:
        agent.close()
    # Côté client, le refus du pair n'est qu'une fermeture : jamais une panne TCP, jamais « ok ».
    assert found == ((None, "ok", True, True) if case == "ok"
                     else (ErrorCode.E_PEER_LOST, "handshake_closed", True, True))
    if case == "identity":  # seul le pair connaît la cause
        assert agent.outcomes == {"E_UNTRUSTED": 1}


@pytest.mark.parametrize("reset", [False, True])
def test_clean_close_and_reset_are_the_same_outcome(pair, monkeypatch, reset):
    from p2pinfer import lan

    def closed(*args):
        if reset:
            raise ConnectionResetError("203.0.113.77")
        raise P2PError(ErrorCode.E_PEER_LOST, "lien agent fermé")

    monkeypatch.setattr(lan, "_exact", closed)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        assert dial(pair[0], listener.getsockname()[1]) == (ErrorCode.E_PEER_LOST, "handshake_closed", True, True)


@pytest.mark.parametrize("error,outcome", [
    (TimeoutError, "tcp_timeout"), (ConnectionRefusedError, "tcp_refused"), (socket.gaierror, "tcp_unreachable")])
def test_tcp_failures_never_export_the_address(pair, monkeypatch, capfd, error, outcome):
    host, port, metrics = "203.0.113.77", 54321, Metrics()

    def fail(address, timeout):
        raise error(f"échec vers {address}")

    monkeypatch.setattr(socket, "create_connection", fail)
    assert dial(pair[0], port, host=host) == (ErrorCode.E_PEER_LOST, outcome, True, False)
    with pytest.raises(P2PError, match="^E_PEER_LOST") as err:
        connect_agent(pair[0], host, port, 3, pair[0].profile, metrics.connection)
    # Les durées sont écartées : leurs décimales peuvent contenir le port par hasard.
    export = json.loads(json.dumps(metrics.export()), parse_float=lambda x: 0)
    text = json.dumps(export) + str(err.value) + "".join(capfd.readouterr())
    assert host not in text and str(port) not in text
    assert metrics.export()["connections"]["attempts"] == {"direct": {outcome: 1}}


def test_silent_and_forged_peers(pair):
    with socket.create_server(("127.0.0.1", 0)) as listener, ThreadPoolExecutor(1) as pool:
        listener.settimeout(5)
        port = listener.getsockname()[1]
        assert dial(pair[0], port, 0.2) == (ErrorCode.E_PEER_LOST, "handshake_timeout", True, True)
        listener.accept()[0].close()

        def forge():
            sock, _ = listener.accept()
            with sock:
                sock.settimeout(5)
                sock.sendall(bytes(48))
                while sock.recv(100):
                    pass

        f = pool.submit(forge)
        assert dial(pair[0], port) == (ErrorCode.E_UNTRUSTED, "identity_refused", True, True)
        f.result(5)


def test_local_refusals_before_and_after_tcp(pair, monkeypatch):
    client, _, lists = pair
    original, opened = socket.create_connection, []

    def revoked_meanwhile(*args, **kwargs):
        opened.append(original(*args, **kwargs))
        lists[0] = lists[1]
        return opened[-1]

    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        monkeypatch.setattr(socket, "create_connection", revoked_meanwhile)
        # Révocation entre les deux contrôles : TCP établi, aucun octet Noise envoyé.
        assert dial(client, port) == (ErrorCode.E_UNTRUSTED, "local_refused", True, False)
        assert opened[0].fileno() == -1
        assert dial(client, port) == (ErrorCode.E_UNTRUSTED, "local_refused", False, False)
        assert len(opened) == 1


def test_missing_lan_extra_is_not_a_network_failure(pair, monkeypatch):
    monkeypatch.setitem(sys.modules, "noise.connection", None)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        assert dial(pair[0], listener.getsockname()[1]) == (ErrorCode.E_UNSUPPORTED, "unsupported", True, False)


def test_broken_observer_changes_nothing(pair):
    client, server, lists = pair

    def broken(*args):
        raise RuntimeError("observateur défaillant")

    agent = AgentServer(socket.create_server(("127.0.0.1", 0)), lambda s: _Channel(s, server, False).recv(1))
    try:
        connect_agent(client, *agent.address, 3, client.profile, broken).close()
        lists[0] = lists[1]
        with pytest.raises(P2PError, match="E_UNTRUSTED"):
            connect_agent(client, *agent.address, 3, client.profile, broken)
    finally:
        agent.close()


def test_large_records_and_tamper(pair):
    client, server, _ = pair
    a, b = socket.socketpair()
    with a, b, ThreadPoolExecutor(1) as pool:
        a.settimeout(5)
        b.settimeout(5)
        f = pool.submit(_Channel, b, server, False)
        sender = _Channel(a, client, True)
        receiver = f.result(5)
        data = bytes(range(256)) * 600
        f = pool.submit(sender.sendall, data)
        out = bytearray()
        while len(out) < len(data):
            out.extend(receiver.recv(4096))
        assert out == data
        f.result(5)
        a.sendall(b"\x00\x11" + bytes(17))
        with pytest.raises(P2PError, match="E_UNTRUSTED"):
            receiver.recv(1)


def test_tcp_agents_send_small_records_without_nagle(pair):
    client, server, _ = pair
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(5)
        with socket.create_connection(listener.getsockname(), timeout=5) as a:
            b, _ = listener.accept()
            with b, ThreadPoolExecutor(1) as pool:
                b.settimeout(5)
                for sock in (a, b):
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 0)
                f = pool.submit(_Channel, b, server, False)
                _Channel(a, client, True)
                f.result(5)
                for sock in (a, b):
                    assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1


def test_authenticated_pipeline_and_live_revocation(pair):
    client, server, lists = pair
    server = replace(server, revocations=lambda snapshot=lists[0]: snapshot)
    model = ModelConfig()
    worker = launch_worker(7, 0, model.n_layers)
    try:
        with socket.create_server(("127.0.0.1", 0)) as listener, ThreadPoolExecutor(1) as pool:
            listener.settimeout(10)
            def respond():
                conn, _ = listener.accept()
                try:
                    serve_agent(conn, server, worker.port, 10)
                except P2PError as exc:
                    assert exc.code == ErrorCode.E_PEER_LOST
            f = pool.submit(respond)
            cfg = PipelineConfig.for_local_model(model, 7, listener.getsockname()[1],
                                                 privacy=Profile.TRUSTED, route=client, timeout_s=10)
            with PipelineClient(cfg) as pipe:
                params = SamplingParams(temperature=0.0)
                sid = bytes(range(16))
                expected = reference_generate(model, 7, [1, 2], 3, params, sid)
                assert pipe.generate([1, 2], 3, params, session_id=sid).tokens == expected
                before = pipe.link.bytes_sent
                lists[0] = lists[1]
                with pytest.raises(P2PError, match="E_UNTRUSTED"):
                    pipe.generate([4], 1, params)
                assert pipe.link.bytes_sent == before
            f.result(10)
    finally:
        worker.stop()


def test_admission_refusal_never_sends_prompt(pair, monkeypatch):
    from p2pinfer.errors import ProtocolError
    from p2pinfer.protocol import MessageType
    client, _, _ = pair
    cfg = PipelineConfig.for_local_model(ModelConfig(), 7, 1, privacy=client.profile, route=client)
    pipe = PipelineClient(cfg)
    from p2pinfer.protocol import CreditWindow
    sent = []

    class Capture:
        closed = False
        bytes_received = 0

        def send(self, frame):
            sent.append(frame.message_type)

        def close(self):
            self.closed = True

    def reject(*args):
        raise ProtocolError(ErrorCode.E_UNTRUSTED, "route refusée")

    pipe.link = Capture()
    pipe._credit = CreditWindow(1)
    monkeypatch.setattr(pipe, "_await_session_ack", reject)
    with pytest.raises(P2PError, match="E_UNTRUSTED"):
        pipe.generate([1, 2], 1, SamplingParams(temperature=0.0))
    assert sent[0] == MessageType.SESSION_OPEN
    assert MessageType.ACTIVATION not in sent


def test_two_workers_with_agents_on_boundary(pair):
    from contextlib import ExitStack
    from p2pinfer.lan import forward_agent
    client, server, _ = pair
    client = replace(client, profile=Profile.PRIVATE)
    server = replace(server, profile=Profile.PRIVATE)
    cfg = ModelConfig()

    def accepted(listener, serve, *args):
        sock, _ = listener.accept()
        try:
            serve(sock, *args, timeout=10)
        except P2PError as exc:
            assert exc.code == ErrorCode.E_PEER_LOST

    with ExitStack() as stack:
        upstream, downstream = [stack.enter_context(socket.create_server(("127.0.0.1", 0))) for _ in range(2)]
        upstream.settimeout(10)
        downstream.settimeout(10)
        last = launch_worker(7, 3, cfg.n_layers)
        stack.callback(last.stop)
        first = launch_worker(7, 0, 3, next_hop=upstream.getsockname())
        stack.callback(first.stop)
        pool = stack.enter_context(ThreadPoolExecutor(2))
        a = pool.submit(accepted, upstream, forward_agent, client, *downstream.getsockname())
        b = pool.submit(accepted, downstream, serve_agent, server, last.port)
        config = PipelineConfig.for_local_model(cfg, 7, first.port, privacy=Profile.PRIVATE, timeout_s=10)
        with PipelineClient(config) as pipe:
            params = SamplingParams(temperature=0.0)
            sid = bytes(range(16))
            expected = reference_generate(cfg, 7, [1, 2], 3, params, sid)
            assert pipe.generate([1, 2], 3, params, session_id=sid).tokens == expected
        a.result(12)
        b.result(12)


def test_reconnect_cannot_roll_back_revocations(pair):
    client, _, lists = pair
    initial = lists[0]
    lists[0] = lists[1]
    with pytest.raises(P2PError, match="E_UNTRUSTED"):
        client.check(True)
    lists[0] = initial
    with pytest.raises(P2PError, match="E_UNTRUSTED"):
        client.check(True)


@pytest.mark.parametrize("offset", [-3600, 2 * DAY])
def test_revocation_window(pair, offset, monkeypatch):
    client, _, _ = pair
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + offset)
    with pytest.raises(P2PError, match="E_UNTRUSTED"):
        client.check(True)
