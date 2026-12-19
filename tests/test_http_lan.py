"""T-044 : API HTTP, deux étages CPU et route authentifiée, avec la recette du M1."""
import http.client
import json
import socket
import threading
import time
from contextlib import ExitStack

import pytest
import torch

from bench.t044_http_m1 import KEY, Bench, private_chain, recipe, reference, user
from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.lan import AgentServer
from p2pinfer.local_api import MODEL_ID, create_server, pieces
from p2pinfer.pipeline_client import PipelineClient, PipelineConfig
from p2pinfer.worker import launch_worker


@pytest.fixture
def chain():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ExitStack() as stack:
            tail = launch_worker(42, 3, 6)
            stack.callback(tail.stop)
            server, authority = private_chain(stack, tail, timeout=20.0)
            yield Bench(server, tail, authority, pace=0.005)
    finally:
        torch.set_num_threads(threads)


def test_recipe_on_development_model(chain):
    chat = chain.server.chat
    cases = [user("été", 4), user("bonjour", 24)]
    single = launch_worker(42, 0, 6)
    try:
        with PipelineClient(PipelineConfig.for_local_model(chat.config, 42, single.port)) as client:
            references = [reference(client, chat, body) for body in cases]
    finally:
        single.stop()
    result = recipe(chain, cases, references, user("x", 100), cycles=3)
    assert result["verdict"] == "pass", result["checks"]


def test_unapproved_peer_never_starts_server(chain):
    from dataclasses import replace
    from p2pinfer.local_api import RemoteStage
    route = replace(chain.authority.routes[0], approved=frozenset())
    with pytest.raises(P2PError) as err:
        create_server(KEY, 0, remote=RemoteStage(route, "127.0.0.1", 1))
    assert err.value.code == ErrorCode.E_UNTRUSTED


def test_diagnostics_count_direct_links_and_local_revocation(chain, monkeypatch):
    def connections():
        return chain.server.diagnostics()["connections"]

    assert chain.call(user("x", 2))[0] == 200
    found = connections()
    assert set(found["attempts"]) == {"direct"} and set(found["attempts"]["direct"]) == {"ok"}
    links = found["attempts"]["direct"]["ok"]
    assert links >= 1 and found["ok"]["tcp_ms"]["count"] == found["ok"]["handshake_ms"]["count"] == links
    assert found["fallback"] == "not_attempted"

    def refuse(initiator):
        raise P2PError(ErrorCode.E_UNTRUSTED, "révoqué")

    route = chain.server.remote.route
    object.__setattr__(route, "check", refuse)  # dataclass figée
    try:
        assert chain.refused(user("x", 2), 503, "E_UNTRUSTED")
    finally:
        object.__delattr__(route, "check")
    assert connections()["attempts"] == {"direct": {"ok": links, "local_refused": 1}}
    # Les durées sont écartées : leurs décimales peuvent contenir le port par hasard.
    text = json.dumps(json.loads(json.dumps(chain.server.diagnostics()), parse_float=lambda x: 0))
    assert "127.0.0.1" not in text and str(chain.server.remote.port) not in text


class FakeChat:
    stop = frozenset([9])

    def piece(self, token):
        return {1: "é".encode()[:1], 2: "é".encode()[1:], 3: b"a"}[token]


def test_pieces_stop_and_split_characters():
    assert list(pieces([1, 2, 3, 9, 3], FakeChat(), 10)) == [("", None), ("é", None), ("a", None), ("", "stop")]
    assert list(pieces([3, 1], FakeChat(), 2)) == [("a", None), ("\ufffd", "length")]
    assert list(pieces([1, 9], FakeChat(), 5)) == [("", None), ("\ufffd", "stop")]


def test_stop_token_over_http(monkeypatch):
    with create_server("k", 0) as server:
        server.chat.stop = frozenset([9])
        monkeypatch.setattr(server, "tokens", lambda *a: (t for t in [65, 66, 9, 67]))
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            for stream in (False, True):
                conn = http.client.HTTPConnection(*server.server_address, timeout=10)
                conn.request("POST", "/v1/chat/completions", json.dumps(
                    {"model": MODEL_ID, "messages": [{"role": "user", "content": "x"}], "max_tokens": 8,
                     "stream": stream}), {"Authorization": "Bearer k", "Content-Type": "application/json"})
                body = conn.getresponse().read()
                conn.close()
                if stream:
                    events = [json.loads(x[6:])["choices"][0] for x in body.splitlines() if x and x != b"data: [DONE]"]
                    assert "".join(e["delta"].get("content", "") for e in events) == "AB"
                    assert events[-1]["finish_reason"] == "stop"
                else:
                    answer = json.loads(body)
                    assert answer["choices"][0]["message"]["content"] == "AB"
                    assert answer["choices"][0]["finish_reason"] == "stop"
                    assert answer["usage"]["completion_tokens"] == 3
        finally:
            server.shutdown()
            thread.join()


def test_agent_server_is_bounded_and_closes_active_links():
    entered, seen = threading.Semaphore(0), []

    def hold(sock):
        entered.release()
        seen.append(sock.recv(1))

    agent = AgentServer(socket.create_server(("127.0.0.1", 0)), hold, max_links=2)
    socks = [socket.create_connection(agent.address, timeout=5) for _ in range(2)]
    try:
        assert all(entered.acquire(timeout=5) for _ in range(2))
        extra = socket.create_connection(agent.address, timeout=5)
        socks.append(extra)
        try:
            assert extra.recv(1) == b""
        except ConnectionError:
            pass
        assert agent.outcomes == {"E_NO_CAPACITY": 1}
        start = time.monotonic()
        agent.close()
        assert time.monotonic() - start < 5
        assert not agent._links and not agent._thread.is_alive()
        with pytest.raises(OSError):
            socket.create_connection(agent.address, timeout=2)
    finally:
        agent.close()
        for sock in socks:
            sock.close()


def test_kv_state_reports_without_releasing():
    worker = launch_worker(42, 0, 6, extra_args=("--plan-context", "16"))
    try:
        assert worker.kv_state() == {"sessions": 0, "kv_reserved_bytes": 0, "leases": 0}
        from p2pinfer.model import ModelConfig
        from p2pinfer.sampling import SamplingParams
        with PipelineClient(PipelineConfig.for_local_model(ModelConfig(), 42, worker.port)) as client:
            stream = client.iter_tokens([1, 2], 8, SamplingParams())
            next(stream)
            for _ in range(2):
                state = worker.kv_state()
                assert state["sessions"] == state["leases"] == 1 and state["kv_reserved_bytes"] > 0
            stream.close()
        assert worker.local_stop()["complete"]
        with pytest.raises(P2PError, match="E_PEER_LOST"):
            worker.kv_state()
    finally:
        worker.stop()


def test_slow_unauthenticated_links_free_their_slots(chain, monkeypatch):
    """Un octet envoyé de temps en temps ne prolonge pas la négociation."""
    from p2pinfer import lan
    monkeypatch.setattr(lan, "NEGOTIATION_S", 1.0)
    remote = chain.server.remote
    socks = [socket.create_connection((remote.host, remote.port), timeout=5) for _ in range(4)]
    try:
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            for sock in socks:
                try:
                    sock.send(b"x")
                except OSError:
                    pass  # déjà refusé
            time.sleep(0.2)
        assert chain.call(user("x", 2))[0] == 200
    finally:
        for sock in socks:
            sock.close()


def test_silent_peer_neither_exhausts_agent_nor_blocks_close(chain, monkeypatch):
    from p2pinfer import lan
    from p2pinfer.lan import forward_agent
    monkeypatch.setattr(lan, "NEGOTIATION_S", 1.0)
    agent = chain.server.agent
    with socket.create_server(("127.0.0.1", 0)) as silent:
        agent.relay = lambda s: forward_agent(s, chain.server.remote.route, *silent.getsockname(), 120.0)
        for _ in range(5):
            assert chain.refused(user("x", 2), 503, "E_PEER_LOST")
        assert agent.outcomes["E_NO_CAPACITY"] == 0
        start = time.monotonic()
        agent.close()
        assert time.monotonic() - start < 5 and not agent._links


def test_disconnect_seen_behind_trailing_bytes(chain):
    body = json.dumps({"model": MODEL_ID, **user("x", 100)}).encode()
    chain.started.clear()
    with socket.create_connection(chain.server.server_address, timeout=10) as sock:
        sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + KEY.encode()
                     + b"\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode()
                     + b"\r\n\r\n" + body + b"\r\n")
        assert chain.started.wait(10)
        sock.shutdown(socket.SHUT_WR)
        chain.wait_released()
    assert 0 < chain.produced < 100


def test_forged_reply_is_counted_as_untrusted(chain):
    from p2pinfer.lan import _Channel, forward_agent
    client, peer = chain.authority.routes
    with socket.create_server(("127.0.0.1", 0)) as listener:
        def forge():
            sock, _ = listener.accept()
            with sock:
                _Channel(sock, peer, False)
                sock.sendall(b"\x00\x40" + bytes(64))
                time.sleep(1)

        thread = threading.Thread(target=forge)
        thread.start()
        agent = AgentServer(socket.create_server(("127.0.0.1", 0)),
                            lambda s: forward_agent(s, client, *listener.getsockname(), 10.0))
        try:
            with socket.create_connection(agent.address, timeout=5) as sock:
                try:
                    sock.recv(1)
                except ConnectionError:
                    pass
            thread.join()
        finally:
            agent.close()
        assert agent.outcomes == {"E_UNTRUSTED": 1}


def test_agent_server_filters_addresses():
    agent = AgentServer(socket.create_server(("127.0.0.1", 0)), lambda s: pytest.fail("relais ouvert"),
                        allowed={"192.0.2.1"})
    try:
        with socket.create_connection(agent.address, timeout=5) as sock:
            try:
                assert sock.recv(1) == b""
            except ConnectionError:
                pass
        assert agent.outcomes == {"E_UNTRUSTED": 1}
    finally:
        agent.close()
