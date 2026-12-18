import http.client
import json
import socket
import threading
import time

import pytest
import torch

from p2pinfer.local_api import MODEL_ID, create_server, discard
from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.pipeline_client import PipelineClient


@pytest.fixture(scope="module", params=[False, True], ids=["monolith", "pipeline"])
def server(request):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with create_server("test-key", 0, pipeline=request.param) as srv:
            thread = threading.Thread(target=srv.serve_forever)
            thread.start()
            try:
                yield srv
            finally:
                srv.shutdown()
                thread.join()
    finally:
        torch.set_num_threads(threads)


def call(server, path, body=None, key="test-key"):
    conn = http.client.HTTPConnection(*server.server_address, timeout=10)
    try:
        conn.request("GET" if body is None else "POST", path,
                     body=json.dumps(body) if body is not None else None,
                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, response.getheader("Content-Type"), response.read().decode()
    finally:
        conn.close()


REQUEST = {"model": MODEL_ID, "messages": [{"role": "user", "content": "été"}],
           "max_tokens": 4, "seed": 12}


def test_models_and_auth(server):
    assert server.server_address[0] == "127.0.0.1"
    assert call(server, "/v1/models", key="wrong")[0] == 401
    assert call(server, "/v1/chat/completions", REQUEST, key="wrong")[0] == 401
    assert json.loads(call(server, "/v1/models")[2])["data"][0]["id"] == MODEL_ID


def test_stream_matches_completion_and_releases_kv(server):
    status, _, text = call(server, "/v1/chat/completions", REQUEST)
    assert status == 200
    normal = json.loads(text)
    assert normal["usage"]["completion_tokens"] == 4
    status, mime, body = call(server, "/v1/chat/completions", {**REQUEST, "stream": True})
    assert (status, mime) == (200, "text/event-stream")
    events = [line.removeprefix("data: ") for line in body.splitlines() if line]
    assert events.pop() == "[DONE]"
    chunks = [json.loads(e)["choices"][0] for e in events]
    assert chunks[-1]["finish_reason"] == "length"
    assert chunks[0]["delta"]["role"] == "assistant"
    assert "".join(c["delta"].get("content", "") for c in chunks) == normal["choices"][0]["message"]["content"]
    if server.pipeline is None:
        assert server.engine.health()["sessions"] == 0


@pytest.mark.parametrize("extra,code", [
    ({"n": 2}, "E_UNSUPPORTED"), ({"tools": []}, "E_UNSUPPORTED"),
    ({"logprobs": True}, "E_UNSUPPORTED"), ({"response_format": {}}, "E_UNSUPPORTED"),
    ({"max_tokens": 129}, "E_LIMIT"), ({"logit_bias": {"256": 1}}, "E_MALFORMED"),
    ({"messages": [{"role": "user", "content": "x", "name": "y"}]}, "E_UNSUPPORTED"),
])
def test_refusals_before_stream(server, extra, code):
    status, mime, text = call(server, "/v1/chat/completions", {**REQUEST, "stream": True, **extra})
    assert (status, mime) == (400, "application/json")
    assert json.loads(text)["error"]["code"] == code


@pytest.mark.parametrize("fail_at", [0, 1])
def test_pipeline_peer_error_before_or_after_headers(server, monkeypatch, fail_at):
    if server.pipeline is None:
        pytest.skip("panne du transport inter-workers")
    pump = PipelineClient._pump

    def lose_peer(client, sid, op, index):
        if index == fail_at:
            raise ProtocolError(ErrorCode.E_PEER_LOST, "perte simulée")
        return pump(client, sid, op, index)

    monkeypatch.setattr(PipelineClient, "_pump", lose_peer)
    status, mime, body = call(server, "/v1/chat/completions", {**REQUEST, "stream": True})
    if fail_at == 0:
        assert (status, mime) == (503, "application/json")
        assert json.loads(body)["error"]["code"] == "E_PEER_LOST"
    else:
        assert (status, mime) == (200, "text/event-stream")
        events = [json.loads(line[6:]) for line in body.splitlines() if line]
        assert events[0]["choices"][0]["delta"]["role"] == "assistant"
        assert events[-1]["error"]["code"] == "E_PEER_LOST"


def test_http_disconnect_cancels_pipeline(server, monkeypatch):
    if server.pipeline is None:
        pytest.skip("annulation des deux workers")
    from p2pinfer.local_api import Handler

    first_sent, disconnected, cancelled = (threading.Event() for _ in range(3))
    send_event = Handler.event
    send_cancel = PipelineClient._send_cancel

    def synchronized_event(handler, obj):
        send_event(handler, obj)
        if not first_sent.is_set():
            first_sent.set()
            disconnected.wait(timeout=5)

    def observed_cancel(client, sid):
        send_cancel(client, sid)
        if client.export_state()["next_token_index"] < 64:
            cancelled.set()

    monkeypatch.setattr(Handler, "event", synchronized_event)
    monkeypatch.setattr(PipelineClient, "_send_cancel", observed_cancel)
    conn = http.client.HTTPConnection(*server.server_address, timeout=10)
    try:
        conn.request("POST", "/v1/chat/completions",
                     body=json.dumps({**REQUEST, "stream": True, "max_tokens": 64}),
                     headers={"Authorization": "Bearer test-key", "Content-Type": "application/json"})
        with conn.getresponse() as response:
            assert response.status == 200 and response.readline().startswith(b"data: ")
    finally:
        conn.close()
        disconnected.set()
    assert cancelled.wait(timeout=5)
    assert call(server, "/v1/chat/completions", REQUEST)[0] == 200


@pytest.mark.parametrize("path,key,kind,size,status", [
    ("/v1/chat/completions", "wrong", "application/json", 40_000, 401),
    ("/inconnu", "test-key", "application/json", 40_000, 404),
    ("/v1/chat/completions", "test-key", "text/plain", 40_000, 415),
    ("/v1/chat/completions", "test-key", "application/json", 200_000, 413),
])
def test_refusal_reaches_client_still_sending_body(server, path, key, kind, size, status):
    with socket.create_connection(server.server_address, timeout=10) as sock:
        sock.sendall((f"POST {path} HTTP/1.1\r\nHost: local\r\nAuthorization: Bearer {key}\r\n"
                      f"Content-Type: {kind}\r\nContent-Length: {size}\r\n\r\n").encode())
        time.sleep(0.2)  # le refus est déjà parti quand le corps arrive
        for _ in range(4):
            sock.sendall(b"x" * (size // 4))
            time.sleep(0.02)
        sock.shutdown(socket.SHUT_WR)
        answer = b"".join(iter(lambda: sock.recv(65536), b""))
    assert answer.startswith(f"HTTP/1.0 {status} ".encode())


def test_unread_body_is_bounded_in_time_and_size():
    for seconds, limit in ((0.2, 1 << 20), (30, 1000)):
        left, right = socket.socketpair()
        with left, right:
            right.sendall(b"x" * 4000)  # le client garde ensuite sa connexion ouverte
            start = time.monotonic()
            discard(left, limit, seconds)
            assert time.monotonic() - start < 5
