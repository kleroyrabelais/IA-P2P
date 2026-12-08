import http.client
import json
import threading

import pytest
import torch

from p2pinfer.local_api import MODEL_ID, create_server


@pytest.fixture(scope="module")
def server():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with create_server("test-key", 0) as srv:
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
