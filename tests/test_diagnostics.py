"""T-086 : indicateurs, alertes et absence de contenu dans l'export et les sorties (§15.4)."""
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

from p2pinfer.diagnostics import ALERTS, Metrics, Thresholds, check_export
from p2pinfer.local_api import MODEL_ID, create_server

KEY, CANARY = "cle-secrete-7f3a", "canari-4be1"


def test_only_known_numbers_are_recorded():
    m = Metrics()
    with pytest.raises(ValueError):
        m.outcome(CANARY)
    with pytest.raises(ValueError):
        m.observe(CANARY, 1.0)
    for value in ("1", True, float("nan"), float("inf"), -1, None):
        with pytest.raises(ValueError):
            m.observe("itl_ms", value)


@pytest.mark.parametrize("change", [
    {"prompt": "x"}, {"outcomes": {CANARY: 1}}, {"outcomes": {"ok": CANARY}}, {"gauges": {"hote": 1}},
    {"alerts": [CANARY]}, {"not_measured": [CANARY]}, {"series": {"itl_ms": {"p50": CANARY}}}, {"schema": 1},
    {"thresholds": {"recent_requests": CANARY}}, {"uptime_s": CANARY}])
def test_export_schema_is_closed(change):
    with pytest.raises(ValueError):
        check_export({**Metrics().export(), **change})


@pytest.mark.parametrize("change", [
    {"hote": CANARY}, {"attempts": {CANARY: {"ok": 1}}}, {"attempts": {"direct": {CANARY: 1}}},
    {"attempts": {"direct": {"ok": CANARY}}}, {"attempts": {"relay": {"ok": 1}}}, {"attempts": CANARY},
    {"ok": {"tcp_ms": {"p50": CANARY}}}, {"failed": {CANARY: {"tcp_ms": {"p50": 1}}}},
    {"failed": {"ok": {}}}, {"failed": {"other": {CANARY: {"p50": 1}}}}, {"failed": CANARY}, {"fallback": "tcp_timeout"}])
def test_connection_schema_is_closed(change):
    export = Metrics().export()
    with pytest.raises(ValueError):
        check_export({**export, "connections": {**export["connections"], **change}})


def test_connections_keep_failures_out_of_latency():
    m = Metrics()
    for args in ((CANARY, "ok", 1, 1), ("relay", "ok", 1, 1), ("direct", CANARY), ("direct", "ok", 1, None),
                 ("direct", "tcp_timeout", "1"), ("direct", "tcp_timeout", float("nan")),
                 ("direct", "tcp_timeout", True), ("direct", "tcp_timeout", -1)):
        with pytest.raises(ValueError):
            m.connection(*args)
    assert m.export()["connections"] == {"attempts": {}, "ok": {}, "failed": {}, "fallback": "not_attempted"}
    for tcp in (1, 2, 3):
        m.connection("direct", "ok", tcp, 10)
    m.connection("direct", "tcp_timeout", 5000)
    m.connection("direct", "local_refused")
    export = m.export()
    found = export["connections"]
    assert found["attempts"] == {"direct": {"ok": 3, "tcp_timeout": 1, "local_refused": 1}}
    assert found["ok"]["tcp_ms"] == {"count": 3, "p50": 2, "p95": 3, "max": 3}
    assert found["failed"] == {"tcp_timeout": {"tcp_ms": {"count": 1, "p50": 5000, "p95": 5000, "max": 5000}}}
    assert "network_path" in export["not_measured"]  # aucun sélecteur de chemin avant T-070


def test_tcp_opened_before_a_noise_failure_does_not_hide_a_timeout():
    m = Metrics(window=4)
    for _ in range(20):
        m.connection("direct", "handshake_closed", 0.5, 2)
    m.connection("direct", "tcp_timeout", 5000)
    found = m.export()["connections"]
    assert found["failed"]["tcp_timeout"] == {"tcp_ms": {"count": 1, "p50": 5000, "p95": 5000, "max": 5000}}
    assert found["failed"]["handshake_closed"]["tcp_ms"] == {"count": 4, "p50": 0.5, "p95": 0.5, "max": 0.5}
    assert found["attempts"]["direct"]["handshake_closed"] == 20  # la fenêtre ne borne pas le total


def alerts(outcomes=(), itl=(), ttft=(), gauges=None):
    m = Metrics(Thresholds(min_samples=4))
    for x in outcomes:
        m.outcome(x)
    for name, values in (("itl_ms", itl), ("ttft_ms", ttft)):
        for v in values:
            m.observe(name, v)
    return m.export(gauges)["alerts"]


def test_each_alert_has_a_trigger_and_silence_otherwise():
    assert alerts(["ok"] * 20, [10] * 50, [100]) == []
    assert alerts(["E_LIMIT", "client_gone", "unauthorized", "E_MALFORMED", "E_UNSUPPORTED"] * 4) == []
    cases = {
        "node_unavailable": alerts(["E_PEER_LOST"]), "capacity_refused": alerts(["E_NO_CAPACITY"]),
        "peer_refused": alerts(["E_UNTRUSTED"]), "repeated_errors": alerts(["E_INTERNAL"] * 5),
        "itl_over_budget": alerts(itl=[300] * 4), "ttft_over_budget": alerts(ttft=[9000]),
        "itl_degraded": alerts(itl=[10, 10, 20, 20]), "kv_not_released": alerts(gauges={"kv_sessions": 1}),
    }
    assert set(cases) == set(ALERTS)
    for name, found in cases.items():
        assert found == [name]
    assert alerts(gauges={"stages_expected": 2, "stages_reachable": 1}) == ["node_unavailable"]
    assert alerts(["E_PEER_LOST"] + ["ok"] * 20) == []  # sortie de la fenêtre récente


def test_latency_alerts_follow_recent_requests():
    m = Metrics()

    def requests(n, ttft, itl):
        for _ in range(n):
            m.observe("ttft_ms", ttft)
            for _ in range(30):
                m.observe("itl_ms", itl)

    requests(1000, 100, 20)
    requests(20, 60_000, 300)
    assert m.export()["alerts"] == ["itl_over_budget", "ttft_over_budget"]
    requests(20, 100, 20)
    assert m.export()["alerts"] == []


def test_refused_requests_do_not_hide_a_peer_alert():
    m = Metrics()
    m.outcome("E_UNTRUSTED")
    for label in ("unauthorized", "E_MALFORMED", "E_LIMIT", "E_UNSUPPORTED") * 10:
        m.outcome(label)
    assert m.export()["alerts"] == ["peer_refused"] and m.export()["outcomes"]["unauthorized"] == 10


def test_single_process_kv_is_reported():
    with create_server(KEY, 0) as server:
        assert server.diagnostics()["gauges"]["kv_sessions"] == 0
        server.engine.kv_reserve("fuite", 8)
        export = server.diagnostics()
    assert export["alerts"] == ["kv_not_released"] and export["gauges"]["kv_reserved_bytes"] > 0


def test_reader_pace_is_not_counted_as_latency():
    m = Metrics()
    for _ in m.timed(iter([1, 2, 3])):
        time.sleep(0.05)
    assert m.export()["series"]["itl_ms"]["max"] < 40


def request(port, body, path="/v1/chat/completions", key=KEY, raw=None):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=30)) as conn:
        data = raw if raw is not None else None if body is None else json.dumps(body)
        conn.request("GET" if data is None else "POST", path, data,
                     {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, response.read()


@pytest.fixture
def process(tmp_path):
    """Serveur réel dans son processus : ses sorties et celles de ses workers sont relevées."""
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    src = str(Path(__file__).resolve().parents[1] / "src")
    log = tmp_path / "sorties.txt"
    with log.open("wb") as out:
        proc = subprocess.Popen([sys.executable, "-m", "p2pinfer.local_api", "--pipeline", "--port", str(port)],
                                stdout=out, stderr=out, cwd=tmp_path,
                                env={**os.environ, "P2PINFER_API_KEY": KEY, "PYTHONPATH": src})
        try:
            deadline = time.monotonic() + 90
            while True:
                try:
                    if request(port, None, path="/v1/models")[0] == 200:
                        break
                except OSError:
                    if time.monotonic() > deadline or proc.poll() is not None:
                        raise
                    time.sleep(0.1)
            yield port, proc, log
        finally:
            proc.kill()
            proc.wait(10)


def test_no_content_in_export_or_process_output(process):
    port, proc, log = process
    body = {"model": MODEL_ID, "messages": [{"role": "user", "content": CANARY}], "max_tokens": 4}
    assert request(port, body)[0] == 200
    assert request(port, {**body, "stream": True})[0] == 200
    assert request(port, {**body, CANARY: 1})[0] == 400
    assert request(port, {**body, "model": CANARY})[0] == 400
    assert request(port, {**body, "max_tokens": 10**6})[0] == 400
    assert request(port, None, raw='{"' + CANARY)[0] == 400
    assert request(port, body, key=CANARY)[0] == 401
    assert request(port, None, path="/" + CANARY)[0] == 404
    assert request(port, None, path="/p2pinfer/diagnostics", key=CANARY)[0] == 401
    data = json.dumps({**body, "stream": True, "max_tokens": 80}).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer " + KEY.encode()
                     + b"\r\nContent-Type: application/json\r\nContent-Length: " + str(len(data)).encode()
                     + b"\r\n\r\n" + data)
        assert sock.recv(64)  # le lecteur part au milieu du flux
    status, raw = request(port, None, path="/p2pinfer/diagnostics")
    export = check_export(json.loads(raw))
    assert status == 200
    assert export["outcomes"] == {"ok": 2, "E_UNSUPPORTED": 3, "E_LIMIT": 1, "E_MALFORMED": 1,
                                  "unauthorized": 2, "client_gone": 1}
    assert export["alerts"] == [] and export["gauges"]["stages_reachable"] == 2
    assert export["gauges"]["kv_sessions"] == export["gauges"]["kv_reserved_bytes"] == 0
    assert export["series"]["completion_tokens"]["count"] == 2
    proc.kill()
    proc.wait(10)
    for text in (raw, log.read_bytes()):
        assert CANARY.encode() not in text and KEY.encode() not in text and b"127.0.0.1" not in text


def test_internal_error_is_silent_and_lost_stage_is_reported(capfd):
    with create_server(KEY, 0, pipeline=True) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        port, original = server.server_address[1], server.tokens
        body = {"model": MODEL_ID, "messages": [{"role": "user", "content": "x"}], "max_tokens": 2}
        try:
            def broken(*args):
                raise RuntimeError(CANARY)
                yield

            server.tokens = broken
            with pytest.raises(http.client.RemoteDisconnected):
                request(port, body)
            server.tokens = original
            server.workers[-1].stop()
            assert request(port, body)[0] == 503
            export = json.loads(request(port, None, path="/p2pinfer/diagnostics")[1])
            assert export["outcomes"] == {"E_INTERNAL": 1, "E_PEER_LOST": 1}
            assert export["alerts"] == ["node_unavailable"]
            assert (export["gauges"]["stages_expected"], export["gauges"]["stages_reachable"]) == (2, 1)
        finally:
            server.shutdown()
            thread.join()
    written = capfd.readouterr()
    assert "RuntimeError" in written.err and CANARY not in written.err + written.out
