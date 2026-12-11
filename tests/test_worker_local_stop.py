"""Arrêt local du worker en quatre étapes et lancement sous quotas OS (T-046, CDC §5.3, §5.5)."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time

import pytest

from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.host_quota import STOP_STEPS, ConfinedProcess, QuotaSpec
from p2pinfer.memory import GIB
from p2pinfer.model import ModelConfig
from p2pinfer.pipeline_client import PipelineClient, PipelineConfig
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import StageWorker, _StageSession, launch_worker

SEED = 7
CFG = ModelConfig()
TIMEOUT = 20.0


def port_closed(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=2).close()
    except OSError:
        return True
    return False


def generate_in_background(wp, n=100):
    """Générations enchaînées en tâche de fond : le worker est en charge pendant l'arrêt."""
    started, result = threading.Event(), {"error": None, "runs": 0}

    def run():
        try:
            with PipelineClient(PipelineConfig.for_local_model(CFG, SEED, wp.port, timeout_s=TIMEOUT)) as c:
                while True:
                    c.generate([1, 2, 3], n, SamplingParams(temperature=0.0),
                               on_token=lambda i, t: started.set())
                    result["runs"] += 1
        except P2PError as e:
            result["error"] = e.code
        finally:
            started.set()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert started.wait(TIMEOUT)
    assert result["error"] is None   # la charge tourne vraiment au moment de l'arrêt
    return t, result


def check_report(report):
    assert [s["step"] for s in report["steps"]] == list(STOP_STEPS)
    assert report["complete"], report
    assert report["kv_reserved_bytes"] == 0
    assert all(s["duration_ms"] >= 0 for s in report["steps"])
    text = json.dumps(report)
    assert "prompt" not in text and "token" not in text


def test_local_stop_under_load_releases_everything():
    wp = launch_worker(SEED, 0, CFG.n_layers)
    try:
        t, result = generate_in_background(wp)
        report = wp.local_stop()
        t.join(TIMEOUT)
        check_report(report)
        assert result["error"] in (ErrorCode.E_PEER_LOST, ErrorCode.E_CANCELLED)
        assert wp.proc.poll() is not None
        assert port_closed(wp.host, wp.port)
    finally:
        wp.stop()


def confined_or_skip(quota):
    try:
        ConfinedProcess(quota).close()
    except P2PError as e:
        pytest.skip(f"confinement indisponible ici ({e.code.value})")


def test_launch_worker_under_quota_and_local_stop():
    quota = QuotaSpec(cpu_percent=50, ram_bytes=2 * GIB)
    confined_or_skip(quota)
    wp = launch_worker(SEED, 0, CFG.n_layers, quota=quota)
    try:
        assert wp.container is not None
        assert wp.container.stats().active_processes >= 1
        t, _ = generate_in_background(wp)
        report = wp.local_stop()
        t.join(TIMEOUT)
        check_report(report)
        assert report["container_active_processes"] == 0   # aucun processus orphelin
        assert port_closed(wp.host, wp.port)
    finally:
        wp.stop()


def test_launch_worker_refuses_vram_quota_and_bad_type():
    with pytest.raises(P2PError) as e:
        launch_worker(SEED, 0, CFG.n_layers, quota=QuotaSpec(vram_bytes=GIB))
    assert e.value.code is ErrorCode.E_UNSUPPORTED
    with pytest.raises(P2PError) as e:
        launch_worker(SEED, 0, CFG.n_layers, quota={"cpu_percent": 10})
    assert e.value.code is ErrorCode.E_MALFORMED


def test_unknown_stdin_command_is_refused_explicitly():
    wp = launch_worker(SEED, 0, CFG.n_layers)
    try:
        wp.proc.stdin.write(b"reboot\n")
        wp.proc.stdin.flush()
        msg = json.loads(wp.proc.stdout.readline())
        assert msg == {"event": "error", "code": "E_MALFORMED", "message": "commande inconnue"}
        assert wp.proc.poll() is None
    finally:
        wp.stop()


def test_in_process_drain_closes_admissions():
    w = StageWorker(CFG, SEED, 0, CFG.n_layers)
    host, port = w.bind()
    server = threading.Thread(target=w.serve_forever, daemon=True)
    server.start()
    report = w.drain(timeout_s=5)
    assert report["complete"] and [s["step"] for s in report["steps"]] == list(STOP_STEPS[:3])
    assert report["sessions"] == 0 and report["kv_reserved_bytes"] == 0
    server.join(5)
    assert not server.is_alive()
    assert port_closed(host, port)
    with pytest.raises(P2PError) as e:
        w.reserve_session(_StageSession.__new__(_StageSession))
    assert e.value.code is ErrorCode.E_NO_CAPACITY


class _QwenLikeEngine:
    """Interface de QwenM1Engine (T-037) : kv_reserve, cancel, kv_release, forward ; pas de telemetry_report."""

    def __init__(self):
        self._sessions, self._lock = {}, threading.RLock()

    def kv_reserve(self, session_id, max_context):
        with self._lock:
            self._sessions[session_id] = type("S", (), {"nbytes": 4096 * max_context})()

    def cancel(self, session_id):
        pass

    def kv_release(self, session_id):
        with self._lock:
            if self._sessions.pop(session_id, None) is None:
                raise P2PError(ErrorCode.E_INVALID_STATE, "session inconnue")

    def forward(self, session_id, boundary, positions, phase):
        raise AssertionError("pas de calcul pendant le drain")


def _bound_worker(engine):
    w = StageWorker(CFG, SEED, 0, CFG.n_layers)
    w.engine = engine
    w.bind()
    server = threading.Thread(target=w.serve_forever, daemon=True)
    server.start()
    return w, server


def test_drain_with_qwen_m1_engine_interface_releases_kv():
    eng = _QwenLikeEngine()
    eng.kv_reserve("a", 8)
    eng.kv_reserve("b", 16)
    w, server = _bound_worker(eng)
    report = w.drain(timeout_s=5)
    assert report["complete"], report
    assert report["sessions"] == 0 and report["kv_reserved_bytes"] == 0
    assert not eng._sessions
    server.join(5)
    assert not server.is_alive()


def test_drain_reports_failure_instead_of_raising():
    class Opaque:  # ni telemetry_report ni table de sessions : état KV illisible
        _sessions = None

    w, server = _bound_worker(Opaque())
    report = w.drain(timeout_s=5)   # ne lève pas : rapport « drained » en échec, avec codes
    assert report["complete"] is False
    rel = [s for s in report["steps"] if s["step"] == "release_allocations"][0]
    assert not rel["ok"] and rel["error"]
    assert report["kv_reserved_bytes"] is None and report["kv_state_error"] == "E_UNSUPPORTED"
    server.join(5)
