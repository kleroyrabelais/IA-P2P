"""Quota VRAM branché au worker CUDA (T-046, CDC §5.5) : validation et câblage, sans GPU.

Les essais réels (poids M1, RTX) sont dans ``tests/test_vram_arena_gpu.py`` (P2P_GPU_TESTS=1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from p2pinfer import host_quota, qwen_m1 as q
from p2pinfer import worker as wk
from p2pinfer.errors import AdmissionError, EngineError, ErrorCode, P2PError
from p2pinfer.host_quota import CUDA_CONTEXT_MARGIN_BYTES, QuotaSpec, VramSample, check_ram_covers_vram
from p2pinfer.memory import GIB, MIB, display_reserve, usable_vram
from p2pinfer.vram_arena import (M1_WORKER_HOST_RAM_BYTES, VramArena, m1_kv_bytes, m1_stage_weight_bytes)

TOTAL = 32 * GIB


class FakeProbe:
    def __init__(self, free=TOTAL, own=0):
        self.free, self.own = free, own

    def __call__(self):
        return VramSample(TOTAL, self.free, self.own)


def make_arena(vram=8 * GIB, weights=4 * GIB, loaded=None, probe=None, **kw):
    calls = {"cap": [], "pressure": 0}

    def cap(n):
        calls["cap"].append(n)
        return n / TOTAL

    def on_pressure():
        calls["pressure"] += 1

    arena = VramArena(vram, total_bytes=TOTAL, weights_bytes=weights, probe=probe or FakeProbe(),
                      allocator_cap=cap, reserved_bytes=lambda: weights if loaded is None else loaded,
                      on_pressure=on_pressure, period_s=60, **kw)
    return arena, calls


class FakeEngine:
    def __init__(self):
        self._sessions, self._lock = {}, __import__("threading").RLock()
        self.fail = False

    def kv_reserve(self, sid, ctx):
        if self.fail:
            raise EngineError(ErrorCode.E_NO_CAPACITY, "VRAM insuffisante pour le KV M1")
        self._sessions[sid] = SimpleNamespace(nbytes=ctx)

    def kv_release(self, sid):
        if self._sessions.pop(sid, None) is None:
            raise EngineError(ErrorCode.E_INVALID_STATE, "session inconnue")

    def numerical_class(self):
        return "fake"


def code(e):
    return e.value.code


# --- tailles M1 ----------------------------------------------------------------------------------

def test_m1_weight_estimate_matches_published_shards():
    total = m1_stage_weight_bytes(0, 28)
    shards = sum(size for size, _ in q.SHARDS)
    assert 0 <= shards - total < MIB          # en-têtes safetensors seulement
    assert m1_stage_weight_bytes(0, 14) + m1_stage_weight_bytes(14, 28) == total
    head = q.QwenM1Config().vocab_size * q.QwenM1Config().d_model * 2
    assert m1_stage_weight_bytes(0, 1) - m1_stage_weight_bytes(1, 2) == head
    with pytest.raises(P2PError):
        m1_stage_weight_bytes(3, 3)
    with pytest.raises(P2PError):
        m1_stage_weight_bytes(0, 29)


def test_m1_kv_size_matches_engine_formula():
    assert m1_kv_bytes(28, 4096) == 28 * 4096 * 4 * 128 * 2 * 2
    for bad in (0, 4097, True, 1.0):
        with pytest.raises(EngineError) as e:
            m1_kv_bytes(2, bad)
        assert code(e) is ErrorCode.E_LIMIT


# --- validation avant chargement -----------------------------------------------------------------

def test_arena_beyond_usable_vram_is_refused_before_any_cuda_call():
    with pytest.raises(AdmissionError) as e:
        make_arena(vram=usable_vram(TOTAL) + 1)
    assert code(e) is ErrorCode.E_NO_CAPACITY
    make_arena(vram=usable_vram(TOTAL))


def test_arena_smaller_than_weights_is_refused_before_loading():
    with pytest.raises(AdmissionError) as e:
        make_arena(vram=4 * GIB, weights=4 * GIB + 1)
    assert code(e) is ErrorCode.E_NO_CAPACITY


@pytest.mark.parametrize("vram,expected", [(True, ErrorCode.E_MALFORMED), (1.5, ErrorCode.E_MALFORMED),
                                           (0, ErrorCode.E_LIMIT), (-1, ErrorCode.E_LIMIT)])
def test_arena_rejects_bad_quota(vram, expected):
    with pytest.raises(AdmissionError) as e:
        make_arena(vram=vram, weights=0)
    assert code(e) is expected


def test_allocator_cap_applied_once_and_before_binding():
    arena, calls = make_arena()
    with pytest.raises(AdmissionError) as e:
        arena.bind(FakeEngine(), lambda c: c)
    assert code(e) is ErrorCode.E_INVALID_STATE    # poids chargés sans borne : refus
    assert arena.apply() == 8 * GIB / TOTAL and calls["cap"] == [8 * GIB]
    with pytest.raises(AdmissionError):
        arena.apply()


def test_reserved_beyond_arena_is_an_explicit_internal_error():
    arena, _ = make_arena(loaded=8 * GIB + 1)
    arena.apply()
    with pytest.raises(AdmissionError) as e:
        arena.bind(FakeEngine(), lambda c: c)
    assert code(e) is ErrorCode.E_INTERNAL


# --- admission KV ---------------------------------------------------------------------------------

@pytest.fixture
def bound():
    arena, calls = make_arena(vram=8 * GIB, weights=4 * GIB, loaded=5 * GIB)
    arena.apply()
    engine = FakeEngine()
    wrapped = arena.bind(engine, lambda ctx: ctx * MIB)   # 1 Mio de KV par position (fictif)
    yield arena, engine, wrapped, calls
    arena.stop()


def test_kv_capacity_is_arena_minus_loaded(bound):
    arena, _, _, _ = bound
    assert arena.kv_capacity_bytes == 3 * GIB
    r = arena.report()
    assert r["loaded_bytes"] == 5 * GIB and r["kv_capacity_bytes"] == 3 * GIB and r["pressure"] is False
    assert r["display_reserve_bytes"] == display_reserve(TOTAL)
    json.dumps(r)


def test_kv_reservation_beyond_arena_refused_before_allocation(bound):
    arena, engine, w, _ = bound
    w.kv_reserve("a", 2048)                       # 2 Gio
    with pytest.raises(AdmissionError) as e:
        w.kv_reserve("b", 2048)                   # 2 Gio de plus : dépasserait l'arène
    assert code(e) is ErrorCode.E_NO_CAPACITY
    assert "b" not in engine._sessions            # rien alloué
    w.kv_reserve("c", 1024)                       # tient exactement
    assert arena.guard.budget.used() == 3 * GIB
    w.kv_release("a")
    w.kv_reserve("b", 2048)
    assert arena.report()["kv_leased_bytes"] == 3 * GIB


def test_engine_failure_returns_the_lease(bound):
    arena, engine, w, _ = bound
    engine.fail = True
    with pytest.raises(EngineError):
        w.kv_reserve("a", 16)
    assert arena.guard.budget.used() == 0
    engine.fail = False
    w.kv_reserve("a", 16)


def test_release_of_unknown_session_keeps_engine_error(bound):
    arena, _, w, _ = bound
    with pytest.raises(EngineError) as e:
        w.kv_release("nope")
    assert code(e) is ErrorCode.E_INVALID_STATE


def test_duplicate_session_refused_without_second_allocation(bound):
    _, engine, w, _ = bound
    w.kv_reserve("a", 16)
    with pytest.raises(AdmissionError) as e:
        w.kv_reserve("a", 16)
    assert code(e) is ErrorCode.E_INVALID_STATE
    assert len(engine._sessions) == 1


def test_wrapper_delegates_and_kv_state_is_readable(bound):
    _, engine, w, _ = bound
    w.kv_reserve("a", 16)
    assert w.numerical_class() == "fake" and w._sessions is engine._sessions
    assert wk._engine_kv_state(w) == (1, 16)


def test_external_pressure_suspends_admissions_and_empties_cache():
    probe = FakeProbe(free=TOTAL - 5 * GIB, own=5 * GIB)
    arena, calls = make_arena(loaded=5 * GIB, probe=probe)
    arena.apply()
    w = arena.bind(FakeEngine(), lambda ctx: ctx)
    try:
        probe.free -= display_reserve(TOTAL) + GIB          # autre processus au-delà de la réserve
        assert arena.guard.check().pressure and calls["pressure"] == 1
        with pytest.raises(AdmissionError) as e:
            w.kv_reserve("a", 16)
        assert code(e) is ErrorCode.E_NO_CAPACITY
        probe.free = TOTAL - 5 * GIB
        assert not arena.guard.check().pressure
        w.kv_reserve("a", 16)
    finally:
        arena.stop()


def test_own_cuda_context_is_not_counted_as_external():
    reserve = display_reserve(TOTAL)
    ctx = 600 * MIB
    # Externe réel juste sous la réserve, plus le contexte du worker : pas de pression.
    probe = FakeProbe(free=TOTAL - 5 * GIB - ctx - (reserve - MIB), own=5 * GIB)
    arena, _ = make_arena(loaded=5 * GIB, probe=probe, context_bytes=ctx, context_source="test")
    arena.apply()
    arena.bind(FakeEngine(), lambda c: c)
    try:
        assert not arena.guard.state.pressure
        assert arena.report()["context_bytes"] == ctx
    finally:
        arena.stop()
    strict, _ = make_arena(loaded=5 * GIB, probe=probe)        # contexte non mesuré : plus strict
    strict.apply()
    strict.bind(FakeEngine(), lambda c: c)
    try:
        assert strict.guard.state.pressure
    finally:
        strict.stop()


# --- cohérence RAM / VRAM sous Windows ------------------------------------------------------------

def test_windows_ram_must_cover_host_ram_vram_and_context():
    host, vram = 4 * GIB, 16 * GIB
    need = host + vram + CUDA_CONTEXT_MARGIN_BYTES
    assert check_ram_covers_vram(QuotaSpec(ram_bytes=need, vram_bytes=vram), host, "windows") == need
    with pytest.raises(AdmissionError) as e:
        check_ram_covers_vram(QuotaSpec(ram_bytes=need - 1, vram_bytes=vram), host, "windows")
    assert code(e) is ErrorCode.E_LIMIT
    # Linux : VRAM non imputée à memory.max ; sans RAM ou sans VRAM plafonnée : règle sans objet.
    assert check_ram_covers_vram(QuotaSpec(ram_bytes=GIB, vram_bytes=vram), host, "linux") is None
    assert check_ram_covers_vram(QuotaSpec(vram_bytes=vram), host, "windows") is None
    assert check_ram_covers_vram(QuotaSpec(ram_bytes=GIB), host, "windows") is None
    with pytest.raises(AdmissionError):
        check_ram_covers_vram(QuotaSpec(vram_bytes=vram), -1, "windows")


# --- câblage de launch_worker et du worker --------------------------------------------------------

class Spawned(Exception):
    pass


def capture_spawn(monkeypatch):
    seen = {}

    def popen(args, **kw):
        seen["args"] = list(args)
        raise Spawned

    monkeypatch.setattr(wk.subprocess, "Popen", popen)
    return seen


def test_launch_worker_cpu_still_refuses_vram(monkeypatch):
    seen = capture_spawn(monkeypatch)
    with pytest.raises(P2PError) as e:
        wk.launch_worker(7, 0, 4, quota=QuotaSpec(vram_bytes=GIB))
    assert code(e) is ErrorCode.E_UNSUPPORTED and not seen


def test_launch_worker_passes_vram_arena_to_cuda_worker(monkeypatch):
    seen = capture_spawn(monkeypatch)
    with pytest.raises(Spawned):
        wk.launch_worker(0, 0, 28, extra_args=["--qwen-m1", "unused"], quota=QuotaSpec(vram_bytes=17 * GIB))
    i = seen["args"].index("--vram-bytes")
    assert seen["args"][i + 1] == str(17 * GIB)


def test_launch_worker_refuses_incoherent_windows_ram_before_spawning(monkeypatch):
    seen = capture_spawn(monkeypatch)
    monkeypatch.setattr(host_quota, "current_platform", lambda: "windows")
    vram = 17 * GIB
    low = QuotaSpec(ram_bytes=M1_WORKER_HOST_RAM_BYTES + vram + CUDA_CONTEXT_MARGIN_BYTES - 1, vram_bytes=vram)
    with pytest.raises(P2PError) as e:
        wk.launch_worker(0, 0, 28, extra_args=["--qwen-m1", "unused"], quota=low)
    assert code(e) is ErrorCode.E_LIMIT and not seen


def test_cpu_stage_worker_refuses_vram_before_loading(monkeypatch):
    monkeypatch.setattr(wk, "init_state_dict", lambda *a: pytest.fail("chargement interdit"))
    with pytest.raises(P2PError) as e:
        wk.StageWorker(wk.ModelConfig(), 7, 0, 4, vram_bytes=GIB)
    assert code(e) is ErrorCode.E_UNSUPPORTED


def test_cpu_worker_cli_reports_vram_refusal(capsys):
    assert wk.main(["--seed", "7", "--start", "0", "--end", "4", "--vram-bytes", str(GIB),
                    "--no-stdin-watch"]) == 2
    msg = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert msg["event"] == "error" and msg["code"] == "E_UNSUPPORTED"


def test_qwen_stage_worker_applies_arena_before_weights_and_leases_kv(monkeypatch):
    pytest.importorskip("transformers")
    order = []
    arena, calls = make_arena(vram=8 * GIB, weights=GIB, loaded=GIB)
    real_cap = arena.allocator_cap
    arena.allocator_cap = lambda n: (order.append("cap"), real_cap(n))[1]

    def fake_arena(vram_bytes, start, end):
        assert (vram_bytes, start, end) == (8 * GIB, 26, 28)
        arena.apply()
        return arena

    def fake_load(*a):
        order.append("weights")
        return SimpleNamespace(model=None, lm_head=None)

    original_cache = q._cache
    monkeypatch.setattr(q, "_cache", lambda n, c, d: original_cache(n, c, "cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(q, "numerical_class", lambda: "fake-m1")
    monkeypatch.setattr(q, "load_stage", fake_load)
    monkeypatch.setattr(wk, "_m1_arena", fake_arena)
    w = wk.StageWorker(q.QwenM1Config(), 0, 26, 28, qwen_folder="unused", vram_bytes=8 * GIB,
                       kv_budget_bytes=64 * GIB)
    try:
        assert order == ["cap", "weights"]
        assert w.vram is arena and arena.kv_capacity_bytes == 7 * GIB
        s = wk._StageSession("c1-00", None, 4096)
        w.reserve_session(s)
        assert arena.guard.budget.used() == m1_kv_bytes(2, 4096)
        w.engine.kv_release(s.key)
        assert arena.guard.budget.used() == 0
    finally:
        arena.stop()



def test_launch_worker_passes_vram_arena_to_signed_partitions_worker(monkeypatch):
    seen = capture_spawn(monkeypatch)
    with pytest.raises(Spawned):
        wk.launch_worker(0, 0, 28, extra_args=["--qwen-partitions", "unused", "--manifest", "m.json",
                                               "--trusted-keys", "k.json"],
                         quota=QuotaSpec(vram_bytes=17 * GIB))
    i = seen["args"].index("--vram-bytes")
    assert seen["args"][i + 1] == str(17 * GIB)


def test_signed_partitions_worker_refuses_missing_keys_before_arena(monkeypatch):
    monkeypatch.setattr(wk, "_m1_arena", lambda *a: pytest.fail("arène avant validation"))
    with pytest.raises(P2PError) as e:
        wk.StageWorker(q.QwenM1Config(), 0, 26, 28, qwen_partitions="unused", vram_bytes=8 * GIB)
    assert code(e) is ErrorCode.E_UNTRUSTED


def test_signed_partitions_worker_applies_arena_before_weights_and_leases_kv(monkeypatch):
    pytest.importorskip("transformers")
    import p2pinfer.qwen_signed as qs
    order = []
    arena, calls = make_arena(vram=8 * GIB, weights=GIB, loaded=GIB)
    real_cap = arena.allocator_cap
    arena.allocator_cap = lambda n: (order.append("cap"), real_cap(n))[1]

    def fake_arena(vram_bytes, start, end):
        assert (vram_bytes, start, end) == (8 * GIB, 26, 28)
        arena.apply()
        return arena

    def fake_signed_load(folder, start, end, manifest, keys, revoked):
        order.append("weights")
        assert (manifest, keys) == ("manifeste", {"k": b"x"})
        return SimpleNamespace(model=None, lm_head=None), "fp-signe"

    original_cache = q._cache
    monkeypatch.setattr(q, "_cache", lambda n, c, d: original_cache(n, c, "cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(q, "numerical_class", lambda: "fake-m1")
    monkeypatch.setattr(qs, "load_stage", fake_signed_load)
    monkeypatch.setattr(wk, "_m1_arena", fake_arena)
    w = wk.StageWorker(q.QwenM1Config(), 0, 26, 28, qwen_partitions="unused", manifest="manifeste",
                       trusted_keys={"k": b"x"}, vram_bytes=8 * GIB, kv_budget_bytes=64 * GIB)
    try:
        assert order == ["cap", "weights"] and w.fingerprint == "fp-signe"
        assert w.vram is arena and arena.kv_capacity_bytes == 7 * GIB
        s = wk._StageSession("c1-00", None, 4096)
        w.reserve_session(s)
        assert arena.guard.budget.used() == m1_kv_bytes(2, 4096)
        w.engine.kv_release(s.key)
        assert arena.guard.budget.used() == 0
    finally:
        arena.stop()

# --- résultat publié ------------------------------------------------------------------------------

def test_published_worker_vram_results_are_compact_and_pass():
    from pathlib import Path
    files = sorted((Path(__file__).resolve().parents[1] / "bench" / "results").glob("t046_vram_worker_*.json"))
    if not files:  # la recette de référence est t046_quotas_windows11_rtx5090.json (test_t046_report)
        pytest.skip("aucun rapport du banc autonome publié")
    for f in files:
        raw = f.read_bytes()
        assert len(raw) < 50_000
        d = json.loads(raw)
        assert d["task"] == "T-046" and d["pass"] is True
        assert d["git_commit"] and not d["git_commit"].endswith("-dirty")   # code commité mesuré
        assert d["bounded_arena"]["repeats"] >= 10 and d["external_pressure"]["repeats"] >= 10
        assert d["external_pressure"]["refusal_latency_s"]["max"] <= d["thresholds"]["detect_max_s"]
        text = raw.decode("utf-8").lower()
        assert "prompt" not in text and "logit" not in text


def test_compute_pids_parses_nvidia_smi_table():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    import t046_vram_worker as vw
    table = ("|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |\n"
             "|    0   N/A  N/A            2528    C+G   C:\\Windows\\explorer.exe               N/A      |\n"
             "|    0   N/A  N/A           41234      C   ...\\python.exe                         N/A      |\n"
             "|    0   N/A  N/A            5116      G   ...WindowsTerminal.exe                 N/A      |\n")
    assert vw.compute_pids(table) == [41234]
    assert vw.compute_pids(table.replace("      C   ", "    C+G   ")) == []
