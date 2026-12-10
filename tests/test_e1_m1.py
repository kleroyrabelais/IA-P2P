"""T-034 : logique du banc E1 sur M1, testée sur CPU sans transformers ni GPU."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from bench.e1_m1_qwen import context_report, measure_run_m1, schedule, verdict
from bench.m1_common import dump_compact, ids_sha256

ROOT = Path(__file__).resolve().parents[1]


def fake_clock(events):
    t = [0]

    def clock():
        events.append("clock")
        t[0] += 1_000_000  # 1 ms par lecture
        return t[0]
    return clock


def test_measure_run_counts_intervals_and_syncs_before_each_clock_read():
    events, released = [], []
    ttft, itl, toks = measure_run_m1(
        prefill=lambda: events.append("prefill") or 0,
        decode=lambda tok: events.append("decode") or tok + 1,
        sample=lambda logits, i: events.append("sample") or logits,
        sync=lambda: events.append("sync"),
        count=5, release=lambda: released.append(True), clock=fake_clock(events))
    assert len(itl) == 4 and toks == [0, 1, 2, 3, 4] and released == [True]
    assert ttft == 1.0 and itl == [1.0] * 4
    for i, e in enumerate(events):
        if e == "clock":
            assert events[i - 1] == "sync"  # aucune lecture d'horloge sans synchronisation
    assert events.count("decode") == 4


def test_release_runs_even_when_decode_fails():
    released = []

    def boom(tok):
        raise RuntimeError("panne")
    with pytest.raises(RuntimeError):
        measure_run_m1(lambda: 0, boom, lambda x, i: 0, lambda: None, 3, lambda: released.append(1))
    assert released == [1]
    with pytest.raises(ValueError):
        measure_run_m1(lambda: 0, lambda t: 0, lambda x, i: 0, lambda: None, 1)


def test_schedule_covers_each_context_per_repetition_in_shuffled_order():
    plan = schedule([128, 512, 2048], warmup=3, runs=30, seed=42)
    assert len(plan) == 33 * 3
    for rep in range(33):
        row = [ctx for r, ctx, _ in plan if r == rep]
        assert sorted(row) == [128, 512, 2048]
    assert [m for _, _, m in plan].count(True) == 90
    assert all(not m for r, _, m in plan if r < 3)
    assert plan == schedule([128, 512, 2048], 3, 30, 42)
    orders = {tuple(ctx for r, ctx, _ in plan if r == rep) for rep in range(33)}
    assert len(orders) > 1


def report(itl_spread=0.0, hashes=None):
    itl = [[10.0 + itl_spread * (j % 2) for j in range(32)] for _ in range(30)]
    return context_report([50.0] * 30, itl, hashes or ["a"] * 30, 42, 1 << 34, 1 << 20, {}, {})


def test_verdict_requires_stability_and_identical_sequences():
    assert verdict({"128": report()}) == ("réussi", [])
    v, reasons = verdict({"128": report(itl_spread=2.0)})
    assert v == "échoué" and "IQR" in reasons[0]
    v, reasons = verdict({"128": report(hashes=["a"] * 29 + ["b"])})
    assert v == "échoué" and "séquences" in reasons[0]


def test_full_size_report_is_compact_and_has_no_tokens():
    contexts = {str(c): report() for c in (128, 512, 2048)}
    text = dump_compact({"experiment": "E1", "contexts": contexts})
    assert len(text.encode()) < 50_000
    assert "tokens\"" not in text and "prompt_ids" not in text
    assert json.loads(text)["contexts"]["128"]["itl"]["median_ms"] == 10.0


def test_dump_compact_refuses_nan_and_oversize():
    with pytest.raises(ValueError):
        dump_compact({"x": float("nan")})
    with pytest.raises(ValueError):
        dump_compact({"x": "a" * 60_000})


def test_ids_hash_is_stable():
    assert ids_sha256([1, 2, 3]) == ids_sha256([1, 2, 3]) != ids_sha256([1, 2, 4])


def test_importing_the_bench_does_not_import_transformers():
    code = "import sys; import bench.e1_m1_qwen; print('transformers' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}, check=True)
    assert out.stdout.strip() == "False"
