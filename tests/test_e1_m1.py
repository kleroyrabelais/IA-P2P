"""T-034 : logique du banc E1 sur M1, testée sur CPU sans transformers ni GPU."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from bench.e1_m1_qwen import attribution, component_stats, context_report, measure_run_m1, schedule, verdict
from bench.m1_common import (bandwidth_Bps, bandwidth_floor_ms, cpu_busy_fraction, dump_compact, ids_sha256,
                             process_count, system_cpu_times)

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


def test_attribution_reports_shares_and_explicit_hypothesis():
    # Noyaux 8 ms, plancher 7,5 ms, span 27 ms, ITL 28 ms : GPU inactif dominant (lancement).
    a = attribution(28.0, 27.0, 8.0, 7.5)
    assert a["shares_of_itl"]["host_tail"] == pytest.approx(1 / 28)
    assert a["shares_of_itl"]["gpu_idle_in_step"] == pytest.approx(19 / 28)
    assert a["hypothesis"].startswith("lancement") and "10 points" in a["criterion"]
    # Noyaux et GPU inactif presque à égalité : mixte, noyaux proches du plancher.
    m = attribution(22.3, 21.8, 11.0, 9.3)["hypothesis"]
    assert m.startswith("mixte") and "bande passante" in m and "lancement" in m
    assert attribution(10.0, 9.5, 9.0, 8.6)["hypothesis"] == "noyaux GPU limités par la bande passante mémoire"
    assert attribution(10.0, 9.5, 9.0, 2.0)["hypothesis"] == "noyaux GPU au-dessus du plancher mémoire"
    assert "hôte" in attribution(10.0, 2.0, 1.5, 1.0)["hypothesis"]
    with pytest.raises(ValueError):
        attribution(0.0, 0.0, 0.0, 0.0)


def test_component_stats_drop_raw_series():
    st = component_stats([[1.0, 2.0]] * 30, 1)
    assert "runs_ms" not in st and st["median_ms"] == 1.5


def test_bandwidth_floor_and_cpu_fraction():
    assert bandwidth_floor_ms(15e9, 1.5e12) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        bandwidth_floor_ms(1.0, 0.0)
    assert cpu_busy_fraction((0, 0, 0), (25, 100, 0)) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        cpu_busy_fraction((0, 0, 0), (200, 100, 0))
    t = system_cpu_times()
    if t is not None:
        assert len(t) == 3 and t[0] <= t[1]
    n = process_count()
    assert (isinstance(n, int) and n > 0) or n["status"] == "non évalué"


def test_bandwidth_warms_up_before_timing_and_counts_passes():
    t = [0]
    calls = []

    def clock():
        t[0] += 1_000_000  # 1 ms par lecture
        return t[0]

    bw = bandwidth_Bps(lambda: calls.append(1), 1000, lambda: None, reps=3, clock=clock, passes=1, warmup_s=0.01)
    assert len(calls) > 3 + 5  # préchauffe soutenue avant les mesures
    assert bw == pytest.approx(1000 / 1e-3)
    assert bandwidth_Bps(lambda: None, 1000, lambda: None, reps=1, clock=clock, warmup_s=0) == pytest.approx(2e6)
    with pytest.raises(ValueError):
        bandwidth_Bps(lambda: None, 0, lambda: None)
