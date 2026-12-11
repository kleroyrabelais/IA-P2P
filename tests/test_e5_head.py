"""T-041 : logique du banc E5 (options de tête A à D), testée sur CPU sans GPU ni transformers."""

import pytest
import torch

from bench.e5_head_options import (default_check, measure, option_bytes, return_frames, rms_norm, summarize,
                                   topk_select, total_costs, transfer_table, verdict_ratio)
from bench.m1_common import dump_compact
from p2pinfer.memory import head_return_bytes

V, D = 152064, 3584


def test_useful_return_bytes_per_option():
    b = option_bytes(V, D, 2)
    assert b == {"A": 4, "B": 384, "C": 304128, "D": 7168}
    assert all(b[o] == head_return_bytes(o, V, D, 2, 64) for o in "ABCD")


def test_transfer_table_is_serialisation_time():
    t = transfer_table(option_bytes(V, D, 2))
    assert t["C"]["20Mbit/s"] == pytest.approx(121.6512)
    assert t["A"]["20Mbit/s"] == pytest.approx(0.0016)
    assert t["C"]["1000Mbit/s"] == pytest.approx(304128 * 8 / 1e9 * 1000)


def test_return_frames_are_encoded_by_the_protocol():
    f = return_frames(V, D)
    assert f["A"] == 60 + 22 + 8
    assert f["C"] == 60 + 22 + V * 2
    assert f["D"] == 60 + 30 + D * 2
    assert f["B"] == 60 + 3 * 22 + 64 * 4 + 64 * 2 + 4


def test_topk_greedy_equals_full_argmax_and_logprobs_are_exact():
    g = torch.Generator().manual_seed(1)
    z = torch.randn(V, generator=g, dtype=torch.float64)
    v, i = torch.topk(z, 64)
    assert topk_select(v, i) == int(z.argmax())
    lse = torch.logsumexp(z, 0)
    assert torch.allclose(v - lse, torch.log_softmax(z, 0)[i], atol=1e-12, rtol=0)


def test_rms_norm_matches_definition():
    g = torch.Generator().manual_seed(2)
    h = torch.randn(1, 1, 64, generator=g).to(torch.bfloat16)
    w = torch.randn(64, generator=g).to(torch.bfloat16)
    x = h.float()
    want = w * (x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    assert torch.equal(rms_norm(h, w, 1e-6), want)


def test_verdict_ratio():
    assert verdict_ratio(1.2) == "confirmé" and verdict_ratio(0.8) == "confirmé"
    assert verdict_ratio(1.3) == "corrigé" and verdict_ratio(0.5) == "corrigé"


def test_measure_shuffles_and_drops_warmup():
    t = [0]
    calls = []

    def clock():
        t[0] += 1_000_000
        return t[0]
    ops = {"x": lambda: calls.append("x"), "y": lambda: calls.append("y")}
    out = measure(ops, lambda: None, warmup=2, runs=30, iters=3, seed=1, clock=clock)
    assert {k: len(v) for k, v in out.items()} == {"x": 30, "y": 30}
    assert all(len(s) == 3 and s == [1.0] * 3 for s in out["x"])
    assert len(calls) == 2 * 32 * 3
    firsts = {calls[i * 6] for i in range(32)}
    assert firsts == {"x", "y"}  # l'ordre varie d'une série à l'autre
    stats = summarize(out, 1)
    assert stats["x"]["median_ms"] == 1.0 and "runs_ms" not in stats["x"]
    assert len(dump_compact({"timings_ms": stats}).encode()) < 50_000


def test_total_costs_add_frame_serialisation_to_compute():
    t = total_costs({"A": 1.0, "C": 1.0}, {"A": 90, "C": 304210}, rates=(1e9,))
    assert t["1000Mbit/s"]["A"] == pytest.approx(1.0 + 90 * 8 / 1e9 * 1000)
    assert t["1000Mbit/s"]["C"] == pytest.approx(1.0 + 304210 * 8 / 1e9 * 1000)
    with pytest.raises(ValueError):
        total_costs({"X": 1.0}, {"A": 1})


def test_default_check_is_falsified_by_measured_times():
    frames = {"A": 90, "B": 514, "C": 304210, "D": 7258}
    # A échantillonnée coûte 18 ms quand B et D coûtent ~2 ms : non confirmée.
    slow_a = total_costs({"A": 18.3, "B": 1.85, "C": 17.6, "D": 1.6}, frames)
    assert not default_check(slow_a, "ABCD")["confirmed"]
    assert not default_check(slow_a, "ACD")["confirmed"]
    # A au meilleur coût : confirmée ; B exclue en échantillonné ne compte pas.
    fast_a = total_costs({"A": 1.5, "B": 1.0, "C": 1.6, "D": 1.55}, frames)
    chk = default_check(fast_a, "ACD")
    assert chk["confirmed"] and chk["per_rate"]["20Mbit/s"]["best"] == "A"
    assert not default_check(fast_a, "ABCD")["confirmed"]  # B est 33 % moins chère
    # Marge de 5 % : A à +4 % du meilleur reste confirmée, à +6 % non.
    near = {"r": {"A": 1.04, "D": 1.0}}
    assert default_check(near, "AD")["confirmed"]
    assert not default_check({"r": {"A": 1.06, "D": 1.0}}, "AD")["confirmed"]
    with pytest.raises(ValueError):
        default_check(near, "D")


def test_measure_primes_each_series_without_recording_it():
    t = [0]
    calls = []

    def clock():
        t[0] += 1_000_000
        return t[0]
    out = measure({"x": lambda: calls.append(1)}, lambda: None, warmup=1, runs=30, iters=2, seed=1,
                  clock=clock, prime_s=0.005)
    assert len(out["x"]) == 30 and all(s == [1.0, 1.0] for s in out["x"])
    assert len(calls) > 31 * 2  # appels de préchauffe en plus des mesures
