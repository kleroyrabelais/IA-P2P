"""Tests de l'échantillonneur option A et de la vérification spéculative ponctuelle (§9.6, §9.9)."""

import math

import pytest
import torch

from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.sampling import (
    SamplingParams,
    final_distribution,
    sample_option_a,
    speculative_accept_point_draft,
    validate_params,
)

SID = bytes(range(16))
P = [0.5, 0.3, 0.15, 0.05]
LOGITS = torch.log(torch.tensor(P, dtype=torch.float32))
N = 20000


def _chi2(counts, probs, n):
    return sum((c - n * p) ** 2 / (n * p) for c, p in zip(counts, probs) if p > 0)


def _code(fn, *a, **k):
    with pytest.raises(P2PError) as e:
        fn(*a, **k)
    return e.value.code


# --- Déterminisme -------------------------------------------------------------------------

def test_same_args_same_token():
    p = SamplingParams(temperature=0.9, top_p=0.95, seed=3)
    logits = torch.randn(1000, generator=torch.Generator().manual_seed(0))
    toks = {sample_option_a(logits, p, SID, 17, [1, 2, 3]) for _ in range(5)}
    assert len(toks) == 1


def test_token_index_changes_draws():
    p = SamplingParams(temperature=1.0, seed=3)
    logits = torch.zeros(1000)
    toks = {sample_option_a(logits, p, SID, i) for i in range(50)}
    assert len(toks) > 30


def test_dtype_independent_input():
    p = SamplingParams(temperature=0.7, seed=9)
    a = [sample_option_a(LOGITS, p, SID, i) for i in range(200)]
    b = [sample_option_a(LOGITS.to(torch.float64), p, SID, i) for i in range(200)]
    assert a == b


# --- Statistique --------------------------------------------------------------------------

def test_chi_square_distribution():
    p = SamplingParams(temperature=1.0, seed=12345)
    counts = [0] * 4
    for i in range(N):
        counts[sample_option_a(LOGITS, p, SID, i)] += 1
    assert _chi2(counts, P, N) < 20.0  # 3 ddl, très large


def test_temperature_and_truncations():
    d = final_distribution(LOGITS, SamplingParams(temperature=2.0))
    expected = torch.tensor([math.sqrt(x) for x in P], dtype=torch.float64)
    assert torch.allclose(d, expected / expected.sum(), atol=1e-9)
    assert final_distribution(LOGITS, SamplingParams(top_k=2)).tolist() == pytest.approx([0.625, 0.375, 0, 0])
    # top_p 0.8 : 0.5 + 0.3 atteint 0.8 -> deux tokens gardés
    assert final_distribution(LOGITS, SamplingParams(top_p=0.8)).tolist() == pytest.approx([0.625, 0.375, 0, 0])
    assert final_distribution(LOGITS, SamplingParams(top_p=0.81)).tolist()[2] > 0
    # min_p 0.5 : garde p >= 0.25
    assert final_distribution(LOGITS, SamplingParams(min_p=0.5)).tolist() == pytest.approx([0.625, 0.375, 0, 0])
    d = final_distribution(LOGITS, SamplingParams(top_k=1))
    assert d.tolist() == [1.0, 0, 0, 0]


def test_truncated_tokens_never_sampled():
    p = SamplingParams(temperature=1.0, top_k=2, seed=1)
    toks = {sample_option_a(LOGITS, p, SID, i) for i in range(2000)}
    assert toks == {0, 1}


# --- Glouton ------------------------------------------------------------------------------

def test_greedy_tie_break_lowest_id():
    logits = torch.tensor([0.0, 3.0, 1.0, 3.0, 3.0])
    p = SamplingParams(temperature=0.0)
    assert {sample_option_a(logits, p, SID, i) for i in range(20)} == {1}
    assert final_distribution(logits, p).tolist() == [0, 1, 0, 0, 0]


def test_top_k_tie_break_lowest_id():
    logits = torch.tensor([1.0, 2.0, 2.0, 2.0])
    d = final_distribution(logits, SamplingParams(top_k=2))
    assert d.tolist() == pytest.approx([0, 0.5, 0.5, 0])


# --- Pénalités, biais, masque -------------------------------------------------------------

def test_penalties_from_history():
    logits = torch.tensor([2.0, -2.0, 1.0])
    p = SamplingParams(temperature=0.0, repetition_penalty=4.0)
    assert sample_option_a(logits, p, SID, 0, [0]) == 2  # 2/4 = 0.5 < 1
    d = final_distribution(torch.tensor([1.0, 1.0]),
                           SamplingParams(presence_penalty=0.5, frequency_penalty=0.25), [0, 0])
    # z0 = 1 - 0.5 - 0.5 = 0 ; z1 = 1
    assert d.tolist() == pytest.approx([1 / (1 + math.e), math.e / (1 + math.e)])
    d = final_distribution(torch.tensor([1.0, -1.0]), SamplingParams(repetition_penalty=2.0), [1])
    assert d.tolist() == pytest.approx(torch.softmax(torch.tensor([1.0, -2.0], dtype=torch.float64), 0).tolist())


def test_logit_bias():
    p = SamplingParams(temperature=0.0, logit_bias={3: 100.0})
    assert sample_option_a(LOGITS, p, SID, 0) == 3


def test_mask_tensor_respected():
    mask = torch.tensor([False, True, False, True])
    p = SamplingParams(temperature=1.0, seed=4, allowed_mask=mask)
    toks = {sample_option_a(LOGITS, p, SID, i) for i in range(2000)}
    assert toks == {1, 3}
    assert sample_option_a(LOGITS, SamplingParams(temperature=0, allowed_mask=mask), SID, 0) == 1


def test_mask_bitmap_respected():
    logits = torch.zeros(10)
    bitmap = bytes([0b0010_0000, 0b0000_0010])  # tokens 5 et 9
    p = SamplingParams(temperature=1.0, seed=2, allowed_mask=bitmap)
    assert {sample_option_a(logits, p, SID, i) for i in range(500)} == {5, 9}


def test_mask_refusals():
    logits = torch.zeros(10)
    bad_pad = bytes([0, 0b0000_0100])  # bit 10 de bourrage
    assert _code(sample_option_a, logits, SamplingParams(allowed_mask=bad_pad), SID, 0) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, logits, SamplingParams(allowed_mask=bytes(3)), SID, 0) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, logits, SamplingParams(allowed_mask=torch.ones(9, dtype=torch.bool)),
                 SID, 0) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, logits, SamplingParams(allowed_mask=bytes(2)), SID, 0) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, logits, SamplingParams(allowed_mask=torch.ones(10)), SID, 0) == ErrorCode.E_MALFORMED


# --- Refus (matrice §9.6 et validation) ---------------------------------------------------

@pytest.mark.parametrize("kwargs", [{"logprobs": True}, {"top_logprobs": 5}, {"n": 2}])
def test_option_a_refusals(kwargs):
    assert _code(validate_params, SamplingParams(**kwargs), "A") == ErrorCode.E_UNSUPPORTED
    assert _code(sample_option_a, LOGITS, SamplingParams(**kwargs), SID, 0) == ErrorCode.E_UNSUPPORTED


def test_option_a_supported():
    validate_params(SamplingParams(temperature=0.8, top_k=40, top_p=0.9, min_p=0.05,
                                   repetition_penalty=1.1, presence_penalty=0.5,
                                   frequency_penalty=0.5, logit_bias={1: -5.0},
                                   allowed_mask=torch.ones(4, dtype=torch.bool)), "A")


def test_other_options_matrix():
    assert _code(validate_params, SamplingParams(), "E") == ErrorCode.E_UNSUPPORTED
    assert _code(validate_params, SamplingParams(temperature=0.7), "B") == ErrorCode.E_UNSUPPORTED
    validate_params(SamplingParams(temperature=0.7), "B", allow_approximate=True)
    validate_params(SamplingParams(temperature=0.0, logprobs=True), "B")
    validate_params(SamplingParams(n=3, logprobs=True), "C")


@pytest.mark.parametrize("kwargs,code", [
    ({"temperature": -0.1}, ErrorCode.E_MALFORMED),
    ({"temperature": float("nan")}, ErrorCode.E_MALFORMED),
    ({"temperature": True}, ErrorCode.E_MALFORMED),
    ({"top_k": -1}, ErrorCode.E_MALFORMED),
    ({"top_k": 1.5}, ErrorCode.E_MALFORMED),
    ({"top_p": 0.0}, ErrorCode.E_MALFORMED),
    ({"top_p": 1.1}, ErrorCode.E_MALFORMED),
    ({"min_p": -0.1}, ErrorCode.E_MALFORMED),
    ({"repetition_penalty": 0.0}, ErrorCode.E_MALFORMED),
    ({"presence_penalty": 3.0}, ErrorCode.E_MALFORMED),
    ({"frequency_penalty": float("inf")}, ErrorCode.E_MALFORMED),
    ({"logit_bias": {"1": 1.0}}, ErrorCode.E_MALFORMED),
    ({"logit_bias": {1: 101.0}}, ErrorCode.E_MALFORMED),
    ({"logit_bias": {i: 0.0 for i in range((1 << 16) + 1)}}, ErrorCode.E_LIMIT),
    ({"seed": -1}, ErrorCode.E_MALFORMED),
    ({"seed": 1 << 64}, ErrorCode.E_MALFORMED),
    ({"n": 0}, ErrorCode.E_MALFORMED),
    ({"allowed_mask": [True]}, ErrorCode.E_MALFORMED),
])
def test_value_refusals(kwargs, code):
    assert _code(validate_params, SamplingParams(**kwargs), "A") == code


def test_input_refusals():
    p = SamplingParams()
    assert _code(sample_option_a, [0.0, 1.0], p, SID, 0) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, torch.zeros(2, 2), p, SID, 0) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, torch.zeros(3, dtype=torch.int64), p, SID, 0) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, torch.zeros(0), p, SID, 0) == ErrorCode.E_LIMIT
    assert _code(sample_option_a, torch.tensor([0.0, float("nan")]), p, SID, 0) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, torch.tensor([0.0, float("inf")]), p, SID, 0) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, torch.full((3,), float("-inf")), p, SID, 0) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, LOGITS, p, SID, 0, [4]) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, LOGITS, p, SID, 0, [-1]) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, LOGITS, p, SID, 0, [1 << 70]) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, LOGITS, p, SID, 0, [1.0]) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, LOGITS, p, SID, 0, "ab") == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, LOGITS, p, SID, 0, torch.tensor([0.5])) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, LOGITS, SamplingParams(logit_bias={4: 1.0}), SID, 0) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, LOGITS, p, b"short", 0) == ErrorCode.E_MALFORMED
    assert _code(sample_option_a, LOGITS, p, SID, -1) == ErrorCode.E_MALFORMED
    assert sample_option_a(LOGITS, p, SID, 0, torch.tensor([0, 1, 1])) in range(4)


def test_tiny_temperature_no_overflow():
    # Régression : z / T débordait en inf puis NaN (IndexError)
    p = SamplingParams(temperature=1e-310, seed=1)
    assert sample_option_a(torch.tensor([1.0, 2.0, 0.5]), p, SID, 0) == 1
    d = final_distribution(torch.tensor([1.0, 2.0], dtype=torch.float64), SamplingParams(temperature=1e-300))
    assert d.tolist() == [0.0, 1.0]
    d = final_distribution(torch.tensor([1e308, -1e308], dtype=torch.float64), SamplingParams())
    assert d.tolist() == [1.0, 0.0]


def test_penalty_overflow_refused():
    # Régression : repetition_penalty < 1 sur un logit énorme -> +inf -> NaN silencieux
    logits = torch.tensor([1e308, 1.0], dtype=torch.float64)
    p = SamplingParams(repetition_penalty=0.5)
    assert _code(sample_option_a, logits, p, SID, 0, [0]) == ErrorCode.E_MALFORMED


def test_complex_history_refused():
    assert _code(sample_option_a, LOGITS, SamplingParams(), SID, 0,
                 torch.tensor([1 + 0j])) == ErrorCode.E_MALFORMED


# --- Spéculation, brouillon ponctuel ------------------------------------------------------

def test_speculative_preserves_distribution():
    probs = torch.tensor(P, dtype=torch.float64)
    counts, accepted = [0] * 4, 0
    for i in range(N):
        ok, tok = speculative_accept_point_draft(probs, 1, 77, SID, i)
        counts[tok] += 1
        accepted += ok
        assert ok == (tok == 1)
    assert _chi2(counts, P, N) < 20.0
    assert abs(accepted / N - 0.3) < 0.02


def test_speculative_deterministic_and_edge_cases():
    probs = torch.tensor(P, dtype=torch.float64)
    assert speculative_accept_point_draft(probs, 2, 1, SID, 5) == speculative_accept_point_draft(probs, 2, 1, SID, 5)
    one_hot = torch.tensor([0.0, 0.0, 1.0])
    assert all(speculative_accept_point_draft(one_hot, 2, 1, SID, i) == (True, 2) for i in range(50))
    assert all(speculative_accept_point_draft(one_hot, 0, 1, SID, i) == (False, 2) for i in range(50))
    # Avec une distribution greedy issue du pipeline
    d = final_distribution(LOGITS, SamplingParams(temperature=0.0))
    assert speculative_accept_point_draft(d, 0, 0, SID, 0) == (True, 0)


def test_speculative_uses_documented_draw_indices():
    from p2pinfer.prf import prf_uniform
    probs = torch.tensor(P, dtype=torch.float64)
    for i in range(300):
        ok, _ = speculative_accept_point_draft(probs, 1, 5, SID, i)
        assert ok == (prf_uniform(5, SID, i, 1) < 0.3)


def test_main_draw_index_zero():
    from p2pinfer.prf import prf_uniform
    p = SamplingParams(temperature=1.0, seed=8)
    cdf = [0.5, 0.8, 0.95, 1.0]
    for i in range(300):
        u = prf_uniform(8, SID, i, 0)
        expected = next(k for k, c in enumerate(cdf) if u < c - 1e-6 or k == 3)
        if all(abs(u - c) > 1e-6 for c in cdf):
            assert sample_option_a(LOGITS, p, SID, i) == expected


def test_speculative_refusals():
    probs = torch.tensor(P, dtype=torch.float64)
    f = speculative_accept_point_draft
    assert _code(f, probs, 4, 0, SID, 0) == ErrorCode.E_MALFORMED
    assert _code(f, probs, True, 0, SID, 0) == ErrorCode.E_MALFORMED
    assert _code(f, torch.tensor([0.5, 0.6]), 0, 0, SID, 0) == ErrorCode.E_MALFORMED
    assert _code(f, torch.tensor([1.5, -0.5]), 0, 0, SID, 0) == ErrorCode.E_MALFORMED
    assert _code(f, torch.tensor([float("nan"), 1.0]), 0, 0, SID, 0) == ErrorCode.E_MALFORMED
    assert _code(f, [0.5, 0.5], 0, 0, SID, 0) == ErrorCode.E_MALFORMED
    assert _code(f, probs, 0, -1, SID, 0) == ErrorCode.E_MALFORMED
