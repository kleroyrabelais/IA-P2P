"""Vecteurs normatifs de l'échantillonneur option A et indépendance de plate-forme (§9.6, §9.7)."""

import hashlib
import struct
from fractions import Fraction
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from p2pinfer import sampling as S

ROOT = Path(__file__).resolve().parents[1]
VECTORS = ROOT / "conformance" / "sampling" / "vectors.json"


def _load_gen():
    spec = importlib.util.spec_from_file_location("gen_sampling", ROOT / "conformance" / "gen_sampling.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen = _load_gen()
DATA = json.loads(VECTORS.read_text(encoding="utf-8"))


def test_vectors_reproducible():
    assert gen.build() == DATA


def test_constants_and_tables():
    assert DATA["sampler_version"] == S.SAMPLER_VERSION == 1
    assert float.fromhex(DATA["constants"]["log2e"]) == S.LOG2E
    assert [[int(x, 16) for x in row] for row in DATA["exp2_tables"]] == [list(r) for r in S.exp2_tables()]


def _root_floor(n: int, levels: int) -> int:
    for _ in range(levels):
        n = math.isqrt(n)
    return n


def test_tables_exact_definition():
    # T0[a] = floor(2**(30 + a/256)) : vérification exacte par 8 racines carrées entières
    t = S.exp2_tables()
    for a in range(256):
        assert t[0][a] == _root_floor(1 << (256 * 30 + a), 8)
    for j in range(1, 4):
        for a in (0, 1, 17, 128, 255):
            assert abs(t[j][a] - 2 ** (30 + a / 2 ** (8 * (j + 1)))) <= 1.0


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda c: c["name"])
def test_sampling_vectors(case):
    logits = gen.tensor_from_hex(case["logits_hex"], case["logits_dtype"])
    params = gen.params_from_json(case["params"])
    sid = bytes.fromhex(case["session_id"])
    idx = int(case["token_index"])
    w, _ = S._int_weights(S._adjusted_logits(logits, params, case["history"]), params)
    assert str(int(w.sum())) == case["weights_total"]
    assert gen.weights_sha256(w) == case["weights_sha256"]
    assert S.prf_uint53(params.seed, sid, idx, 0) == int(case["uint53"], 16)
    assert S.sample_option_a(logits, params, sid, idx, case["history"]) == case["token"]


@pytest.mark.parametrize("case", DATA["speculative"])
def test_speculative_vectors(case):
    probs = gen.tensor_from_hex(case["probs_f64_hex"], "float64")
    got = S.speculative_accept_point_draft(probs, case["draft_token"], int(case["seed"]),
                                           bytes.fromhex(case["session_id"]), int(case["token_index"]))
    assert got == (case["accepted"], case["token"])


def _scalar_weight(zi: float, zmax: float, temperature: float, wb: int) -> int:
    """Référence scalaire pure Python (sans numpy) de la procédure normative W(z)."""
    t = ((zi - zmax) / temperature) * S.LOG2E
    if not t > S.EXP_FLOOR:
        return 0
    q = math.floor(t * 2.0 ** 32)
    n, f = q >> 32, q & 0xFFFFFFFF
    t0, t1, t2, t3 = S.exp2_tables()
    m = t0[f >> 24]
    m = (m * t1[(f >> 16) & 255]) >> 30
    m = (m * t2[(f >> 8) & 255]) >> 30
    m = (m * t3[f & 255]) >> 30
    rs = 30 - wb - n
    return m << -rs if rs < 0 else m >> rs


@pytest.mark.parametrize("temperature", [1.0, 0.37, 5.0, 1e-5])
def test_vectorized_equals_scalar_reference(temperature):
    z = np.array(gen.hash_logits("scalar", 3000) + [float("-inf"), -1e300], dtype=np.float64)
    w = S.fixed_point_weights(z, temperature)
    wb = S.weight_bits(z.shape[0])
    zmax = float(z.max())
    assert [int(x) for x in w] == [_scalar_weight(float(v), zmax, temperature, wb) for v in z]


def test_fixed_point_close_to_softmax():
    z = np.random.default_rng(0).normal(size=50000) * 4
    w = S.fixed_point_weights(z, 0.8)
    p = w / w.sum()
    q = np.exp((z - z.max()) / 0.8)
    q /= q.sum()
    assert 0.5 * np.abs(p - q).sum() < 1e-8
    big = q > 1e-4
    assert np.max(np.abs(p[big] - q[big]) / q[big]) < 1e-8
    assert w.max() == 1 << S.weight_bits(z.shape[0]) and int(w.sum()) < (1 << 62)


def test_max_vocab_no_overflow():
    z = np.zeros(S.MAX_VOCAB)
    w = S.fixed_point_weights(z, 1.0)
    assert int(w.sum()) == S.MAX_VOCAB << S.weight_bits(S.MAX_VOCAB) and int(w.sum()) < (1 << 62)


def test_weights_hash_is_independent_of_input_dtype():
    vals = gen.hash_logits("dtype", 500)
    p = S.SamplingParams(temperature=0.9, seed=1)
    a = torch.tensor(vals, dtype=torch.float32)
    wa, _ = S._int_weights(S._adjusted_logits(a, p, []), p)
    wb, _ = S._int_weights(S._adjusted_logits(a.to(torch.float64), p, []), p)
    assert hashlib.sha256(wa.tobytes()).digest() == hashlib.sha256(wb.tobytes()).digest()


# --------------------------------------------------------------------------- référence indépendante


def _decode_logits(data: str, dtype: str) -> list[float]:
    """Décodage pur Python (struct) des octets des vecteurs, sans torch ni numpy."""
    raw = bytes.fromhex(data)
    if dtype == "float64":
        return [v for (v,) in struct.iter_unpack("<d", raw)]
    if dtype == "float32":
        return [v for (v,) in struct.iter_unpack("<f", raw)]
    assert dtype == "bfloat16"
    return [struct.unpack("<f", struct.pack("<I", b << 16))[0] for (b,) in struct.iter_unpack("<H", raw)]


def _ceil_frac(x: float, n: int) -> int:
    fr = Fraction(x) * n
    return -((-fr.numerator) // fr.denominator)


def _reference_sample(case: dict, tables: list[list[int]]) -> tuple[int, int]:
    """Spécification du docstring de ``sampling`` réimplémentée en Python scalaire pur.

    Retourne (token, total des poids) ; les tables viennent du fichier de vecteurs.
    """
    p = case["params"]
    z = _decode_logits(case["logits_hex"], case["logits_dtype"])
    vocab = len(z)
    for k in sorted(p["logit_bias"], key=int):
        z[int(k)] += p["logit_bias"][k]
    hist = case["history"]
    if hist:
        counts = [0] * vocab
        for t in hist:
            counts[t] += 1
        r = p["repetition_penalty"]
        for i in range(vocab):
            if counts[i] and r != 1.0:
                z[i] = z[i] / r if z[i] > 0 else z[i] * r
        for i in range(vocab):
            z[i] -= p["presence_penalty"] * (1.0 if counts[i] else 0.0) + p["frequency_penalty"] * float(counts[i])
    if p["allowed_mask"] is not None:
        mb = bytes.fromhex(p["allowed_mask"])
        for i in range(vocab):
            if not (mb[i // 8] >> (i % 8)) & 1:
                z[i] = -math.inf
    zmax = max(z)
    if p["temperature"] == 0:
        return z.index(zmax), 1
    wb = 62 - vocab.bit_length()
    t0, t1, t2, t3 = tables
    w = []
    for zi in z:
        t = ((zi - zmax) / p["temperature"]) * S.LOG2E
        if not t > -96.0:
            w.append(0)
            continue
        q = math.floor(t * 2.0 ** 32)
        n, f = q >> 32, q & 0xFFFFFFFF
        m = t0[f >> 24]
        m = (m * t1[(f >> 16) & 255]) >> 30
        m = (m * t2[(f >> 8) & 255]) >> 30
        m = (m * t3[f & 255]) >> 30
        rs = 30 - wb - n
        w.append(m << -rs if rs < 0 else m >> rs)
    order = sorted(range(vocab), key=lambda i: (-z[i], i))
    if 0 < p["top_k"] < vocab:
        for i in order[p["top_k"]:]:
            w[i] = 0
    if p["top_p"] < 1.0:
        lim, before = _ceil_frac(p["top_p"], sum(w)), 0
        for pos, i in enumerate(order):
            wi = w[i]
            if pos > 0 and before >= lim:
                w[i] = 0
            before += wi
    if p["min_p"] > 0.0:
        lim = _ceil_frac(p["min_p"], max(w))
        w = [x if x >= lim else 0 for x in w]
    total = sum(w)
    thr = (int(case["uint53"], 16) * total) >> 53
    acc = 0
    for i in order:
        acc += w[i]
        if acc > thr:
            return i, total
    raise AssertionError("CDF non atteinte")


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda c: c["name"])
def test_vectors_match_independent_reference(case):
    tables = [[int(x, 16) for x in row] for row in DATA["exp2_tables"]]
    token, total = _reference_sample(case, tables)
    assert token == case["token"]
    if case["params"]["temperature"] != 0:
        assert str(total) == case["weights_total"]


def test_flush_denormal_refused():
    from p2pinfer.errors import ErrorCode, P2PError
    logits = torch.tensor([0.0, -1e-310, -1.0], dtype=torch.float64)
    p = S.SamplingParams(seed=1)
    S.sample_option_a(logits, p, bytes(16), 0)
    assert torch.set_flush_denormal(True)
    try:
        for fn in (lambda: S.sample_option_a(logits, p, bytes(16), 0),
                   lambda: S.sample_option_a(logits, S.SamplingParams(temperature=0.0), bytes(16), 0),
                   lambda: S.fixed_point_weights(logits.numpy(), 1.0),
                   lambda: S.speculative_accept_point_draft(torch.tensor([0.5, 0.5], dtype=torch.float64),
                                                             0, 1, bytes(16), 0)):
            with pytest.raises(P2PError) as e:
                fn()
            assert e.value.code == ErrorCode.E_NUMERIC_CLASS
    finally:
        torch.set_flush_denormal(False)
    S.check_fp_environment()


def test_bf16_conversion_exact():
    bits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    t = bits.view(torch.bfloat16)
    finite = torch.isfinite(t)
    got = S._to_float64(t[finite])
    assert np.array_equal(got, t[finite].to(torch.float64).numpy())
    sub = torch.tensor([1e-40, -1e-40], dtype=torch.float32)
    assert (S._to_float64(sub) != 0).all() and (S._to_float64(sub.to(torch.bfloat16)) != 0).all()
