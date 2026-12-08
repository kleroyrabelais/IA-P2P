"""Génère conformance/sampling/vectors.json (échantillonneur option A normatif, §9.6, §9.7).

Usage : ``py conformance/gen_sampling.py`` depuis la racine. Changer un vecteur = changer de
version d'échantillonneur (``SAMPLER_VERSION``).

Logits : octets little-endian du dtype indiqué (hex). Les grands vocabulaires sont tirés de
SHA-256 en mode compteur : ``int16_le(sha256(tag || u32_le(i)) [0:2]) / 1024`` (exact en float32).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from p2pinfer.prf import prf_uint53  # noqa: E402
from p2pinfer.sampling import (  # noqa: E402
    EXP_FLOOR, EXP_FRAC_BITS, LOG2E, SAMPLER_VERSION, TABLE_BITS, SamplingParams, _adjusted_logits,
    _int_weights, exp2_tables, sample_option_a, speculative_accept_point_draft,
)

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float64": torch.float64}


def hash_logits(tag: str, n: int) -> list[float]:
    """Logits reproductibles : int16 issu de SHA-256(tag || i) divisé par 1024."""
    out = []
    for i in range(n):
        h = hashlib.sha256(tag.encode() + i.to_bytes(4, "little")).digest()
        out.append(int.from_bytes(h[:2], "little", signed=True) / 1024.0)
    return out


def tensor_hex(values, dtype: str) -> str:
    t = torch.tensor(values, dtype=torch.float64).to(DTYPES[dtype]).contiguous()
    return t.view(torch.uint8).numpy().tobytes().hex()


def tensor_from_hex(data: str, dtype: str) -> torch.Tensor:
    raw = bytearray(bytes.fromhex(data))
    return torch.frombuffer(raw, dtype=DTYPES[dtype]).clone()


def params_to_json(p: SamplingParams) -> dict:
    mask = p.allowed_mask
    return {
        "temperature": p.temperature, "top_k": p.top_k, "top_p": p.top_p, "min_p": p.min_p,
        "repetition_penalty": p.repetition_penalty, "presence_penalty": p.presence_penalty,
        "frequency_penalty": p.frequency_penalty,
        "logit_bias": {str(k): v for k, v in sorted(p.logit_bias.items())},
        "seed": str(p.seed), "allowed_mask": None if mask is None else bytes(mask).hex(),
    }


def params_from_json(d: dict) -> SamplingParams:
    return SamplingParams(
        temperature=d["temperature"], top_k=d["top_k"], top_p=d["top_p"], min_p=d["min_p"],
        repetition_penalty=d["repetition_penalty"], presence_penalty=d["presence_penalty"],
        frequency_penalty=d["frequency_penalty"],
        logit_bias={int(k): v for k, v in d["logit_bias"].items()}, seed=int(d["seed"]),
        allowed_mask=None if d["allowed_mask"] is None else bytes.fromhex(d["allowed_mask"]))


def weights_sha256(w: np.ndarray) -> str:
    return hashlib.sha256(w.astype("<i8").tobytes()).hexdigest()


SID_A = bytes(range(16))
SID_B = bytes.fromhex("00112233445566778899aabbccddeeff")
SMALL = [2.0, 1.5, 1.5, -0.25, 0.0, 3.0, -7.0, 0.5]

# (nom, logits, dtype, params, historique, session, index)
CASES = [
    ("greedy_tie", [0.0, 3.0, 1.0, 3.0, 3.0], "float32", SamplingParams(temperature=0.0), [], SID_A, 0),
    ("t1_small", SMALL, "float32", SamplingParams(seed=1), [], SID_A, 0),
    ("t1_small_idx7", SMALL, "float32", SamplingParams(seed=1), [], SID_A, 7),
    ("t07_topk3", SMALL, "float32", SamplingParams(temperature=0.7, top_k=3, seed=5), [], SID_A, 3),
    ("topp_minp", SMALL, "float32", SamplingParams(temperature=1.3, top_p=0.9, min_p=0.05, seed=9),
     [], SID_B, 11),
    ("penalties_bias", SMALL, "float32",
     SamplingParams(temperature=0.9, repetition_penalty=1.3, presence_penalty=0.4,
                    frequency_penalty=0.2, logit_bias={6: 8.0, 0: -1.5}, seed=2),
     [0, 0, 5, 1], SID_B, 2),
    ("mask_bitmap", SMALL, "float32", SamplingParams(seed=4, allowed_mask=bytes([0b1001_0100])),
     [], SID_A, 1),
    ("bf16_tiny_temp", SMALL, "bfloat16", SamplingParams(temperature=1e-3, seed=3), [], SID_A, 0),
    ("f64_extreme", [1e308, -1e308, 1e308], "float64", SamplingParams(seed=6), [], SID_A, 4),
    ("v1000_t08", hash_logits("v1000", 1000), "float32",
     SamplingParams(temperature=0.8, top_p=0.95, seed=123456789), [10, 20, 30], SID_B, 1 << 32),
    ("v4096_full", hash_logits("v4096", 4096), "float32", SamplingParams(temperature=2.5, seed=77),
     [], SID_A, 99),
    ("v4096_topk_minp", hash_logits("v4096", 4096), "bfloat16",
     SamplingParams(temperature=1.0, top_k=200, min_p=0.02, seed=(1 << 64) - 1), [], SID_B, 5),
]

SPEC_PROBS = [0.5, 0.3, 0.15, 0.05]
SPEC_CASES = [(SPEC_PROBS, d, 77, SID_A, i) for d in (0, 1, 3) for i in (0, 1, 2, 3)]


def build() -> dict:
    cases = []
    for name, values, dtype, params, hist, sid, idx in CASES:
        logits = tensor_from_hex(tensor_hex(values, dtype), dtype)
        w, _ = _int_weights(_adjusted_logits(logits, params, hist), params)
        cases.append({
            "name": name, "logits_dtype": dtype, "logits_hex": tensor_hex(values, dtype),
            "params": params_to_json(params), "history": hist, "session_id": sid.hex(),
            "token_index": str(idx), "uint53": f"{prf_uint53(params.seed, sid, idx, 0):014x}",
            "weights_total": str(int(w.sum())), "weights_sha256": weights_sha256(w),
            "token": sample_option_a(logits, params, sid, idx, hist),
        })
    spec = []
    for probs, draft, seed, sid, idx in SPEC_CASES:
        ok, tok = speculative_accept_point_draft(torch.tensor(probs, dtype=torch.float64), draft,
                                                 seed, sid, idx)
        spec.append({"probs_f64_hex": tensor_hex(probs, "float64"), "draft_token": draft,
                     "seed": str(seed), "session_id": sid.hex(), "token_index": str(idx),
                     "accepted": ok, "token": tok})
    return {
        "sampler_version": SAMPLER_VERSION,
        "constants": {"log2e": LOG2E.hex(), "exp_floor": EXP_FLOOR, "exp_frac_bits": EXP_FRAC_BITS,
                      "table_bits": TABLE_BITS},
        "exp2_tables": [[f"{v:08x}" for v in row] for row in exp2_tables()],
        "cases": cases,
        "speculative": spec,
    }


def main() -> None:
    out = ROOT / "conformance" / "sampling" / "vectors.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), indent=2) + "\n", encoding="utf-8")
    print(f"écrit {out}")


if __name__ == "__main__":
    main()
