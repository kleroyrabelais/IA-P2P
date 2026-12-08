"""Expérience E2 (CDC §17.2, §9.7) : la coupure ne change pas le calcul, bit à bit."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from p2pinfer.engine import Phase, TorchReferenceEngine
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict

N_LAYERS = 6
STEPS = 16
CUTS = {
    "mono": [(0, 6)],
    "deux": [(0, 3), (3, 6)],
    "trois": [(0, 2), (2, 4), (4, 6)],
    "inegal": [(0, 1), (1, 5), (5, 6)],
}


@pytest.fixture(autouse=True)
def deterministic():
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(prev)


def transport(t: torch.Tensor) -> torch.Tensor:
    """Simule le passage réseau : sérialisation en octets bruts puis reconstruction (sans cast)."""
    raw = t.contiguous().view(torch.uint8).numpy().tobytes()
    buf = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())
    return buf.view(t.dtype).reshape(t.shape)


def build(cfg, ranges, seed=7):
    sd = init_state_dict(cfg, seed)
    engines = []
    for a, b in ranges:
        e = TorchReferenceEngine()
        e.load_partition(cfg, PartitionSpec(a, b, a == 0, b == cfg.n_layers), sd)
        e.kv_reserve("s", cfg.max_context)
        engines.append(e)
    return engines


def step(engines, ids, pos, phase):
    boundary = {"token_ids": ids}
    for e in engines:
        out = e.forward("s", boundary, pos, phase)
        boundary = {"residual_stream": transport(out["residual_stream"])}
    return out["logits"]


def generate(engines, prompt, steps, start_pos=0):
    logits_seq, tokens = [], []
    logits = step(engines, prompt, start_pos, Phase.PREFILL)
    logits_seq.append(logits)
    pos = start_pos + prompt.shape[0]
    for _ in range(steps):
        tok = torch.argmax(logits[-1]).reshape(1)
        tokens.append(int(tok))
        logits = step(engines, tok, pos, Phase.DECODE)
        logits_seq.append(logits)
        pos += 1
    return logits_seq, tokens


PROMPT = torch.tensor([5, 17, 99, 3, 250, 42, 8, 1, 77, 12], dtype=torch.int64)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("tie", [True, False])
def test_cut_bit_identical(dtype, tie):
    cfg = ModelConfig(n_layers=N_LAYERS, dtype=dtype, tie_embeddings=tie)
    ref_logits, ref_tokens = generate(build(cfg, CUTS["mono"]), PROMPT, STEPS)
    assert len(ref_logits) == STEPS + 1
    assert ref_logits[0].dtype == cfg.torch_dtype
    assert len(set(ref_tokens)) > 1  # génération non triviale
    for name, ranges in CUTS.items():
        if name == "mono":
            continue
        logits, tokens = generate(build(cfg, ranges), PROMPT, STEPS)
        assert tokens == ref_tokens, name
        for i, (a, b) in enumerate(zip(ref_logits, logits)):
            assert torch.equal(a, b), f"{name} {dtype} pas {i}"


def test_mono_is_reproducible_and_seed_sensitive():
    cfg = ModelConfig(n_layers=N_LAYERS)
    a, ta = generate(build(cfg, CUTS["mono"]), PROMPT, 4)
    b, tb = generate(build(cfg, CUTS["mono"]), PROMPT, 4)
    c, _ = generate(build(cfg, CUTS["mono"], seed=8), PROMPT, 4)
    assert ta == tb and all(torch.equal(x, y) for x, y in zip(a, b))
    assert not torch.equal(a[0], c[0])


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("cut", ["mono", "trois"])
def test_truncate_then_regenerate_identical(dtype, cut):
    cfg = ModelConfig(n_layers=N_LAYERS, dtype=dtype)
    engines = build(cfg, CUTS[cut])
    logits1, tokens1 = generate(engines, PROMPT, 8)
    # Rejet « spéculatif » : on revient juste après le prompt et on régénère.
    n = PROMPT.shape[0]
    for e in engines:
        e.kv_truncate("s", n)
    tok = torch.argmax(logits1[0][-1]).reshape(1)
    pos, tokens2, logits2 = n, [], []
    for _ in range(8):
        tokens2.append(int(tok))
        out = step(engines, tok, pos, Phase.DECODE)
        logits2.append(out)
        tok = torch.argmax(out[-1]).reshape(1)
        pos += 1
    assert tokens2 == tokens1
    for a, b in zip(logits1[1:], logits2):
        assert torch.equal(a, b)


def test_speculative_verify_matches_decode():
    """Vérification de γ tokens en une étape SPECULATIVE puis rejet partiel par kv_truncate."""
    cfg = ModelConfig(n_layers=N_LAYERS)
    ref = build(cfg, CUTS["deux"])
    _, tokens = generate(ref, PROMPT, 4)
    engines = build(cfg, CUTS["deux"])
    step(engines, PROMPT, 0, Phase.PREFILL)
    n = PROMPT.shape[0]
    draft = torch.tensor(tokens[:4], dtype=torch.int64)
    logits = step(engines, draft, n, Phase.SPECULATIVE)
    assert torch.argmax(logits, dim=-1)[:3].tolist() == tokens[1:4]
    for e in engines:
        e.kv_truncate("s", n + 2)  # on garde 2 tokens acceptés
        assert e._sessions["s"].length == n + 2
