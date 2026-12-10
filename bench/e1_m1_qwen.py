"""E1 sur M1 (T-034, CDC v9 §17.2 E1, §16.1) : ITL de référence mono-nœud de Qwen2.5-7B-Instruct.

Usage (extra e2, PyTorch CUDA) ::

    py bench/e1_m1_qwen.py H:/LLM/models/Qwen/Qwen2.5-7B-Instruct > bench/results/e1_qwen_7b_rtx5090.json

Moteur de référence : forward HF eager de ``e2_cuda_qwen.load_stage(dossier, 0, 28)``, BF16,
batch 1, algorithmes déterministes, TF32 désactivé. Chaque série : Prefill du contexte (préfixe
d'un même prompt synthétique), tête sur la dernière position, tirage ``sample_option_a``
glouton, puis ``tokens − 1`` pas de Decode. L'ITL est l'intervalle entre deux tokens
échantillonnés successifs ; le TTFT local (Prefill + tête + tirage, hors client et réseau) est
publié à part. Chaque lecture d'horloge (``perf_counter_ns``) suit ``torch.cuda.synchronize``.
Warm-up jeté, puis ``--runs`` séries par contexte, ordre des contextes mélangé à chaque
répétition. Statistiques : médiane, p95, IQR, IC95 de la médiane par bootstrap sur les séries.
Le rapport (JSON compact < 50 Ko) ne contient aucun token : seulement des empreintes.
"""

from __future__ import annotations

import argparse
import gc
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.e1_itl_baseline import statistics  # noqa: E402
from bench.m1_common import (QWEN_D, QWEN_HEAD_DIM, QWEN_KV_HEADS, QWEN_LAYERS, QWEN_VOCAB,  # noqa: E402
                             deterministic_cuda, dump_compact, e2_module, gpu_state, ids_sha256,
                             provenance, random_prompt)

MAX_CONTEXT = 4096


def measure_run_m1(prefill: Callable[[], Any], decode: Callable[[int], Any],
                   sample: Callable[[Any, int], int], sync: Callable[[], None], count: int,
                   release: Callable[[], None] = lambda: None,
                   clock: Callable[[], int] = time.perf_counter_ns) -> tuple[float, list[float], list[int]]:
    """Une série : renvoie (TTFT ms, ``count − 1`` ITL ms, tokens). ``release`` est toujours appelé."""
    if count < 2:
        raise ValueError("au moins deux tokens générés")
    try:
        sync()
        t0 = clock()
        tok = sample(prefill(), 0)
        sync()
        prev = clock()
        ttft = (prev - t0) / 1e6
        tokens, itl = [tok], []
        for i in range(1, count):
            tok = sample(decode(tok), i)
            sync()
            now = clock()
            itl.append((now - prev) / 1e6)
            prev = now
            tokens.append(tok)
        return ttft, itl, tokens
    finally:
        release()


def schedule(contexts: Sequence[int], warmup: int, runs: int, seed: int) -> list[tuple[int, int, bool]]:
    """(répétition, contexte, mesuré) : chaque répétition couvre chaque contexte, ordre mélangé."""
    plan = []
    for rep in range(warmup + runs):
        order = list(contexts)
        random.Random(seed * 100_003 + rep).shuffle(order)
        plan += [(rep, ctx, rep >= warmup) for ctx in order]
    return plan


def context_report(ttft: list[float], itl: list[list[float]], token_hashes: list[str], seed: int,
                   peak_vram: int | None, kv: int, before: Any, after: Any) -> dict:
    stats_itl = statistics(itl, seed)
    stats_ttft = statistics([[t] for t in ttft], seed)
    stats_ttft.pop("runs_ms")
    stats_ttft["runs_ms"] = ttft
    return {"itl": stats_itl, "ttft": stats_ttft,
            "tokens_per_s_median": 1000.0 / stats_itl["median_ms"],
            "deterministic": len(set(token_hashes)) == 1, "tokens_sha256": sorted(set(token_hashes)),
            "peak_vram_bytes": peak_vram, "kv_bytes": kv, "gpu_before": before, "gpu_after": after}


def verdict(contexts: dict) -> tuple[str, list[str]]:
    reasons = []
    for ctx, c in contexts.items():
        if not c["deterministic"]:
            reasons.append(f"contexte {ctx} : séquences générées différentes entre séries")
        if not c["itl"]["stable"]:
            reasons.append(f"contexte {ctx} : IQR/médiane = {c['itl']['iqr_over_median']:.4f} ≥ 0,05")
    return ("réussi" if not reasons else "échoué"), reasons


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--contexts", type=int, nargs=3, default=[128, 512, 2048])
    ap.add_argument("--tokens", type=int, default=33, help="tokens générés par série (ITL = tokens − 1)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    if len(set(a.contexts)) != 3 or not all(1 <= c <= MAX_CONTEXT - a.tokens for c in a.contexts):
        ap.error(f"trois contextes distincts dans [1, {MAX_CONTEXT} − tokens]")
    if a.tokens < 2 or a.warmup < 1 or a.runs < 30:
        ap.error("tokens ≥ 2, warmup ≥ 1 et runs ≥ 30 (§16.1)")

    deterministic_cuda(a.seed)
    import torch
    from transformers.cache_utils import DynamicCache

    from p2pinfer.memory import kv_bytes, kv_bytes_per_token
    from p2pinfer.sampling import SamplingParams, sample_option_a

    prov = provenance(a.folder)
    gpu_start = gpu_state()
    model = e2_module().load_stage(a.folder, 0, QWEN_LAYERS)
    prompt = random_prompt(max(a.contexts), QWEN_VOCAB, a.seed)
    params = SamplingParams(temperature=0.0, seed=a.seed)
    sid = bytes(16)
    kv_tok = kv_bytes_per_token(QWEN_LAYERS, QWEN_KV_HEADS, QWEN_HEAD_DIM, 2)
    sync = torch.cuda.synchronize
    res = {c: {"ttft": [], "itl": [], "hashes": [], "peak": 0, "before": None, "after": None} for c in a.contexts}

    with torch.inference_mode():
        for rep, ctx, measured in schedule(a.contexts, a.warmup, a.runs, a.seed):
            state: dict[str, Any] = {"cache": DynamicCache()}
            ids = torch.tensor([prompt[:ctx]], device="cuda")

            def head(out: Any) -> Any:
                return model.lm_head(out.last_hidden_state[:, -1:])[0, -1]

            def prefill() -> Any:
                return head(model.model(input_ids=ids, past_key_values=state["cache"], use_cache=True))

            def decode(tok: int) -> Any:
                x = torch.tensor([[tok]], device="cuda")
                return head(model.model(input_ids=x, past_key_values=state["cache"], use_cache=True))

            def sample(logits: Any, i: int) -> int:
                return sample_option_a(logits, params, sid, i)

            def release() -> None:
                state.clear()

            r = res[ctx]
            if measured and r["before"] is None:
                r["before"] = gpu_state()
                torch.cuda.reset_peak_memory_stats()
            gc.collect()
            gc.disable()
            try:
                ttft, itl, toks = measure_run_m1(prefill, decode, sample, sync, a.tokens, release)
            finally:
                gc.enable()
            if measured:
                r["ttft"].append(ttft)
                r["itl"].append(itl)
                r["hashes"].append(ids_sha256(toks))
                r["peak"] = max(r["peak"], torch.cuda.max_memory_allocated())
        for c in a.contexts:
            res[c]["after"] = gpu_state()

    contexts = {str(c): context_report(r["ttft"], r["itl"], r["hashes"], a.seed, r["peak"],
                                       kv_bytes(kv_tok, c + a.tokens), r["before"], r["after"])
                for c, r in res.items()}
    v, reasons = verdict(contexts)
    report = {
        "experiment": "E1", "task": "T-034", **prov,
        "generation": {"sampler": "p2pinfer.sampling.sample_option_a", "temperature": 0, "ignore_eos": True},
        "warmup_per_context": a.warmup, "runs_per_context": a.runs, "generated_tokens": a.tokens,
        "seed": a.seed, "order": "contextes mélangés à chaque répétition",
        "prompt": {"kind": "ids uniformes (graine)", "length": max(a.contexts), "sha256": ids_sha256(prompt)},
        "head": "lm_head sur la dernière position seulement", "d_model": QWEN_D,
        "gpu_start": gpu_start, "contexts": contexts,
        "scope": "profil 0 : mono-hôte, 1 processus, 1 GPU physique ; pas de réseau (§16.1)",
        "verdict": v, "reasons": reasons,
    }
    print(dump_compact(report))
    return 0 if v == "réussi" else 1


if __name__ == "__main__":
    sys.exit(main())
