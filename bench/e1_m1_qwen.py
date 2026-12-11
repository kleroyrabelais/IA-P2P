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

Décomposition de l'ITL (diagnostic, ne change pas le verdict) :

* ``gpu_span`` : événements CUDA encadrant chaque pas de Decode (de l'entrée du pas à la sortie de
  la tête) ; ``host_tail`` = ITL murale − ``gpu_span`` (tirage, copie des logits, synchronisation) ;
* ``kernel_busy`` : somme des durées de noyaux CUDA par pas (``torch.profiler``, passe séparée
  après les séries mesurées) ; ``gpu_span − kernel_busy`` = GPU inactif dans le pas (lancement) ;
* plancher de bande passante : octets lus par pas (poids hors table d'embedding + KV) / débit de
  copie mesuré sur la même carte ;
* facteurs confondants (§16.1) : charge CPU du système entier (``GetSystemTimes``) et du processus
  pendant les séries, nombre de processus, applications sur le GPU.

L'attribution publiée est une hypothèse chiffrée, avec son critère, pas une conclusion.
"""

from __future__ import annotations

import argparse
import gc
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.e1_itl_baseline import statistics  # noqa: E402
from bench.m1_common import (QWEN_D, QWEN_HEAD_DIM, QWEN_KV_HEADS, QWEN_LAYERS, QWEN_VOCAB,  # noqa: E402
                             bandwidth_Bps, bandwidth_floor_ms, cpu_busy_fraction, deterministic_cuda,
                             dump_compact, e2_module, gpu_state, ids_sha256, process_count, provenance,
                             random_prompt, system_cpu_times)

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


def component_stats(values: list[list[float]], seed: int) -> dict:
    """Médiane, p95 et IQR d'une composante de l'ITL (sans les séries brutes : rapport compact)."""
    st = statistics(values, seed)
    st.pop("runs_ms")
    return st


def attribution(itl_ms: float, span_ms: float, kernel_ms: float, floor_ms: float, tie: float = 0.10) -> dict:
    """Parts de l'ITL médiane et hypothèse dominante, avec son critère explicite.

    * ``bandwidth_floor`` : plancher mémoire / ITL ; ``kernel_busy`` : noyaux / ITL ;
    * ``gpu_idle_in_step`` : (span − noyaux) / ITL, GPU en attente de lancements ;
    * ``host_tail`` : (ITL − span) / ITL, hors GPU (tirage, copie, synchronisation).

    L'hypothèse est la plus grande des trois composantes (noyaux, GPU inactif, queue hôte) ;
    « mixte » si les deux premières sont à moins de ``tie`` (10 points d'ITL) l'une de l'autre.
    Les noyaux sont dits limités par la bande passante si le plancher vaut au moins 70 % de leur
    durée.
    """
    if min(itl_ms, span_ms, kernel_ms, floor_ms) < 0 or itl_ms <= 0:
        raise ValueError("durées négatives ou ITL nulle")
    shares = {"bandwidth_floor": floor_ms / itl_ms, "kernel_busy": kernel_ms / itl_ms,
              "gpu_idle_in_step": max(span_ms - kernel_ms, 0.0) / itl_ms,
              "host_tail": max(itl_ms - span_ms, 0.0) / itl_ms}
    bw_bound = kernel_ms > 0 and floor_ms / kernel_ms >= 0.7
    labels = {"kernel_busy": ("noyaux GPU limités par la bande passante mémoire" if bw_bound
                              else "noyaux GPU au-dessus du plancher mémoire"),
              "gpu_idle_in_step": "lancement des noyaux par le CPU (GPU inactif dans le pas)",
              "host_tail": "travail hôte hors GPU (tirage, copie, synchronisation)"}
    first, second = sorted(labels, key=shares.get, reverse=True)[:2]
    hypothesis = (f"mixte : {labels[first]} et {labels[second]}" if shares[first] - shares[second] < tie
                  else labels[first])
    return {"shares_of_itl": shares, "kernels_over_floor": kernel_ms / floor_ms if floor_ms > 0 else None,
            "hypothesis": hypothesis,
            "criterion": "plus grande composante parmi noyaux, GPU inactif, queue hôte ; mixte si les deux "
                         "premières sont à moins de 10 points d'ITL ; noyaux limités par la bande passante "
                         "si plancher ≥ 70 % de leur durée"}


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
    res = {c: {"ttft": [], "itl": [], "hashes": [], "span": [], "peak": 0, "before": None, "after": None,
               "cpu_sys": [0, 0, 0], "cpu_proc_s": 0.0, "wall_s": 0.0, "procs": []} for c in a.contexts}
    pool = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(a.tokens)]

    with torch.inference_mode():
        for rep, ctx, measured in schedule(a.contexts, a.warmup, a.runs, a.seed):
            state: dict[str, Any] = {"cache": DynamicCache()}
            ids = torch.tensor([prompt[:ctx]], device="cuda")

            def head(out: Any) -> Any:
                return model.lm_head(out.last_hidden_state[:, -1:])[0, -1]

            def prefill() -> Any:
                return head(model.model(input_ids=ids, past_key_values=state["cache"], use_cache=True))

            steps: list[int] = []

            def decode(tok: int) -> Any:
                ev0, ev1 = pool[len(steps)]
                steps.append(1)
                ev0.record()
                x = torch.tensor([[tok]], device="cuda")
                out = head(model.model(input_ids=x, past_key_values=state["cache"], use_cache=True))
                ev1.record()
                return out

            def sample(logits: Any, i: int) -> int:
                return sample_option_a(logits, params, sid, i)

            def release() -> None:
                state.clear()

            r = res[ctx]
            if measured and r["before"] is None:
                r["before"] = gpu_state()
                torch.cuda.reset_peak_memory_stats()
            gc.collect()
            procs = process_count() if measured else None
            cpu0, proc0, wall0 = system_cpu_times(), time.process_time(), time.perf_counter()
            gc.disable()
            try:
                ttft, itl, toks = measure_run_m1(prefill, decode, sample, sync, a.tokens, release)
            finally:
                gc.enable()
            cpu1, proc1, wall1 = system_cpu_times(), time.process_time(), time.perf_counter()
            if measured:
                if cpu0 is not None and cpu1 is not None:
                    r["cpu_sys"] = [t + b - c for t, b, c in zip(r["cpu_sys"], cpu1, cpu0)]
                r["cpu_proc_s"] += proc1 - proc0
                r["wall_s"] += wall1 - wall0
                r["procs"].append(procs)
                r["span"].append([e0.elapsed_time(e1) for e0, e1 in pool[:len(itl)]])
                r["ttft"].append(ttft)
                r["itl"].append(itl)
                r["hashes"].append(ids_sha256(toks))
                r["peak"] = max(r["peak"], torch.cuda.max_memory_allocated())
        for c in a.contexts:
            res[c]["after"] = gpu_state()

        # Passe de diagnostic séparée (hors séries mesurées) : temps de noyaux par pas de Decode.
        from torch.profiler import ProfilerActivity, profile

        kernel_ms: dict[int, float] = {}
        for ctx in a.contexts:
            cache = DynamicCache()
            ids = torch.tensor([prompt[:ctx]], device="cuda")
            out = model.model(input_ids=ids, past_key_values=cache, use_cache=True)
            tok = sample_option_a(model.lm_head(out.last_hidden_state[:, -1:])[0, -1], params, sid, 0)
            for i in range(1, 4):  # préchauffe du profileur
                out = model.model(input_ids=torch.tensor([[tok]], device="cuda"), past_key_values=cache,
                                  use_cache=True)
                tok = sample_option_a(model.lm_head(out.last_hidden_state[:, -1:])[0, -1], params, sid, i)
            sync()
            n_prof = a.tokens - 4
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for i in range(4, 4 + n_prof):
                    out = model.model(input_ids=torch.tensor([[tok]], device="cuda"), past_key_values=cache,
                                      use_cache=True)
                    tok = sample_option_a(model.lm_head(out.last_hidden_state[:, -1:])[0, -1], params, sid, i)
                sync()
            busy_us = sum(e.device_time for e in prof.events() if e.device_type.name == "CUDA")
            kernel_ms[ctx] = busy_us / 1000.0 / n_prof
            del cache, out

        nbytes = 1 << 31
        src = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        dst = torch.empty_like(src)
        bw_copy = bandwidth_Bps(lambda: dst.copy_(src), nbytes, sync)
        del src, dst
        # Lecture seule par un GEMV BF16 de 2 Gio (forme du Decode) : c'est ce débit qui borne le pas.
        w = torch.empty((nbytes // (2 * QWEN_D), QWEN_D), dtype=torch.bfloat16, device="cuda").normal_()
        v = torch.ones((1, QWEN_D), dtype=torch.bfloat16, device="cuda")
        bw = bandwidth_Bps(lambda: torch.nn.functional.linear(v, w), w.numel() * 2, sync, passes=1)
        del w, v
        torch.cuda.empty_cache()

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    embed_bytes = model.model.embed_tokens.weight.numel() * model.model.embed_tokens.weight.element_size()
    weights_read = param_bytes - embed_bytes  # l'embedding ne lit qu'une ligne par pas
    contexts = {}
    for c, r in res.items():
        rep = context_report(r["ttft"], r["itl"], r["hashes"], a.seed, r["peak"],
                             kv_bytes(kv_tok, c + a.tokens), r["before"], r["after"])
        tail = [[w - g for w, g in zip(wr, gr)] for wr, gr in zip(r["itl"], r["span"])]
        kv_mean = kv_bytes(kv_tok, c + a.tokens // 2)
        floor = bandwidth_floor_ms(weights_read + kv_mean, bw)
        span_st = component_stats(r["span"], a.seed)
        procs = [n for n in r["procs"] if isinstance(n, int)]
        rep["decomposition"] = {
            "gpu_span": span_st, "host_tail": component_stats(tail, a.seed),
            "kernel_busy_ms_per_token": kernel_ms[c], "kernel_profile_tokens": a.tokens - 4,
            "bandwidth_floor_ms": floor, "read_bytes_per_token": weights_read + kv_mean,
            **attribution(rep["itl"]["median_ms"], span_st["median_ms"], kernel_ms[c], floor),
        }
        rep["confounders"] = {
            "system_cpu_busy": (cpu_busy_fraction((0, 0, 0), tuple(r["cpu_sys"]))
                                if any(r["cpu_sys"]) else {"status": "non évalué", "reason": "GetSystemTimes"}),
            "process_cpu_cores": r["cpu_proc_s"] / r["wall_s"] if r["wall_s"] > 0 else None,
            "logical_cpus": os.cpu_count(),
            "process_count": ({"min": min(procs), "max": max(procs)} if procs
                              else {"status": "non évalué", "reason": "EnumProcesses"}),
        }
        contexts[str(c)] = rep
    v, reasons = verdict(contexts)
    report = {
        "experiment": "E1", "task": "T-034", **prov,
        "generation": {"sampler": "p2pinfer.sampling.sample_option_a", "temperature": 0, "ignore_eos": True},
        "warmup_per_context": a.warmup, "runs_per_context": a.runs, "generated_tokens": a.tokens,
        "seed": a.seed, "order": "contextes mélangés à chaque répétition",
        "prompt": {"kind": "ids uniformes (graine)", "length": max(a.contexts), "sha256": ids_sha256(prompt)},
        "head": "lm_head sur la dernière position seulement", "d_model": QWEN_D,
        "gpu_start": gpu_start, "contexts": contexts,
        "weights_bytes": {"parameters": param_bytes, "embedding_excluded": embed_bytes, "read_per_token": weights_read},
        "bandwidth_Bps": {"gpu_read_gemv": bw, "gpu_copy": bw_copy,
                          "method": "GEMV BF16 sur 2 Gio (octets lus / meilleur temps) pour le plancher ; "
                                    "copie de 2 Gio (2 × octets / meilleur temps) pour comparaison avec E5"},
        "compute_apps_note": "nvidia-smi sous WDDM liste aussi les processus graphiques du bureau ; "
                             "leur présence n'est pas exclue, la machine n'est pas déclarée calme",
        "scope": "profil 0 : mono-hôte, 1 processus, 1 GPU physique ; pas de réseau (§16.1)",
        "verdict": v, "reasons": reasons,
    }
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")  # UTF-8 et LF même sous Windows
    print(dump_compact(report))
    return 0 if v == "réussi" else 1


if __name__ == "__main__":
    sys.exit(main())
