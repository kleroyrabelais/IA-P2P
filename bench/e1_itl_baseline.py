"""E1 mono-nœud CPU. Après installation éditable : py bench/e1_itl_baseline.py.

Par défaut : poids de développement déterministes. Pour mesurer des poids réels,
installer .[weights] et passer --config (champs ModelConfig) et --weights
(safetensors aux noms du moteur). stdout contient uniquement le rapport JSON.
"""

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from p2pinfer.engine import ENGINE_NAME, ENGINE_VERSION, Phase, TorchReferenceEngine
from p2pinfer.model import ModelConfig, PartitionSpec, full_tensor_shapes, init_state_dict
from p2pinfer.sampling import SamplingParams, sample_option_a


def load_weights(config, path, seed):
    if path is None:
        return init_state_dict(config, seed)
    from safetensors import safe_open

    shapes = full_tensor_shapes(config)
    dtype = {"float32": "F32", "bfloat16": "BF16"}[config.dtype]
    with safe_open(path, framework="pt", device="cpu") as source:
        if set(source.keys()) != set(shapes):
            raise ValueError("Jeu de tenseurs incompatible avec la configuration")
        for name, shape in shapes.items():
            view = source.get_slice(name)
            if tuple(view.get_shape()) != shape or view.get_dtype() != dtype:
                raise ValueError(f"Tenseur incompatible : {name}")
        return {name: source.get_tensor(name) for name in shapes}


def measure_run(engine, prompt, count, params):
    sid = bytes(16)
    engine.kv_reserve("e1", len(prompt) + count - 1)
    try:
        logits = engine.forward("e1", {"token_ids": prompt}, 0, Phase.PREFILL)["logits"][-1]
        token = sample_option_a(logits, params, sid, 0)
        previous = time.perf_counter_ns()
        intervals = []
        for index in range(1, count):
            logits = engine.forward("e1", {"token_ids": torch.tensor([token])},
                                    len(prompt) + index - 1, Phase.DECODE)["logits"][-1]
            token = sample_option_a(logits, params, sid, index)
            current = time.perf_counter_ns()
            intervals.append((current - previous) / 1e6)
            previous = current
        return intervals
    finally:
        engine.kv_release("e1")


def statistics(samples, seed):
    # Rééchantillonner les exécutions entières : les intervalles intra-run sont corrélés.
    data = np.asarray(samples)
    q25, median, q75, p95 = np.percentile(data, [25, 50, 75, 95])
    rng = np.random.default_rng(seed)
    boot = [np.median(data[rng.integers(len(data), size=len(data))]) for _ in range(1000)]
    ratio = (q75 - q25) / median
    return {"median_ms": median, "p95_ms": p95, "iqr_ms": q75 - q25,
            "median_ci95_ms": np.percentile(boot, [2.5, 97.5]).tolist(),
            "iqr_over_median": ratio, "stable": bool(ratio < 0.05), "runs_ms": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", type=int, nargs=3, default=[8, 32, 96])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=9)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if bool(args.config) != bool(args.weights):
        parser.error("--weights et --config vont ensemble")
    if min(args.runs, args.warmup, args.threads) < 1 or args.tokens < 2:
        parser.error("runs, warmup et threads positifs ; au moins deux tokens générés")
    if not 0 <= args.seed < 2**63:
        parser.error("seed hors bornes")
    cfg = ModelConfig(**json.loads(args.config.read_text("utf-8"))) if args.config else ModelConfig()
    cfg.validate()
    if (len(set(args.contexts)) != 3 or min(args.contexts) < 1
            or max(args.contexts) + args.tokens - 1 > cfg.max_context):
        parser.error("trois contextes distincts dans le budget du modèle sont requis")

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    engine = TorchReferenceEngine()
    engine.load_partition(cfg, PartitionSpec(0, cfg.n_layers, True, True),
                          load_weights(cfg, args.weights, args.seed))
    params = SamplingParams(temperature=0, seed=args.seed)
    # Préfixes du même prompt synthétique, reconstruisibles sans journaliser de tokens.
    gen = torch.Generator().manual_seed(args.seed)
    prompt = torch.randint(cfg.vocab_size, (max(args.contexts),), generator=gen)
    order = list(args.contexts)
    samples = {length: [] for length in order}
    rng = random.Random(args.seed)
    for repetition in range(args.warmup + args.runs):
        rng.shuffle(order)
        for length in order:
            result = measure_run(engine, prompt[:length], args.tokens, params)
            if repetition >= args.warmup:
                samples[length].append(result)
    report = {
        "experiment": "E1", "model": "external" if args.weights else "synthetic-dev",
        "model_config": asdict(cfg), "weights_sha256": engine.partition.weights_sha256,
        "engine": f"{ENGINE_NAME}-{ENGINE_VERSION}", "numerical_class": engine.numerical_class(),
        "torch": str(torch.__version__), "python": sys.version.split()[0],
        "platform": platform.platform(), "cpu": platform.processor() or platform.machine(),
        "backend": "cpu", "threads": args.threads, "warmup_per_context": args.warmup,
        "runs_per_context": args.runs, "generated_tokens": args.tokens, "seed": args.seed,
        "generation": "greedy", "prompt_sha256": hashlib.sha256(prompt.numpy().astype("<i8").tobytes()).hexdigest(),
        "contexts": {k: statistics(v, args.seed) for k, v in samples.items()},
    }
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
