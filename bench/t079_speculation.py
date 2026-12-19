"""Banc CPU T-079/T-091. Exécution depuis la racine avec py -m bench.t079_speculation."""
import json
from pathlib import Path
from time import perf_counter

import torch

from p2pinfer.engine import Phase, TorchReferenceEngine
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict
from p2pinfer.sampling import SamplingParams, final_distribution
from p2pinfer.speculation import Trial, select_depth, verify

SESSION = bytes(16)
SID = SESSION.hex()
CFG = ModelConfig(n_layers=3, d_model=32, ffn_dim=64, vocab_size=8, max_context=128)
SEED = 79
N = 10_000


def pipeline(history):
    weights = init_state_dict(CFG, SEED)
    stages = tuple(TorchReferenceEngine() for _ in range(3))
    packet = {"token_ids": torch.tensor(history[:-1])}
    for i, stage in enumerate(stages):
        stage.load_partition(CFG, PartitionSpec(i, i + 1, i == 0, i == 2), weights)
        stage.kv_reserve(SID, CFG.max_context)
        packet = stage.forward(SID, packet, 0, Phase.PREFILL)
    return stages


def reset(stages, length):
    for stage in stages:
        stage.kv_truncate(SID, length)


def distribution(history, tree):
    stages = pipeline(history)
    pos = len(history) - 1
    packet = {"token_ids": torch.tensor(history[-1:])}
    for stage in stages:
        packet = stage.forward(SID, packet, pos, Phase.DECODE)
    params = SamplingParams(seed=345)
    p = final_distribution(packet["logits"][0], params, history)
    counts = [0] * CFG.vocab_size
    draft = history[-1:] * 2
    branches = (draft, ((draft[0] + 1) % CFG.vocab_size,)) if tree else ()
    for i in range(N):
        reset(stages, pos)
        result = verify(stages, SESSION, history, i, params, draft, tree=branches)
        counts[result.tokens[0]] += 1
    expected = p * N
    if expected.min() < 5:
        raise ValueError("effectifs théoriques insuffisants")
    chi2 = float(((torch.tensor(counts) - expected).square() / expected).sum())
    return dict(n=N, chi2=chi2, df=7, threshold=24.322, passed=chi2 < 24.322)


def performance(depth, width):
    initial = (1, 2, 3)
    stages = pipeline(initial)
    elapsed = draft_time = 0.0
    tokens = accepted = rejected = switches = passes = rounds = peak = proposed = 0
    hits = [0] * depth
    misses = [0] * depth
    for run in range(11):
        params = SamplingParams(seed=362 + run)
        reset(stages, len(initial) - 1)
        history = initial
        index = 0
        while index < 64:
            start = perf_counter()
            draft = history[-1:] * depth
            tree = tuple(((history[-1] + i) % CFG.vocab_size,) * depth
                         for i in range(width)) if width else ()
            ready = perf_counter()
            step = verify(stages, SESSION, history, index, params, draft, tree=tree)
            end = perf_counter()
            if run:
                elapsed += end - start
                draft_time += ready - start
                rounds += 1
                tokens += len(step.tokens)
                accepted += step.accepted
                proposed += min(depth, step.accepted + 1)
                rejected += step.rejected_work
                passes += step.passes
                switches += step.switches
                peak = max(peak, step.peak_length)
                for j in range(step.accepted):
                    hits[j] += 1
                if step.accepted < depth:
                    misses[step.accepted] += 1
            index += len(step.tokens)
            history += step.tokens
    reserved = sum((s.k.numel() + s.v.numel()) * s.k.element_size()
                   for s in (stage.kv_snapshot(SID) for stage in stages))
    return dict(depth=depth, branches=width, rounds=rounds, tokens=tokens,
                tokens_s=tokens / elapsed, draft_ms=draft_time * 1000 / rounds,
                verify_ms=(elapsed - draft_time) * 1000 / rounds,
                alpha=accepted / proposed if proposed else None, accepted=accepted,
                hits_by_depth=hits, misses_by_depth=misses, rejected_rows=rejected, switches=switches,
                passes=passes, peak_length=peak, peak_live_bytes=peak * reserved // CFG.max_context,
                reserved_bytes=reserved)


def main():
    torch.set_num_threads(1)
    stats = {mode: [distribution(h, mode == "tree") for h in ((1, 2, 3), (6, 4, 5))]
             for mode in ("simple", "tree")}
    base = performance(0, 0)
    rows = []
    trials = []
    for width in (0, 3):
        mode = "tree" if width else "simple"
        ok = all(s["passed"] for s in stats[mode])
        for depth in (1, 2, 4, 8):
            row = performance(depth, width)
            row["gain"] = row["tokens_s"] / base["tokens_s"]
            row["eligible"] = ok and row["gain"] >= 1.1
            rows.append(row)
            if not width:
                trials.append(Trial(depth, row["alpha"], row["draft_ms"], row["verify_ms"], 0, ok))
    report = dict(cpu_threads=1, torch=str(torch.__version__), model_seed=SEED,
                  distribution=stats, baseline=base, profiles=rows,
                  predicted_depth=select_depth(trials, 1000 / base["tokens_s"]))
    path = Path(__file__).parent / "results/t079_speculation.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not all(s["passed"] for tests in stats.values() for s in tests):
        raise SystemExit("échec de distribution")


if __name__ == "__main__":
    main()
