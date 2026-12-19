"""T-090, CPU uniquement. Sortie JSON agrégée sur stdout."""
import json
import random
from contextlib import ExitStack

import torch

from bench.t360_kv_tiers import Chrono, decide, prompts, stats
from p2pinfer.engine import Phase, TorchReferenceEngine
from p2pinfer.kv_dev_formats import retained_page
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict


def dev_engine():
    cfg = ModelConfig()
    engine = TorchReferenceEngine(kv_budget_bytes=196608)
    engine.load_partition(cfg, PartitionSpec(0, cfg.n_layers, True, True), init_state_dict(cfg, 90))
    return engine


def step(engine, ids, pos):
    phase = Phase.DECODE if pos else Phase.PREFILL
    out = engine.forward("dev", {"token_ids": ids}, pos, phase)
    out["residual_stream"].zero_()
    return out["logits"]


def trial(engine, ids, arm, n):
    t = Chrono()
    size = 0

    def prefill():
        engine.kv_reserve("dev", len(ids))
        step(engine, ids[:n], 0).zero_()

    with ExitStack() as cleanup:
        try:
            prefill()
            if arm != "resident":
                if arm != "recalcul":
                    with t("sauvegarde"):
                        page = cleanup.enter_context(retained_page(engine, "dev", arm))
                        size = page.nbytes
                with t("liberation"):
                    engine.kv_release("dev")
                with t("reprise"):
                    if arm == "recalcul":
                        prefill()
                    else:
                        page.restore(engine, "dev")
                with t("effacement"):
                    cleanup.close()
            t["total_hors_decode"] = sum(t.values())
            logits = torch.empty((len(ids) - n, 256))
            with t("decode"):
                for i in range(n, len(ids)):
                    out = step(engine, ids[i:i+1], i)
                    logits[i-n].copy_(out[0])
                    out.zero_()
            return logits, size, t
        finally:
            if "dev" in engine._sessions:
                engine.kv_release("dev")


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    engine = dev_engine()
    rng = random.Random(90)
    report = {"torch": torch.__version__, "threads": 1, "prefixes": {}}
    for n in (32, 120):
        arms = ["resident", "recalcul", 32, 8, 4]
        rows = {a: [] for a in arms}
        for j, ids in enumerate(prompts(33, n + 7, 256)):
            rng.shuffle(arms)
            with ExitStack() as cleanup:
                results = {}
                for a in arms:
                    results[a] = trial(engine, ids, a, n)
                    cleanup.callback(results[a][0].zero_)
                ref = results["resident"][0]
                for a, (x, size, times) in results.items():
                    if j < 3:
                        continue
                    delta = (x - ref).abs_()
                    rows[a].append((size, times, delta.mean().item(), delta.max().item(),
                                    int((x.argmax(-1) == ref.argmax(-1)).sum())))
                    delta.zero_()
        summary = report["prefixes"][n] = {}
        for a, samples in rows.items():
            durations = {k: [r[1][k] for r in samples] for k in samples[0][1]}
            entry = summary[str(a)] = dict(
                octets=samples[0][0], ms={k: stats(v) for k, v in durations.items()},
                mae=sum(r[2] for r in samples)/len(samples), max_abs=max(r[3] for r in samples),
                top1=sum(r[4] for r in samples), positions=len(samples)*8)
            if isinstance(a, int):
                entry["decision_cout"] = decide(durations["reprise"], [r[1]["reprise"] for r in rows["recalcul"]])
    engine.unload_partition()
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
