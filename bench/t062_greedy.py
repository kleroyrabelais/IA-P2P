"""Comparaison appariée de deux sélections gloutonnes, modèle local de T-052."""
import argparse
import json
from pathlib import Path

import torch

from bench import t052_graph as base
from bench.m1_common import dump_compact, file_sha256


def greedy(logits, index):
    # Un seul scalaire synchronisé. Premier indice maximal, refus de NaN et Inf.
    if logits.ndim != 1 or logits.numel() == 0 or not logits.is_floating_point():
        raise ValueError("vecteur de logits attendu")
    winner = torch.where(torch.isfinite(logits).all(), torch.argmax(logits), -1).item()
    if winner < 0:
        raise ValueError("logits non finis")
    return winner


@torch.inference_mode()
def run(folder):
    base.deterministic_cuda(base.SEED)
    torch.set_num_threads(1)
    if torch.cuda.mem_get_info()[0] < 23 << 30:
        raise RuntimeError("23 Gio libres requis")
    ref = json.loads(base.REFERENCE.read_bytes())
    prompt = base.random_prompt(max(base.CONTEXTS), base.QWEN_VOCAB, base.SEED)
    info = base.provenance(folder)
    info.update(task="T-062", experiment="paired-greedy", torch_threads=1,
                bench_sha256=file_sha256(Path(__file__)), graph_sha256=file_sha256(Path(base.__file__)),
                prompt=dict(kind="ids uniformes (graine)", length=len(prompt), sha256=base.ids_sha256(prompt)),
                generated_tokens=base.COUNT, seed=base.SEED, runs_per_context=base.RUNS,
                warmup_per_context=base.WARMUP,
                generation=dict(sampler="p2pinfer.sampling.sample_option_a", temperature=0, ignore_eos=True))
    base.check_reference(info, ref)
    info["variant"] = "torch.argmax, contrôle de finitude, paramètres gloutons par défaut uniquement"
    model = base.e2_module().load_stage(folder, 0, 28)
    graphs = {n: base.DecodeGraph(model, torch.tensor([prompt[:n]], device="cuda")) for n in base.CONTEXTS}
    params = base.SamplingParams(temperature=0., seed=base.SEED)

    def standard(logits, i):
        return base.sample_option_a(logits, params, bytes(16), i)

    rows = {name: {n: [] for n in graphs} for name in ("standard", "greedy")}
    before = base.gpu_state()
    for rep, n, measured in base.schedule(base.CONTEXTS, base.WARMUP, base.RUNS, base.SEED):
        g = graphs[n]
        pair = [("standard", standard), ("greedy", greedy)]
        for name, sample in pair[::1 if rep % 2 else -1]:
            torch.cuda.reset_peak_memory_stats()
            ttft, itl, tokens = base.measure_run_m1(g.prefill, g.decode, sample, torch.cuda.synchronize,
                                                   base.COUNT, g.clear)
            digest = base.ids_sha256(tokens)
            if [digest] != ref["contexts"][str(n)]["tokens_sha256"]:
                raise RuntimeError("séquence différente de E1")
            if measured:
                rows[name][n].append((ttft, itl, digest, torch.cuda.max_memory_allocated()))
    after = base.gpu_state()
    for name, samples in rows.items():
        contexts = {}
        for n, group in samples.items():
            times, intervals, hashes, peaks = map(list, zip(*group))
            contexts[str(n)] = base.context_report(times, intervals, hashes, base.SEED, max(peaks),
                                                   graphs[n].capacity * 57344, before, after)
        result, reasons = base.verdict(contexts)
        info[name] = dict(contexts=contexts, verdict=result, reasons=reasons)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.folder)
    variants = {key: report.pop(key) for key in ("standard", "greedy")}
    for name, result in variants.items():
        path = args.report.with_stem(args.report.stem + "_" + name)
        path.write_text(dump_compact(dict(report, method=name, **result)) + "\n", encoding="utf-8")
    report = variants
    print({name: report[name]["verdict"] for name in ("standard", "greedy")})
