"""T-052. Témoin E1 à cache statique et graphe CUDA, hors moteur réseau."""
import argparse
import json
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from bench.e1_m1_qwen import context_report, measure_run_m1, schedule, verdict
from bench.m1_common import (QWEN_VOCAB, deterministic_cuda, dump_compact, e2_module,
                             file_sha256, gpu_state, ids_sha256, provenance, random_prompt)
from bench.t052_kv import send_layer
from p2pinfer.qwen_m1 import _cache
from p2pinfer.sampling import SamplingParams, sample_option_a

CONTEXTS = (128, 512, 2048)
COUNT, RUNS, WARMUP, SEED = 33, 30, 3, 42
REFERENCE = Path(__file__).parent / "results/e1_qwen_7b_rtx5090.json"


class DecodeGraph:
    def __init__(self, model, ids):
        self.model = model
        self.ids = ids
        self.n = ids.shape[1]
        self.capacity = self.n + COUNT - 1
        self.cache = _cache(28, self.capacity, "cuda")
        self.columns = torch.arange(self.capacity, device="cuda")
        # En Decode unitaire, toutes les positions présentes sont visibles.
        self.visible = torch.zeros((1, 1, 1, self.capacity), dtype=torch.bfloat16, device="cuda")
        self.token = torch.zeros((1, 1), device="cuda", dtype=torch.long)
        self.steps = []
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.prefill()
            for pos in range(self.n, self.n + 3):
                self.forward(self.token, self.columns[pos:pos+1], self.visible[..., :pos+1])
            self.clear()
            self.prefill()
        stream.synchronize()
        # Conserver les formes exactes du mode eager, sans colonnes masquées.
        # Ordre de rejeu fixe, les logits sont consommés avant le pas suivant.
        pool = torch.cuda.graph_pool_handle()
        for pos in range(self.n, self.capacity):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, pool=pool):
                logits = self.forward(self.token, self.columns[pos:pos+1], self.visible[..., :pos+1])
            self.steps.append((graph, logits))
        self.clear()
        torch.cuda.synchronize()

    def forward(self, ids, positions, mask=None, *, source=None):
        cache = self.cache if source is None else source
        out = self.model.model(input_ids=ids, past_key_values=cache, use_cache=True,
                               cache_position=positions, attention_mask=mask)
        return self.model.lm_head(out.last_hidden_state[:, -1:])[0, -1]

    def prefill(self):
        self.cursor = self.n
        return self.forward(self.ids, self.columns[:self.n])

    def decode(self, token):
        if self.cursor >= self.capacity:
            raise ValueError("capacité du graphe dépassée")
        graph, logits = self.steps[self.cursor - self.n]
        self.token.fill_(token)
        graph.replay()
        self.cursor += 1
        return logits

    def clear(self):
        self.cache.reset()
        self.token.zero_()
        for _, logits in self.steps:
            logits.zero_()
        self.cursor = self.n


def copy_prefix(source, target, n):
    """Les caches sont préalloués par le même modèle, à des adresses distinctes."""
    if source is target or len(source.layers) != 28 or len(target.layers) != 28:
        raise ValueError("caches incompatibles")
    total = 0
    with ThreadPoolExecutor(1) as pool:
        tx, rx = socket.socketpair()
        with tx, rx:
            tx.settimeout(10)
            rx.settimeout(10)
            for src, dst in zip(source.layers, target.layers, strict=True):
                if src.length != n or dst.length or src.storage.data_ptr() == dst.storage.data_ptr():
                    raise ValueError("préfixe KV incohérent")
                total += send_layer(pool, tx, rx, src.storage, dst.storage, n)
                dst.crop(n)
    if total != n * 57344:
        raise ValueError("taille KV incohérente")
    source.reset()
    torch.cuda.synchronize()


def split_run(g, sample):
    source = _cache(28, g.capacity, "cuda")
    g.cursor = g.n
    transfer = None

    def prefill():
        return g.forward(g.ids, g.columns[:g.n], source=source)

    def decode(token):
        nonlocal transfer
        if transfer is None:
            start = perf_counter()
            copy_prefix(source, g.cache, g.n)
            transfer = 1000 * (perf_counter() - start)
        return g.decode(token)

    try:
        ttft, itl, tokens = measure_run_m1(prefill, decode, sample, torch.cuda.synchronize, COUNT)
        return ttft, itl, tokens, transfer
    finally:
        source.reset()
        g.clear()


def metrics(ttft, itl, peak, transfer):
    return dict(ttft_ms=ttft, first_itl_ms=itl[0], steady_itl_ms=median(itl[1:]),
                end_ms=ttft + sum(itl), peak_bytes=peak, transfer_ms=transfer)


def check_reference(info, ref):
    for key in ("config_sha256", "shards_sha256", "prompt", "seed", "generated_tokens",
                "generation", "dtype", "batch", "attn", "torch", "transformers", "cuda"):
        if info[key] != ref[key]:
            raise ValueError(f"profil E1 incompatible ({key})")


@torch.inference_mode()
def run(folder, paired_path=None):
    deterministic_cuda(SEED)
    torch.set_num_threads(1)
    if torch.cuda.mem_get_info()[0] < 23 << 30:
        raise RuntimeError("23 Gio libres requis")
    ref = json.loads(REFERENCE.read_bytes())
    prompt = random_prompt(max(CONTEXTS), QWEN_VOCAB, SEED)
    info = provenance(folder)
    info.update(task="T-052", experiment="E1-static", engine="hf-qwen2-static-cuda-graph",
                torch_threads=torch.get_num_threads(), bench_sha256=file_sha256(Path(__file__)),
                numerical_class="bf16-eager-static-graph-notf32-deterministic-b1",
                prompt=dict(kind="ids uniformes (graine)", length=len(prompt), sha256=ids_sha256(prompt)),
                generated_tokens=COUNT, seed=SEED, runs_per_context=RUNS, warmup_per_context=WARMUP,
                generation=dict(sampler="p2pinfer.sampling.sample_option_a", temperature=0, ignore_eos=True))
    check_reference(info, ref)
    model = e2_module().load_stage(folder, 0, 28)
    graphs = {n: DecodeGraph(model, torch.tensor([prompt[:n]], device="cuda")) for n in CONTEXTS}
    params = SamplingParams(temperature=0.0, seed=SEED)

    def sample(logits, i):
        return sample_option_a(logits, params, bytes(16), i)

    rows = {n: [] for n in CONTEXTS}
    pairs = {str(n): [] for n in CONTEXTS}
    before = gpu_state()
    for rep, n, measured in schedule(CONTEXTS, WARMUP, RUNS, SEED):
        g = graphs[n]
        pair = {}
        order = (False,) if paired_path is None else (bool(rep % 2), not bool(rep % 2))
        for split in order:
            torch.cuda.reset_peak_memory_stats()
            if split:
                ttft, itl, tokens, transfer = split_run(g, sample)
            else:
                ttft, itl, tokens = measure_run_m1(g.prefill, g.decode, sample, torch.cuda.synchronize, COUNT, g.clear)
                transfer = 0
            digest = ids_sha256(tokens)
            if [digest] != ref["contexts"][str(n)]["tokens_sha256"]:
                raise RuntimeError(f"séquence différente de E1 à {n}")
            if measured:
                peak = torch.cuda.max_memory_allocated()
                if not split:
                    rows[n].append((ttft, itl, digest, peak))
                pair["split" if split else "continuous"] = metrics(ttft, itl, peak, transfer)
        if measured and paired_path is not None:
            pairs[str(n)].append(pair)
    after = gpu_state()
    contexts = {}
    for n, samples in rows.items():
        times, intervals, hashes, peaks = map(list, zip(*samples))
        contexts[str(n)] = context_report(times, intervals, hashes, SEED, max(peaks),
                                          graphs[n].capacity * 57344, before, after)
    result, reasons = verdict(contexts)
    if paired_path is not None:
        paired = dict(info, pairs=pairs, same_tokens_as_e1=True, kv_bytes_per_position=57344,
                      scope="socketpair, same weights, two preallocated caches, alternating order")
        paired_path.write_text(dump_compact(paired) + "\n", encoding="utf-8")
    return dict(info, contexts=contexts, verdict=result, reasons=reasons, same_tokens_as_e1=True,
                paired=paired_path is not None,
                scope="single GPU, 3 x 32 resident graphs, capture and cache reset excluded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--paired", type=Path, help="alterner témoin et séparation, rapport complémentaire")
    args = parser.parse_args()
    if args.paired and args.paired.resolve() == args.report.resolve():
        parser.error("deux chemins de sortie distincts requis")
    report = run(args.folder, args.paired)
    args.report.write_text(dump_compact(report) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(report["verdict"], report["reasons"])
    raise SystemExit(int(bool(report["reasons"])))
