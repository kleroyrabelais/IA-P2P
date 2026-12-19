"""Reprise locale de deux tours avec horloge contrôlée et modèle CPU synthétique."""
import json
from statistics import median
from time import perf_counter_ns

import torch

from p2pinfer.engine import TorchReferenceEngine
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict
from p2pinfer.retention import PrivateCache, Scope, require
from p2pinfer.worker import local_fingerprint


def setup(now, capacity=2**24):
    engine = TorchReferenceEngine()
    cfg = ModelConfig()
    engine.load_partition(cfg, PartitionSpec(0, cfg.n_layers, True, True), init_state_dict(cfg, 7))
    manifest = bytes.fromhex(local_fingerprint(cfg, 7))
    scope = Scope(b"n"*32, b"a"*32, b"s"*16, manifest, b"r"*32)
    return PrivateCache(engine, manifest, capacity, clock=lambda: now[0]), scope


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    now = [0]
    cache, scope = setup(now)
    ref, _ = setup(now)
    prefix, suffix = tuple(range(96)), tuple(range(96, 104))
    resumed, full = [], []
    peak = 0
    for _ in range(10):
        cache.turn(scope, (), prefix)
        retained = cache.stats()["retained_bytes"]
        now[0] += 599
        begin = perf_counter_ns()
        out = cache.turn(scope, prefix, suffix)
        resumed.append((perf_counter_ns()-begin)/1000)
        begin = perf_counter_ns()
        oracle = ref.turn(scope, (), prefix+suffix)[-len(suffix):]
        full.append((perf_counter_ns()-begin)/1000)
        peak = max(peak, (out-oracle).abs().max().item())
        require(torch.allclose(out, oracle, atol=1e-4, rtol=0))
        require(torch.equal(out.argmax(-1), oracle.argmax(-1)))
        now[0] += 600
        require(cache.stats()["retained_bytes"] == ref.stats()["retained_bytes"] == 0)
    return dict(resume_median_us=median(resumed), recompute_median_us=median(full),
                max_abs_error=peak, identical_argmax=True, reserved_bytes=retained, **cache.stats())


if __name__ == "__main__":
    print(json.dumps(run()))
