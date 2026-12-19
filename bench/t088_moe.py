"""Depuis la racine, py -m bench.t088_moe. Agrégats uniquement."""
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.t088_moe import Oracle, PARTITIONS, Partitioned


def measure(n, oracle, split):
    rng = torch.Generator(device="cpu").manual_seed(356 + n)
    times = {key: [] for key in ("oracle", "split", "oracle_route", "split_route")}
    loads = [[0] * 4 for _ in range(2)]
    maximum = 0.
    failures = 0
    for step in range(-10, 100):
        x = torch.randn(n, 32, generator=rng, device="cpu", dtype=torch.float32)
        results = {}
        arms = [("oracle", oracle), ("split", split)]
        for key, model in arms[::(-1 if step % 2 else 1)]:
            start = perf_counter_ns()
            r = model(x)
            elapsed = perf_counter_ns() - start
            results[key] = r
            if step >= 0:
                times[key].append(elapsed / 1000)
                times[key + "_route"].append(r.routing_ns / 1000)
        if step < 0:
            continue
        a, b = results["oracle"], results["split"]
        if (not torch.equal(a.ids, b.ids) or not torch.equal(a.weights, b.weights)
                or a.load != b.load or not torch.equal(a.logits.argmax(1), b.logits.argmax(1))):
            raise RuntimeError("divergence de routage, charge ou décision")
        for totals, result in zip(loads, (a, b)):
            for i, count in enumerate(result.load):
                totals[i] += count
        maximum = max(maximum, (a.logits - b.logits).abs().max().item())
        if maximum > 1e-6:
            raise RuntimeError("écart numérique hors seuil")
        try:
            split(x, unavailable=int(a.ids[0, 0]))
        except EngineError as exc:
            if exc.code != ErrorCode.E_PEER_LOST or exc.fatal:
                raise
            failures += 1
        else:
            raise RuntimeError("panne ignorée")
        if not torch.equal(split(x).logits, b.logits):
            raise RuntimeError("reprise divergente")
    return dict(rows=n, oracle_load=loads[0], split_load=loads[1], max_abs=maximum,
                route_or_load_or_top1_mismatches=0, refused_and_replayed=failures,
                us={k: dict(p50=round(median(v), 2), p95=round(sorted(v)[94], 2))
                    for k, v in times.items()})


if __name__ == "__main__":
    torch.set_num_threads(1)
    oracle = Oracle().eval()
    split = Partitioned(oracle).eval()
    report = dict(torch=torch.__version__, python=platform.python_version(), cpu=platform.processor(),
                  threads=1, partitions=PARTITIONS, warmup=10, repetitions=100,
                  cases=[measure(n, oracle, split) for n in (1, 128)])
    path = Path(__file__).parent / "results" / "t088_moe_cpu.json"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(report, indent=2)
    path.write_text(data + "\n", encoding="utf-8")
    print(data)
