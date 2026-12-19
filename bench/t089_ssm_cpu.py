"""T-358. PYTHONPATH=src py -m bench.t089_ssm_cpu"""
import json
from statistics import median
from time import perf_counter_ns

import torch

from p2pinfer.t089_ssm import TinySSM, VOCAB


def oracle(model, tokens):
    """Système dense en double précision, matrices d'entrée et de lecture explicites."""
    a = torch.diag(model.a.double().flatten())
    b = torch.block_diag(*(row[:, None] for row in model.b.double()))
    c = torch.block_diag(*(row[None, :] for row in model.c.double()))
    h = torch.zeros_like(a[0])
    outputs = []
    for x in model.embedding.double()[tokens]:
        h = a @ h + b @ x
        outputs.append(c @ h + x)
    return torch.stack(outputs) @ model.head.double()


def run(cuts=(1, 64, 1024, 4096)):
    model = TinySSM()
    tokens = torch.randint(VOCAB, (max(cuts) + 32,), device="cpu",
                           generator=torch.Generator(device="cpu").manual_seed(358))
    ids = tokens.tolist()
    reference = oracle(model, tokens)
    saved, outputs = {}, []
    for i, token in enumerate(ids):
        if i in cuts:
            saved[i] = model.snapshot()
        outputs.append(model.step(token, i))
    continuous = torch.stack(outputs)
    error = (continuous.double() - reference).abs().max().item()
    if not error <= 1e-6 or not torch.equal(continuous.argmax(1), reference.argmax(1)):
        raise RuntimeError("divergence oracle")
    rows = []
    for cut in cuts:
        data = saved[cut]
        fresh = TinySSM()
        for _ in range(10):
            fresh.restore(data, cut)
        times = []
        for _ in range(200):
            start = perf_counter_ns()
            fresh.restore(data, cut)
            times.append((perf_counter_ns() - start) / 1000)
        resumed = torch.stack([fresh.step(ids[i], i) for i in range(cut, len(ids))])
        if (not torch.equal(resumed.view(torch.int32), continuous[cut:].view(torch.int32))
                or fresh.snapshot() != model.snapshot()):
            raise RuntimeError("divergence reprise")
        rows.append(dict(position=cut, snapshot_bytes=len(data), suffix_steps=len(resumed),
                         restore_p50_us=median(times), restore_p95_us=sorted(times)[189],
                         bit_exact=True))
    return dict(torch_version=str(torch.__version__), device="cpu", threads=torch.get_num_threads(),
                steps=len(ids), state_bytes=model.state_bytes, oracle_max_abs=error,
                oracle_top1_exact=True, restores_per_cut=200, cuts=rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(), indent=2))
