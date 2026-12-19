"""T-088. Bloc MoE synthétique FP32 à deux partitions locales, sans état KV."""
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter_ns

import torch
from torch import nn

from .errors import EngineError, ErrorCode

PARTITIONS = ((0, 2), (1, 3))


@dataclass
class Result:
    logits: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    load: tuple[int, ...]
    routing_ns: int


def check(x):
    if (not isinstance(x, torch.Tensor) or x.device.type != "cpu"
            or x.layout != torch.strided or x.dtype != torch.float32
            or x.ndim != 2 or x.shape[1] != 32 or not 1 <= len(x) <= 4096
            or not torch.isfinite(x).all()):
        raise EngineError(ErrorCode.E_MALFORMED, "entrée MoE invalide")


def finish(head, x, mixed, ids, weights, load, elapsed):
    logits = head(x + mixed)
    if not torch.isfinite(logits).all():
        raise EngineError(ErrorCode.E_NUMERIC_CLASS, "sortie MoE non finie")
    return Result(logits, ids, weights, load, elapsed)


class Oracle(nn.Module):
    def __init__(self):
        super().__init__()
        opts = dict(device="cpu", dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(88)
            self.gate = nn.Linear(32, 4, bias=False, **opts)
            self.experts = nn.ModuleList(
                nn.Sequential(nn.Linear(32, 64, **opts), nn.SiLU(), nn.Linear(64, 32, **opts))
                for _ in range(4)
            )
            self.head = nn.Linear(32, 48, **opts)

    @torch.inference_mode()
    def forward(self, x):
        check(x)
        start = perf_counter_ns()
        scores, ids = self.gate(x).sort(dim=1, descending=True, stable=True)
        ids = ids[:, :2]
        weights = scores[:, :2].softmax(1)
        mask = torch.zeros_like(scores).scatter_(1, ids, weights)
        elapsed = perf_counter_ns() - start
        outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        mixed = (outputs * mask.unsqueeze(-1)).sum(1)
        load = tuple(torch.bincount(ids.flatten(), minlength=4).tolist())
        return finish(self.head, x, mixed, ids, weights, load, elapsed)


class Partitioned(nn.Module):
    def __init__(self, source, partitions=PARTITIONS):
        super().__init__()
        if (type(partitions) is not tuple or len(partitions) != 2
                or any(type(p) is not tuple or len(p) != 2 for p in partitions)
                or any(type(i) is not int for p in partitions for i in p)
                or {i for p in partitions for i in p} != set(range(4))):
            raise EngineError(ErrorCode.E_MANIFEST_MISMATCH, "partition MoE invalide")
        self.gate = deepcopy(source.gate)
        self.head = deepcopy(source.head)
        self.shards = nn.ModuleList(
            nn.ModuleDict({str(i): deepcopy(source.experts[i]) for i in p})
            for p in partitions
        )

    @torch.inference_mode()
    def forward(self, x, unavailable=None):
        check(x)
        if unavailable is not None and (type(unavailable) is not int or unavailable not in range(4)):
            raise EngineError(ErrorCode.E_MALFORMED, "expert inconnu")
        start = perf_counter_ns()
        scores = self.gate(x)
        first = scores.argmax(1, keepdim=True)
        second = scores.scatter(1, first, -torch.inf).argmax(1, keepdim=True)
        ids = torch.cat((first, second), 1)
        weights = scores.gather(1, ids).softmax(1)
        jobs = []
        load = [0] * 4
        for shard in self.shards:
            for name, expert in shard.items():
                i = int(name)
                rows, slots = torch.where(ids == i)
                if len(rows):
                    if i == unavailable:
                        raise EngineError(ErrorCode.E_PEER_LOST, "expert requis indisponible")
                    load[i] = len(rows)
                    jobs.append((expert, rows, slots, x.index_select(0, rows)))
        elapsed = perf_counter_ns() - start
        returned = torch.empty((*ids.shape, 32), device="cpu", dtype=x.dtype)
        for expert, rows, slots, batch in jobs:
            returned[rows, slots] = expert(batch)
        mixed = (returned * weights.unsqueeze(-1)).sum(1)
        return finish(self.head, x, mixed, ids, weights, tuple(load), elapsed)
