"""T-075 / T-076. Même expérience CPU sur chaque hôte, sans trafic d'inférence."""
import argparse
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import torch

from p2pinfer.chunks import ChunkQueue, check
from p2pinfer.engine import Phase, TorchReferenceEngine
from p2pinfer.mixed import MixedEngine
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict

CFG = ModelConfig(max_context=640)
TARGET = 100000
LENGTH = 541


def engine(kind):
    model = kind()
    model.load_partition(CFG, PartitionSpec(0, CFG.n_layers, True, True), init_state_dict(CFG, 7))
    return model


def sample(model, ids, expected, block, credits, initial_cost=1):
    queue = ChunkQueue(credits=credits, block=block, target_us=TARGET)
    for sid, data in ids.items():
        model.kv_reserve(sid, len(data))
    model.forward("d", {"token_ids": ids["d"][:1]}, 0, Phase.PREFILL)
    queue.submit("p", 0, LENGTH, decode=False)
    delays, costs, chunks, service = [], [], [], []
    mixed = 0
    peak = 0.
    started = perf_counter()
    # Arrivée du premier Decode juste après l'envoi du premier bloc.
    while queue.waiting:
        jobs = queue.take(decode_us=5000, prefill_us_per_token=max([initial_cost] + costs))
        if not chunks:
            queue.submit("d", 1, 1, decode=True)
        mixed += int(len(jobs) == 2)
        begin = perf_counter()
        replies = model.forward_batch([(j, {"token_ids": ids[j.sid][j.position:j.position+j.count]})
                                       for j in jobs])
        end = perf_counter()
        for j in jobs:
            check(queue.finish(j))
            logits = replies[j.sid]["logits"]
            ref = expected[j.sid][j.position:j.position+j.count]
            peak = max(peak, (logits-ref).abs().max().item())
            check(torch.allclose(logits, ref, rtol=0, atol=1e-4))
            check(torch.equal(logits.argmax(-1), ref.argmax(-1)))
            if j.decode:
                delays.append((begin-j.queued_at)*1e3)
                if j.position+1 < len(ids["d"]):
                    queue.submit("d", j.position+1, 1, decode=True)
                else:
                    decode_s = end-started
            else:
                chunks.append(j.count)
                service.append((end-begin)*1e3)
                costs.append(ceil((end-begin)*1e6/j.count))
                if j.position+j.count == LENGTH:
                    prefill_s = end-started
    check(sum(chunks) == LENGTH and len(delays) == 16 and not queue.flight)
    for sid in ids:
        model.kv_release(sid)
    check(model.telemetry_report()["kv_reserved_bytes"] == 0)
    return dict(block=block, credits=credits, chunks=chunks, mixed_batches=mixed,
                decode_wait_ms=delays, prefill_batch_ms=service, prefill_positions_s=LENGTH/prefill_s,
                decode_positions_s=len(delays)/decode_s, max_abs_error=peak)


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids = {"p": torch.arange(LENGTH) % CFG.vocab_size, "d": torch.arange(17)+11}
    oracle = engine(TorchReferenceEngine)
    expected = {}
    for sid, data in ids.items():
        oracle.kv_reserve(sid, len(data))
        if sid == "d":
            expected[sid] = torch.cat([
                oracle.forward(sid, {"token_ids": data[i:i+1]}, i,
                               Phase.DECODE if i else Phase.PREFILL)["logits"]
                for i in range(len(data))])
        else:
            expected[sid] = oracle.forward(sid, {"token_ids": data}, 0, Phase.PREFILL)["logits"]
        oracle.kv_release(sid)
    model = engine(MixedEngine)
    trials = [sample(model, ids, expected, block, credits)
              for block in (128, 256, 512) for credits in (1, 2)]
    # Marge de 25 % sur le coût par position du premier bloc le plus lent.
    initial = ceil(max(t["prefill_batch_ms"][0]*1250/t["block"] for t in trials))
    adapted = [sample(model, ids, expected, block, credits, initial)
               for block in (128, 256, 512) for credits in (1, 2)]
    return dict(numeric_class=model.numerical_class(), target_us=TARGET, trials=trials,
                adapted=adapted, initial_us_per_position=initial,
                budget_ok=all(max(t["decode_wait_ms"]+t["prefill_batch_ms"]) <= TARGET/2000
                              for t in adapted),
                argmax_equal=True, atol=1e-4, released=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    output = json.dumps(run(), allow_nan=False)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
