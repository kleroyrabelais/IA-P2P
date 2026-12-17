"""T-058. Témoin synthétique CPU, sans calibration de modèle ni transport."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from p2pinfer.prefill_codec import MixedProfile, decode_prefill, encode_prefill
from p2pinfer.protocol import Phase


def run():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(42)
    rows = []
    channels = tuple(range(0, 3584, 112))
    for n in (1, 128, 512, 2048):
        x = torch.randn((n, 3584), generator=rng).bfloat16()
        x[:, list(channels)] *= 64
        ordinary = torch.ones(3584, dtype=torch.bool)
        ordinary[list(channels)] = False
        for selected in ((), channels):
            p = MixedProfile("0" * 64, 14, 3584, selected)
            times = []
            for i in range(11):
                start = perf_counter_ns()
                wire = encode_prefill(x, p, phase=Phase.PREFILL)
                mid = perf_counter_ns()
                y = decode_prefill(wire, p, rows=n, phase=Phase.PREFILL)
                end = perf_counter_ns()
                if i:
                    times.append([(mid-start)/1e6, (end-mid)/1e6])
            raw = x.numel() * x.element_size()
            error = (x[:, ordinary].float() - y[:, ordinary].float()).square().mean().sqrt().item()
            cost = median(a+b for a, b in times)
            rows.append(dict(positions=n, fp16_channels=len(selected), raw_bytes=raw,
                             packed_bytes=len(wire), ordinary_rmse=error, times_ms=times,
                             median_codec_ms=cost, estimated_saved_ms_20mbps=(raw-len(wire))/2500-cost))
    return dict(task="T-058", scope="synthetic CPU, estimated link only, no logits or quality verdict",
                seed=42, threads=1, torch=str(torch.__version__), results=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.report.write_text(json.dumps(run(), allow_nan=False, indent=2) + "\n", encoding="utf-8")
