"""Capture CUDA de la partition normative T-025. Usage : py bench/kat_partition_cuda.py"""

import hashlib
import json
import os
from pathlib import Path

import torch

from p2pinfer.model import layer_forward
from p2pinfer.qualification import (
    KAT_CONFIGS, KAT_PARTITION, kat_input, load_kat_engine, verify_kat_reference,
)


REFERENCES = Path(__file__).resolve().parents[1] / "conformance" / "kat"


@torch.inference_mode()
def measure(dtype, keys):
    reference = json.loads((REFERENCES / f"reference_{dtype}.json").read_bytes())
    verify_kat_reference(reference, keys)
    engine = load_kat_engine(dtype)
    partition = engine.partition
    inputs = kat_input(KAT_CONFIGS[dtype], KAT_PARTITION)
    baseline = engine.self_test(kat_input=inputs)
    if baseline.sha256 != reference["output"]["sha256"]:
        raise ValueError(f"référence CPU non reproduite pour {dtype}")
    cfg = partition.config
    x = inputs["residual_stream"].cuda()
    shape = (x.shape[0], cfg.n_kv_heads, cfg.head_dim)
    cos, sin = partition.cos.cuda(), partition.sin.cuda()
    with torch.device("cuda"):
        for layer in partition.layers:
            weights = {name: tensor.cuda() for name, tensor in layer.items()}
            k = torch.zeros(shape, dtype=x.dtype)
            x = layer_forward(cfg, weights, x, 0, k, torch.zeros_like(k), cos, sin)
    out = x.cpu().contiguous()
    if not torch.isfinite(out).all():
        raise ValueError(f"sortie non finie pour {dtype}")
    raw = out.view(torch.uint8).numpy().tobytes()
    return {
        "reference_cpu_sha256": baseline.sha256,
        "shape": list(out.shape),
        "residual_stream_hex": raw.hex(),
        "residual_stream_sha256": hashlib.sha256(raw).hexdigest(),
    }


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    index = json.loads((REFERENCES / "index.json").read_bytes())
    keys = {name: bytes.fromhex(key) for name, key in index["trusted_keys"].items()}
    print(json.dumps({
        "kat_version": index["kat_version"], "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "outputs": {dtype: measure(dtype, keys) for dtype in ("float32", "bfloat16")},
    }, indent=2))


if __name__ == "__main__":
    main()
