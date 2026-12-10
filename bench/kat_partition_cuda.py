"""Capture CUDA de la partition normative T-025. Usage : py bench/kat_partition_cuda.py"""

import argparse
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


def read_capture(path):
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("capture trop volumineuse")
    data = json.loads(raw)
    if not isinstance(data, dict) or type(data.get("kat_version")) is not int:
        raise ValueError("capture KAT invalide")
    for field in ("gpu", "cuda", "torch"):
        if not isinstance(data.get(field), str) or not data[field].strip():
            raise ValueError(f"champ de provenance manquant : {field}")
    if not isinstance(data.get("outputs"), dict) or set(data["outputs"]) != set(KAT_CONFIGS):
        raise ValueError("profils de sortie incompatibles")
    return data


def decode_output(output, reference, dtype):
    spec = reference["output"]["tensors"][0]
    if (not isinstance(output, dict) or output.get("shape") != spec["shape"]
            or output.get("reference_cpu_sha256") != reference["output"]["sha256"]):
        raise ValueError("sortie incompatible avec la référence KAT")
    encoded = output.get("residual_stream_hex")
    if not isinstance(encoded, str) or len(encoded) != len(spec["hex"]):
        raise ValueError("taille de sortie incompatible")
    raw = bytearray.fromhex(encoded)
    if len(raw) * 2 != len(encoded) or hashlib.sha256(raw).hexdigest() != output.get("residual_stream_sha256"):
        raise ValueError("empreinte de sortie incorrecte")
    tensor = torch.frombuffer(raw, dtype=KAT_CONFIGS[dtype].torch_dtype).double()
    if not torch.isfinite(tensor).all():
        raise ValueError("sortie non finie")
    return tensor


def compare(paths, index, keys):
    first, second = map(read_capture, paths)
    if first["gpu"].strip().casefold() == second["gpu"].strip().casefold():
        raise ValueError("deux modèles de GPU distincts requis")
    if (first["kat_version"] != index["kat_version"]
            or any(first[k] != second[k] for k in ("kat_version", "torch", "cuda"))):
        raise ValueError("versions KAT, torch ou CUDA incompatibles")
    metrics = {}
    for dtype in KAT_CONFIGS:
        reference = json.loads((REFERENCES / f"reference_{dtype}.json").read_bytes())
        verify_kat_reference(reference, keys)
        a = decode_output(first["outputs"][dtype], reference, dtype)
        b = decode_output(second["outputs"][dtype], reference, dtype)
        error = (a - b).abs().max().item()
        metrics[dtype] = {"max_abs": error, "proposed_tolerance": 2 * error}
    return {"gpus": [first["gpu"], second["gpu"]], "torch": first["torch"],
            "cuda": first["cuda"], "kat_version": first["kat_version"], "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("CAPTURE_A", "CAPTURE_B"))
    args = parser.parse_args()
    index = json.loads((REFERENCES / "index.json").read_bytes())
    keys = {name: bytes.fromhex(key) for name, key in index["trusted_keys"].items()}
    if args.compare:
        try:
            result = compare(args.compare, index, keys)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        return
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(json.dumps({
        "kat_version": index["kat_version"], "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "outputs": {dtype: measure(dtype, keys) for dtype in ("float32", "bfloat16")},
    }, indent=2))


if __name__ == "__main__":
    main()
