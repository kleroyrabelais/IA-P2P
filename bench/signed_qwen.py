"""T-053 : publication signée M1 et recette du lancement planifié.

Préparation CPU : py bench/signed_qwen.py SOURCE SORTIE --prepare-only --report RAPPORT
Recette CUDA : py bench/signed_qwen.py SOURCE SORTIE --existing --report RAPPORT
La clé privée est éphémère ; seules la publication et sa clé publique sont conservées.
"""
import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from safetensors import safe_open

from p2pinfer.launch_plan import build_plan, parse_hosts, run_signed_loopback
from p2pinfer.manifest import load_manifest, verify_file_against_partition
from p2pinfer.partitioner import hf_name, partition
from p2pinfer.qwen_signed import check_tensors, validate


def prepare(source, output):
    now = datetime.now(timezone.utc)
    tokenizer = hashlib.sha256()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        tokenizer.update(name.encode())
        with (source / name).open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                tokenizer.update(block)
    digest = "sha256:" + tokenizer.hexdigest()
    release = {"publisher": "p2pinfer-local-benchmark", "model_id": "local/Qwen2.5-7B-Instruct",
               "model_revision": "t053-local", "buffers_bytes": 1 << 30,
               "license": {"id": "LicenseRef-local-benchmark", "usage_constraints": ["local benchmark"]},
               "tokenizer": {"files_sha256": digest, "kat_token_ids_sha256": "sha256:" + hashlib.sha256(bytes(range(16))).hexdigest(),
                             "chat_template": {"kind": "declarative-precompiled", "sha256": digest}},
               "issued_at": (now - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "expires_at": (now + timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")}
    key = Ed25519PrivateKey.generate()
    partition(source, output, release, key, "local-t053", 1, 2**32)
    (output / "trusted-keys.json").write_text(json.dumps({"local-t053": key.public_key().public_bytes_raw().hex()}))


def verify_source(source, output, manifest, keys):
    fingerprint, parts = validate(manifest, keys, 0, 28)
    count = 0
    inputs = {}
    for path in source.glob("*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in inputs:
                    raise ValueError("tenseur source dupliqué")
                inputs[name] = path
    for part, shapes in parts:
        path = output / (part["partition_id"] + ".safetensors")
        verify_file_against_partition(path, part)
        with safe_open(path, framework="pt", device="cpu") as saved:
            check_tensors(saved, shapes)
            for name in shapes:
                source_name = hf_name(name)
                # Windows réserve de la mémoire engagée pour chaque mmap : ne
                # garder qu'un shard source et une partition ouverts à la fois.
                with safe_open(inputs[source_name], framework="pt", device="cpu") as original:
                    a, b = saved.get_tensor(name), original.get_tensor(source_name)
                    if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                        raise ValueError("poids partitionnés distincts de la source")
                    count += 1
                    del a, b
    return {"scope": "CPU signed publication and source roundtrip", "manifest_sha256": fingerprint,
            "partitions_verified": len(parts), "tensors_bit_exact": count,
            "weights_bytes": manifest["memory"]["weights_bytes"], "signature_verified": True}


def run(source, output, existing=False, prepare_only=False):
    if not existing:
        prepare(source, output)
    manifest = load_manifest((output / "manifest.json").read_bytes())
    keys = {k: bytes.fromhex(v) for k, v in json.loads((output / "trusted-keys.json").read_bytes()).items()}
    result = verify_source(source, output, manifest, keys)
    # Deux budgets logiques partageant la même carte : recette loopback, pas preuve M2.
    hosts = parse_hosts({"hosts": [{"id": "local-a", "vram_total_bytes": 12 << 30},
                                   {"id": "local-b", "vram_total_bytes": 12 << 30}]})
    plan = build_plan(manifest, hosts, context=24, concurrency=1, margin="0.1", m2=False)
    result["plan"] = plan
    if not prepare_only:
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 19 * (1 << 30):
            raise RuntimeError("19 Gio libres requis avant la recette CUDA")
        from p2pinfer.qwen_m1 import numerical_class
        result.update(scope="CPU source roundtrip and CUDA signed generation on loopback",
                      gpu=torch.cuda.get_device_name(), numeric_class=numerical_class(),
                      prompt_length=16, requested_tokens=9)
        result["launch"] = run_signed_loopback(plan, manifest, keys, output, list(range(1, 17)), 9)
        if result["launch"]["generated_tokens"] != result["requested_tokens"] or len(result["launch"]["stages"]) != 2:
            raise RuntimeError("génération incomplète ou plan à deux étages attendu")
        if not result["launch"]["identical_to_monolithic"]:
            raise RuntimeError("sortie signée distincte du monolithe")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--existing", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    a = parser.parse_args()
    result = run(a.source, a.output, a.existing, a.prepare_only)
    a.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "plan"}, indent=2))
