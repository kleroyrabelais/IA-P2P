"""Partitionneur signé de poids HF locaux : Llama torch-ref ou Qwen M1 (§6.2)."""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from .devmodel import expected_architecture, numerical_class_slug
from .engine import ENGINE_NAME, ENGINE_VERSION
from .errors import ErrorCode, ManifestError, P2PError
from .manifest import (DEFAULT_CHUNK_SIZE, MAX_MANIFEST_BYTES, load_manifest, merkle_root,
                       sign_manifest, verify_manifest)
from .model import ModelConfig, PartitionSpec, partition_tensor_shapes

METADATA = {"publisher", "model_id", "model_revision", "license", "tokenizer", "issued_at",
            "expires_at", "buffers_bytes"}
CONFIG_FIELDS = {
    "model_type", "architectures", "vocab_size", "hidden_size", "num_hidden_layers",
    "num_attention_heads", "num_key_value_heads", "intermediate_size", "max_position_embeddings",
    "rope_theta", "rms_norm_eps", "tie_word_embeddings", "dtype", "torch_dtype", "head_dim",
    "hidden_act", "rope_scaling", "attention_bias", "mlp_bias", "pretraining_tp",
    "bos_token_id", "eos_token_id", "pad_token_id", "initializer_range", "use_cache",
    "transformers_version", "_name_or_path", "attention_dropout",
}


def read_json(path):
    with path.open("rb") as stream:
        return load_manifest(stream.read(MAX_MANIFEST_BYTES + 1))


def refuse(message):
    raise ManifestError(ErrorCode.E_UNSUPPORTED, message)


def model_config(raw, dtype):
    if raw.get("model_type") == "qwen2":
        from .qwen_signed import config_from_hf
        return config_from_hf(raw, dtype)
    if (raw.get("model_type") != "llama" or raw.get("architectures", ["LlamaForCausalLM"]) != ["LlamaForCausalLM"]
            or raw.keys() - CONFIG_FIELDS):
        refuse("architecture ou option HF hors liste blanche")
    if (raw.get("hidden_act", "silu") != "silu" or raw.get("rope_scaling") is not None
            or raw.get("attention_bias", False) is not False or raw.get("mlp_bias", False) is not False
            or raw.get("pretraining_tp", 1) != 1):
        refuse("variante Llama incompatible avec torch-ref")
    if any(raw.get(field, dtype) != dtype for field in ("dtype", "torch_dtype")):
        refuse("dtype déclaré différent des poids")
    cfg = ModelConfig(
        vocab_size=raw["vocab_size"], d_model=raw["hidden_size"], n_layers=raw["num_hidden_layers"],
        n_heads=raw["num_attention_heads"], n_kv_heads=raw.get("num_key_value_heads", raw["num_attention_heads"]),
        ffn_dim=raw["intermediate_size"], max_context=raw["max_position_embeddings"], dtype=dtype,
        rope_theta=raw.get("rope_theta", 10000.0), norm_eps=raw.get("rms_norm_eps", 1e-6),
        tie_embeddings=raw.get("tie_word_embeddings", False),
    ).validate()
    if raw.get("head_dim", cfg.head_dim) != cfg.head_dim:
        refuse("head_dim distinct du quotient hidden_size / num_attention_heads")
    return cfg


def hf_name(name):
    if name == "lm_head.weight":
        return name
    return ("model." + name.replace(".attn.", ".self_attn.")
            .replace(".input_norm.", ".input_layernorm.")
            .replace(".post_norm.", ".post_attention_layernorm."))


def layout(cfg, span):
    yield "embedding", "embedding", None, ["embed_tokens.weight"]
    for start in range(0, cfg.n_layers, span):
        end = min(start + span, cfg.n_layers)
        names = tensor_shapes(cfg, PartitionSpec(start, end))
        yield f"block-{start:04d}-{end:04d}", "layers", [start, end], sorted(names)
    head = ["norm.weight"] if cfg.tie_embeddings else ["lm_head.weight", "norm.weight"]
    yield "output-head", "output_head", None, head


def tensor_shapes(cfg, spec):
    shapes = partition_tensor_shapes(cfg, spec)
    if cfg.architecture == "qwen2.5-7b-instruct-t024":
        for i in range(spec.start, spec.end):
            for name, width in (("q", cfg.d_model), ("k", cfg.n_kv_heads * cfg.head_dim),
                                ("v", cfg.n_kv_heads * cfg.head_dim)):
                shapes[f"layers.{i}.attn.{name}_proj.bias"] = (width,)
    return shapes


def runtime(cfg):
    if cfg.architecture == "qwen2.5-7b-instruct-t024":
        return [{"engine": "qwen-m1", "version_range": "==1", "backend": "cuda",
                 "numerical_class": "qwen-m1-1-cuda-bfloat16", "native_boundary_dtype": "bf16"}]
    return [{"engine": ENGINE_NAME, "version_range": "==" + ENGINE_VERSION,
             "backend": "cpu", "numerical_class": numerical_class_slug(cfg),
             "native_boundary_dtype": "f32" if cfg.dtype == "float32" else "bf16"}]


def sha(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def write_partitions(folder, cfg, sources, shapes, span, limit):
    tag, itemsize = ("f32", 4) if cfg.dtype == "float32" else ("bf16", 2)
    boundary = [{"name": "residual_stream", "shape": ["tokens", cfg.d_model], "dtype": tag, "role": "main"}]
    kv_layer = 2 * cfg.n_kv_heads * cfg.head_dim * itemsize
    parts, tensors = [], []
    for pid, role, bounds, names in layout(cfg, span):
        if sum(math.prod(shapes[n]) * itemsize for n in names) > limit:
            raise ManifestError(ErrorCode.E_LIMIT, f"budget de poids dépassé pour {pid}")
        weights, provenance = {}, {}
        for name in names:
            source, filename = sources[hf_name(name)]
            weights[name] = source.get_tensor(hf_name(name))
            provenance[name] = f"{filename}:{hf_name(name)}"
        dest = folder / (pid + ".safetensors")
        save_file(weights, dest, metadata=provenance)
        del weights
        with dest.open("rb") as stream:
            hashes = [sha(chunk) for chunk in iter(lambda: stream.read(DEFAULT_CHUNK_SIZE), b"")]
        desc = [[n, list(shapes[n]), tag] for n in names]
        part = {"partition_id": pid, "role": role, "size_bytes": dest.stat().st_size,
                "tensor_set_hash": sha(json.dumps(desc, separators=(",", ":")).encode()),
                "merkle_root": merkle_root(hashes), "chunk_hashes": hashes, "chunk_size": DEFAULT_CHUNK_SIZE,
                "kv_bytes_per_token": kv_layer * (bounds[1] - bounds[0]) if bounds else 0}
        if bounds:
            part["layer_range"] = bounds
        if role != "embedding":
            part["boundary_in"] = boundary
        if role != "output_head":
            part["boundary_out"] = boundary
        if role == "output_head" and cfg.tie_embeddings:
            part["depends_on"] = ["embedding"]
        parts.append(part)
        tensors.extend({"name": n, "shape": list(shapes[n]), "dtype": tag, "partition_id": pid,
                        "quantization": {"method": "none"}} for n in names)
    return parts, tensors


def partition(source, output, release, key, key_id, span, limit):
    if span < 1 or limit < 1:
        raise ManifestError(ErrorCode.E_LIMIT, "taille de partition invalide")
    if output.exists():
        raise FileExistsError("le dossier de destination existe déjà")
    if set(release) != METADATA:
        raise ManifestError(ErrorCode.E_MALFORMED, "métadonnées d’édition incomplètes ou inconnues")
    release = dict(release)
    buffers = release.pop("buffers_bytes")
    if type(buffers) is not int or buffers < 0:
        raise ManifestError(ErrorCode.E_MALFORMED, "budget des buffers invalide")
    raw = read_json(source / "config.json")
    with ExitStack() as opened:
        sources = {}
        for index, file in enumerate(source.glob("*.safetensors")):
            if index >= 256:
                raise ManifestError(ErrorCode.E_LIMIT, "trop de shards sources")
            handle = opened.enter_context(safe_open(file, framework="pt", device="cpu"))
            for name in handle.keys():
                if name in sources or len(sources) >= 65536:
                    raise ManifestError(ErrorCode.E_MALFORMED, "tenseur dupliqué ou inventaire trop grand")
                sources[name] = handle, file.name
        embed_name = hf_name("embed_tokens.weight")
        if embed_name not in sources:
            raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH, "embedding manquant")
        native = sources[embed_name][0].get_slice(embed_name).get_dtype()
        if native not in ("F32", "BF16"):
            refuse("torch-ref exige des poids homogènes F32 ou BF16")
        cfg = model_config(raw, {"F32": "float32", "BF16": "bfloat16"}[native])
        shapes = tensor_shapes(cfg, PartitionSpec(0, cfg.n_layers, True, True))
        if set(sources) != {hf_name(n) for n in shapes}:
            raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH, "tenseurs manquants ou inattendus")
        for name, shape in shapes.items():
            view = sources[hf_name(name)][0].get_slice(hf_name(name))
            if tuple(view.get_shape()) != shape or view.get_dtype() != native:
                raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH, f"forme ou dtype incompatible : {name}")
        # Publier le répertoire entier uniquement après vérification de la signature.
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            staging = Path(temp) / "partitions"
            staging.mkdir()
            parts, tensors = write_partitions(staging, cfg, sources, shapes, span, limit)
            weights = sum(math.prod(s) for s in shapes.values()) * (4 if native == "F32" else 2)
            unsigned = {**release, "manifest_schema_version": 1, "architecture": expected_architecture(cfg),
                        "storage": {"container_format": "safetensors"}, "partitions": parts, "tensors": tensors,
                        "runtime_compatibility": runtime(cfg),
                        "activation_compression": {"outlier_channels": []},
                        "memory": {"weights_bytes": weights, "kv_bytes_per_token": sum(p["kv_bytes_per_token"] for p in parts),
                                   "buffers_bytes": buffers, "margin_bytes": (weights + buffers + 9) // 10}}
            signed = sign_manifest(unsigned, key, key_id)
            payload = json.dumps(signed, separators=(",", ":"), ensure_ascii=False).encode()
            verify_manifest(load_manifest(payload), {key_id: key.public_key()})
            (staging / "manifest.json").write_bytes(payload)
            staging.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--signing-key", required=True, type=Path, help="fichier Ed25519 brut, 32 octets")
    parser.add_argument("--key-id", required=True)
    parser.add_argument("--layers-per-partition", type=int, default=1)
    parser.add_argument("--max-partition-bytes", type=int, default=2**32)
    args = parser.parse_args(argv)
    try:
        with args.signing_key.open("rb") as stream:
            key = Ed25519PrivateKey.from_private_bytes(stream.read(33))
        partition(args.source, args.output, read_json(args.release), key, args.key_id,
                  args.layers_per_partition, args.max_partition_bytes)
    except P2PError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, KeyError, TypeError, ValueError, SafetensorError) as exc:
        print(f"E_MALFORMED: entrée ou destination invalide ({type(exc).__name__})", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
