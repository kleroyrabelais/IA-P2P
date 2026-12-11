"""Partitions Qwen M1 signées : contrat strict, sans empreinte de poids prédéfinie."""
import json
import math
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch

from .devmodel import expected_architecture
from .errors import ErrorCode, ManifestError
from .manifest import verify_manifest, verify_partition_chunk
from .model import PartitionSpec
from .qwen_m1 import QwenM1Config


def mismatch(message):
    raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH, message)


def hf_config():
    c = QwenM1Config()
    return {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"],
            "hidden_size": c.d_model, "vocab_size": c.vocab_size, "num_hidden_layers": c.n_layers,
            "num_attention_heads": c.n_heads, "num_key_value_heads": c.n_kv_heads,
            "intermediate_size": c.ffn_dim, "max_position_embeddings": 32768,
            "rope_theta": c.rope_theta, "rms_norm_eps": c.norm_eps, "hidden_act": "silu",
            "tie_word_embeddings": False, "attention_dropout": 0.0,
            "use_sliding_window": False, "sliding_window": 131072, "max_window_layers": 28,
            "torch_dtype": "bfloat16", "use_cache": True}


def config_from_hf(raw, dtype):
    expected = hf_config()
    metadata = {"bos_token_id", "eos_token_id", "pad_token_id", "initializer_range",
                "transformers_version", "_name_or_path"}
    if dtype != "bfloat16" or set(raw) - set(expected) - metadata:
        mismatch("options Qwen hors profil M1")
    for k, v in expected.items():
        if k not in raw or raw[k] != v or type(raw[k]) is not type(v):
            mismatch("configuration Qwen incompatible : " + k)
    return QwenM1Config().validate()


def validate(manifest, trusted_keys, start, end, revoked_ids=()):
    """Signature puis contrat d'architecture complet, avant tout fichier ou GPU."""
    from .partitioner import runtime, sha, tensor_shapes
    fingerprint = verify_manifest(manifest, trusted_keys, revoked_ids)
    cfg = QwenM1Config().validate()
    spec = PartitionSpec(start, end, start == 0, end == 28).validate(cfg)
    if start == end:
        mismatch("plage Qwen vide")
    if (manifest["architecture"] != expected_architecture(cfg)
            or manifest["runtime_compatibility"] != runtime(cfg)
            or manifest["storage"] != {"container_format": "safetensors"}
            or manifest["activation_compression"] != {"outlier_channels": []}):
        mismatch("contrat M1 signé incompatible")
    selected, roles = [], []
    all_names = set()
    expected_boundary = [{"name": "residual_stream", "shape": ["tokens", cfg.d_model],
                          "dtype": "bf16", "role": "main"}]
    for part in manifest["partitions"]:
        pid, role = part["partition_id"], part["role"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", pid) or part.get("depends_on"):
            mismatch("nom de fichier ou dépendance M1 interdit")
        roles.append(role)
        bounds = part.get("layer_range")
        if role == "layers":
            a, b = bounds
            names = tensor_shapes(cfg, PartitionSpec(a, b))
            if a < start < b or a < end < b:
                mismatch("coupure au milieu d'une partition signée")
            take = start <= a and b <= end
            kv = (b - a) * 4 * 128 * 4
        else:
            if bounds is not None:
                mismatch("plage inattendue sur embedding ou tête")
            names = ({"embed_tokens.weight": (cfg.vocab_size, cfg.d_model)} if role == "embedding"
                     else {"lm_head.weight": (cfg.vocab_size, cfg.d_model), "norm.weight": (cfg.d_model,)})
            take = spec.has_embedding if role == "embedding" else spec.has_head
            kv = 0
        descriptors = sorted((t for t in manifest["tensors"] if t["partition_id"] == pid), key=lambda t: t["name"])
        expected = [{"name": n, "shape": list(shape), "dtype": "bf16", "partition_id": pid,
                     "quantization": {"method": "none"}} for n, shape in sorted(names.items())]
        desc = [[n, list(shape), "bf16"] for n, shape in sorted(names.items())]
        raw_size = sum(math.prod(s) * 2 for s in names.values())
        if (descriptors != expected or part["kv_bytes_per_token"] != kv
                or not raw_size < part["size_bytes"] <= raw_size + (1 << 20)
                or part["tensor_set_hash"] != sha(json.dumps(desc, separators=(",", ":")).encode())):
            mismatch("inventaire, taille ou budget KV M1 incompatible")
        for side, required in (("boundary_in", role != "embedding"), ("boundary_out", role != "output_head")):
            if part.get(side) != (expected_boundary if required else None):
                mismatch("frontière M1 incompatible")
        all_names.update(names)
        if take:
            selected.append((part, names))
    if roles.count("embedding") != 1 or roles.count("output_head") != 1:
        mismatch("embedding ou tête manquant")
    if all_names != set(tensor_shapes(cfg, PartitionSpec(0, 28, True, True))):
        mismatch("inventaire M1 incomplet")
    weights = sum(math.prod(t["shape"]) * 2 for t in manifest["tensors"])
    if (manifest["memory"]["weights_bytes"] != weights
            or manifest["memory"]["kv_bytes_per_token"] != 28 * 4 * 128 * 4):
        mismatch("budget global M1 incohérent")
    return fingerprint, selected


@contextmanager
def verified_partition(folder, part):
    """Vérifie chaque chunk pendant la copie privée, puis charge cette copie."""
    source = Path(folder) / (part["partition_id"] + ".safetensors")
    with tempfile.TemporaryDirectory(prefix="p2pinfer-signed-") as temp:
        dest = Path(temp) / "partition.safetensors"
        with source.open("rb") as src, dest.open("xb") as out:
            for i in range(len(part["chunk_hashes"])):
                data = src.read(part["chunk_size"])
                verify_partition_chunk(part, i, data)
                out.write(data)
            if src.read(1):
                mismatch("octets supplémentaires dans une partition M1")
        yield dest


def check_tensors(source, names):
    """Valide tout l'inventaire physique d'une partition avant le premier transfert."""
    if set(source.keys()) != set(names):
        mismatch("tenseurs physiques distincts de l'inventaire signé")
    for name, shape in names.items():
        view = source.get_slice(name)
        if view.get_shape() != list(shape) or view.get_dtype() != "BF16":
            mismatch("forme ou dtype physique distinct du manifeste")


def load_stage(folder, start, end, manifest, trusted_keys, revoked_ids=()):
    from safetensors import safe_open
    from .partitioner import hf_name
    from .qwen_m1 import empty_stage
    fingerprint, parts = validate(manifest, trusted_keys, start, end, revoked_ids)
    model = empty_stage(start, end, hf_config())
    state = {}
    try:
        for part, names in parts:
            with verified_partition(folder, part) as file:
                with safe_open(file, framework="pt", device="cpu") as src:
                    check_tensors(src, names)
                    for name in names:
                        local = hf_name(name).split(".")
                        if local[:2] == ["model", "layers"]:
                            local[2] = str(int(local[2]) - start)
                        state[".".join(local)] = src.get_tensor(name).to("cuda")
        model.load_state_dict(state, assign=True)
    except torch.cuda.OutOfMemoryError:
        raise ManifestError(ErrorCode.E_NO_CAPACITY, "VRAM insuffisante pour M1 signé") from None
    return model.eval(), fingerprint
