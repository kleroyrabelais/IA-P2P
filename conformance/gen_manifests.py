"""Générateur déterministe des vecteurs de conformité des manifestes (CDC §6.6, §16.4).

Usage : ``py conformance/gen_manifests.py [dossier_sortie]`` (défaut : conformance/manifests).

ATTENTION : les graines Ed25519 ci-dessous sont des CLÉS DE TEST PUBLIQUES, connues de tous.
Elles ne DOIVENT JAMAIS être placées dans une liste de clés d'éditeurs de production.

Données des partitions : octet i = (i + k) mod 251, k = indice de la règle (voir index.json).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat  # noqa: E402

from p2pinfer.manifest import (  # noqa: E402
    chunk_hashes, manifest_fingerprint, merkle_root, sign_manifest,
)

# --- CLÉS DE TEST UNIQUEMENT (TEST-ONLY, NE PAS UTILISER EN PRODUCTION) ---
TEST_ONLY_KEY_ID = "test-only-publisher-key"
TEST_ONLY_KEY_SEED = bytes.fromhex("7e57" * 16)  # "7e57" = "TEST", graine publique
TEST_ONLY_UNTRUSTED_KEY_ID = "test-only-untrusted-key"
TEST_ONLY_UNTRUSTED_SEED = bytes.fromhex("bad0" * 16)

NOW = "2027-01-01T00:00:00Z"
CHUNK = 1024
HIDDEN = 64


def pattern_bytes(n: int, k: int) -> bytes:
    """Données de test reproductibles : octet i = (i + k) mod 251."""
    return bytes((i + k) % 251 for i in range(n))


def public_hex(seed: bytes) -> str:
    pub = Ed25519PrivateKey.from_private_bytes(seed).public_key()
    return pub.public_bytes(Encoding.Raw, PublicFormat.Raw).hex()


def _sha(tag: str) -> str:
    import hashlib
    return "sha256:" + hashlib.sha256(tag.encode()).hexdigest()


def _residual() -> list:
    return [{"name": "residual_stream", "shape": ["tokens", HIDDEN], "dtype": "bf16", "role": "main"},
            {"name": "position_ids", "shape": ["tokens"], "dtype": "i64", "role": "position"}]


def _partition(pid: str, role: str, size: int, k: int, layer_range=None) -> dict:
    hashes = chunk_hashes(pattern_bytes(size, k), CHUNK)
    p = {
        "partition_id": pid, "role": role, "tensor_set_hash": _sha("tensors:" + pid),
        "merkle_root": merkle_root(hashes), "chunk_size": CHUNK, "chunk_hashes": hashes,
        "size_bytes": size, "kv_bytes_per_token": 0,
    }
    if role == "layers":
        p["layer_range"] = list(layer_range)
        p["kv_bytes_per_token"] = 2 * 2 * 2 * 16 * (layer_range[1] - layer_range[0])
    if role in ("layers", "output_head"):
        p["boundary_in"] = _residual()
    if role in ("layers", "embedding"):
        p["boundary_out"] = _residual()
    return p


def base_manifest() -> dict:
    parts = [
        _partition("embedding", "embedding", 2048, 0),
        _partition("block-0000-0002", "layers", 2500, 1, (0, 2)),
        _partition("block-0002-0004", "layers", 3000, 2, (2, 4)),
        _partition("output-head", "output_head", 1500, 3),
    ]
    tensors = [{"name": "model.embed_tokens.weight", "shape": [256, HIDDEN], "dtype": "bf16",
                "quantization": {"method": "none"}, "partition_id": "embedding"}]
    for layer in range(4):
        pid = "block-0000-0002" if layer < 2 else "block-0002-0004"
        tensors.append({"name": f"model.layers.{layer}.self_attn.q_proj.weight",
                        "shape": [HIDDEN, HIDDEN], "dtype": "u8",
                        "quantization": {"method": "Q8_0", "params": {"block_size": 32}},
                        "partition_id": pid})
    tensors.append({"name": "lm_head.weight", "shape": [256, HIDDEN], "dtype": "bf16",
                    "quantization": {"method": "none"}, "partition_id": "output-head"})
    return {
        "manifest_schema_version": 1,
        "model_id": "test-publisher/tiny-dense-4l",
        "model_revision": "rev-0001",
        "publisher": "test-publisher (TEST ONLY)",
        "license": {"id": "Apache-2.0", "usage_constraints": []},
        "architecture": {
            "family": "transformer-decoder-dense", "layers": 4, "hidden_size": HIDDEN,
            "num_attention_heads": 4, "num_kv_heads": 2, "head_dim": 16, "vocab_size": 256,
            "max_context": 512, "intermediate_size": 128, "rope_theta": 10000.0, "norm_eps": 1e-05,
        },
        "storage": {"container_format": "safetensors"},
        "tensors": tensors,
        "tokenizer": {
            "files_sha256": _sha("tokenizer-files"),
            "chat_template": {"kind": "declarative-precompiled", "sha256": _sha("chat-template")},
            "kat_token_ids_sha256": _sha("kat-token-ids"),
        },
        "partitions": parts,
        "runtime_compatibility": [{
            "engine": "p2pinfer-torch-ref", "version_range": ">=0.0.1,<0.1",
            "backend": "cpu", "numerical_class": "bf16-cpu-ref", "native_boundary_dtype": "bf16",
        }],
        "activation_compression": {"outlier_channels": [3, 17, 63]},
        "memory": {"weights_bytes": 9048, "kv_bytes_per_token": 512, "buffers_bytes": 4096,
                   "margin_bytes": 4096},
        "issued_at": "2026-12-01T00:00:00Z",
        "expires_at": "2027-12-01T00:00:00Z",
    }


def _signed(m: dict, seed: bytes = TEST_ONLY_KEY_SEED, key_id: str = TEST_ONLY_KEY_ID) -> dict:
    return sign_manifest(m, seed, key_id, validate=False)


def _mut(fn) -> dict:
    """Applique une mutation au manifeste de base puis signe (avec la clé de confiance)."""
    m = base_manifest()
    fn(m)
    return _signed(m)


def _set_range(idx: int, rng: list):
    def f(m):
        m["partitions"][idx]["layer_range"] = rng
    return f


def build_cases() -> tuple[dict[str, dict], list[dict]]:
    """Retourne (fichiers {nom: manifeste}, entrées d'index)."""
    files: dict[str, dict] = {}
    index: list[dict] = []

    def add(name, manifest, expect, desc, revoked=()):
        files[name] = manifest
        index.append({"file": name, "expect": expect, "description": desc,
                      "revoked_ids": list(revoked)})

    valid = _signed(base_manifest())
    add("valid_full.json", valid, "ok", "embedding + 2 blocs + tête, signé, valide")

    def minimal(m):
        m["partitions"] = [_partition("block-0000-0004", "layers", 1024, 4, (0, 4))]
        m["tensors"] = [dict(m["tensors"][1], partition_id="block-0000-0004")]
    add("valid_minimal.json", _mut(minimal), "ok", "une seule partition couvrant [0, 4)")

    tampered = copy.deepcopy(valid)
    tampered["architecture"]["vocab_size"] = 257
    add("tampered_field.json", tampered, "E_MANIFEST_MISMATCH", "champ modifié après signature")

    tampered_sig = copy.deepcopy(valid)
    tampered_sig["partitions"][1]["chunk_hashes"][0] = _sha("x")
    tampered_sig["partitions"][1]["merkle_root"] = merkle_root(
        tampered_sig["partitions"][1]["chunk_hashes"])
    add("tampered_chunk_hash.json", tampered_sig, "E_MANIFEST_MISMATCH",
        "hash de chunk et racine recalculés sans re-signature")

    add("untrusted_key.json", _signed(base_manifest(), TEST_ONLY_UNTRUSTED_SEED,
                                      TEST_ONLY_UNTRUSTED_KEY_ID),
        "E_UNTRUSTED", "signé par une clé hors de la liste de confiance")
    add("expired.json", _mut(lambda m: m.update(expires_at="2026-12-31T00:00:00Z")),
        "E_UNTRUSTED", "expires_at antérieur à now")
    add("not_yet_valid.json", _mut(lambda m: m.update(issued_at="2027-02-01T00:00:00Z")),
        "E_UNTRUSTED", "issued_at postérieur à now")
    add("revoked.json", copy.deepcopy(valid), "E_UNTRUSTED", "empreinte présente dans la liste de révocation",
        revoked=[manifest_fingerprint(valid)])
    add("revoked_by_model.json", copy.deepcopy(valid), "E_UNTRUSTED", "model_id@revision révoqué",
        revoked=["test-publisher/tiny-dense-4l@rev-0001"])

    add("layer_gap.json", _mut(_set_range(2, [3, 4])), "E_MALFORMED", "trou : couche 2 non couverte")
    add("layer_overlap.json", _mut(_set_range(2, [1, 4])), "E_MALFORMED", "recouvrement sur la couche 1")
    add("layer_range_inverted.json", _mut(_set_range(2, [4, 2])), "E_MALFORMED", "start >= end")
    add("layer_range_beyond.json", _mut(_set_range(2, [2, 5])), "E_MALFORMED", "end > layers")

    def boundary_mismatch(m):
        m["partitions"][2]["boundary_in"][0]["shape"] = ["tokens", 32]
    add("boundary_mismatch.json", _mut(boundary_mismatch), "E_MALFORMED",
        "boundary_out du bloc 0 != boundary_in du bloc 1")

    def side_large(m):
        for p in m["partitions"]:
            for k in ("boundary_in", "boundary_out"):
                if k in p:
                    p[k].append({"name": "per_layer_emb", "shape": ["tokens", 17],
                                 "dtype": "bf16", "role": "side"})
    add("side_tensor_too_large.json", _mut(side_large), "E_MALFORMED",
        "tenseurs annexes > 25 % du principal (§2.7)")

    def side_unbounded(m):
        for p in m["partitions"]:
            for k in ("boundary_in", "boundary_out"):
                if k in p:
                    p[k].append({"name": "shared_kv", "shape": ["tokens", "tokens"],
                                 "dtype": "i32", "role": "side"})
    add("side_tensor_unbounded.json", _mut(side_unbounded), "E_MALFORMED",
        "annexe quadratique en tokens, non bornée")

    add("trust_remote_code_top.json", _mut(lambda m: m.update(trust_remote_code=False)),
        "E_MALFORMED", "clé trust_remote_code au premier niveau")

    def trc_nested(m):
        m["tensors"][1]["quantization"]["params"]["trust_remote_code"] = True
    add("trust_remote_code_nested.json", _mut(trc_nested), "E_MALFORMED",
        "clé trust_remote_code imbriquée")

    add("unknown_family.json", _mut(lambda m: m["architecture"].update(family="transformer")),
        "E_MALFORMED", "famille d'architecture non supportée par le MVP")
    add("schema_version_2.json", _mut(lambda m: m.update(manifest_schema_version=2)),
        "E_MALFORMED", "version de schéma inconnue")
    add("extra_property.json", _mut(lambda m: m.update(loader_hook="x")),
        "E_MALFORMED", "propriété non déclarée")
    add("missing_license.json", _mut(lambda m: m.pop("license")), "E_MALFORMED", "licence absente")
    add("jinja_template.json",
        _mut(lambda m: m["tokenizer"]["chat_template"].update(kind="jinja")),
        "E_MALFORMED", "gabarit Jinja brut refusé")
    add("pickle_container.json", _mut(lambda m: m["storage"].update(container_format="pickle")),
        "E_MALFORMED", "conteneur contenant du code")

    def bad_root(m):
        m["partitions"][1]["merkle_root"] = _sha("wrong-root")
    add("merkle_root_inconsistent.json", _mut(bad_root), "E_MALFORMED",
        "merkle_root ne correspond pas à chunk_hashes")

    def bad_count(m):
        m["partitions"][1]["size_bytes"] = 5000
    add("chunk_count_mismatch.json", _mut(bad_count), "E_MALFORMED",
        "nombre de chunks incompatible avec size_bytes")

    def bad_heads(m):
        m["architecture"]["num_kv_heads"] = 3
    add("kv_heads_not_divisor.json", _mut(bad_heads), "E_MALFORMED",
        "num_attention_heads non multiple de num_kv_heads")

    def two_main(m):
        for p in m["partitions"]:
            for k in ("boundary_in", "boundary_out"):
                if k in p:
                    p[k][1]["role"] = "main"
    add("two_main_tensors.json", _mut(two_main), "E_MALFORMED", "deux tenseurs principaux")

    return files, index


def merkle_vectors() -> list[dict]:
    out = []
    for k, (n, cs) in enumerate([(1, 1024), (1024, 1024), (2048, 1024), (2500, 1024),
                                 (5000, 1024), (7 * 1024 + 1, 1024)]):
        hashes = chunk_hashes(pattern_bytes(n, k), cs)
        out.append({"data_len": n, "pattern_k": k, "chunk_size": cs,
                    "chunk_hashes": hashes, "merkle_root": merkle_root(hashes)})
    return out


def _dump(obj) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def render() -> dict[str, bytes]:
    """Tous les fichiers à écrire : {nom: octets}."""
    files, cases = build_cases()
    out = {name: _dump(m) for name, m in files.items()}
    out["index.json"] = _dump({
        "manifest_schema_version": 1,
        "now": NOW,
        "data_rule": "byte[i] = (i + k) mod 251",
        "trusted_keys": {TEST_ONLY_KEY_ID: public_hex(TEST_ONLY_KEY_SEED)},
        "test_only_notice": "Clés de TEST publiques ; ne jamais faire confiance en production.",
        "cases": cases,
        "merkle_vectors": merkle_vectors(),
    })
    return out


def main(argv: list[str]) -> int:
    out_dir = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in render().items():
        (out_dir / name).write_bytes(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
