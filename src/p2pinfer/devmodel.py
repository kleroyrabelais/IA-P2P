"""Manifeste signé du petit modèle de référence (CDC §6.3, §6.4, §2.7).

Découpage : une partition ``embedding``, une partition ``layers`` par couche
(``layer-0000`` = ``[0, 1)``, ...) et une partition ``output_head`` ; toute plage
``[start, end)`` d'un worker est donc une union de partitions du manifeste, et l'empreinte
ne dépend pas de la coupure. Tête liée : ``output_head`` dépend de ``embedding``.

Sérialisation d'une partition (racine Merkle) : tenseurs triés par nom, octets bruts
little-endian contigus du dtype natif (bf16 = bits bruts), concaténés ; chunks de
``CHUNK_SIZE`` octets.

ATTENTION : ``DEV_KEY_SEED`` est une CLÉ DE DÉVELOPPEMENT PUBLIQUE. Elle ne DOIT JAMAIS
figurer dans une liste de clés de confiance de production.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from datetime import datetime
from functools import lru_cache
from typing import Any, Mapping, Optional

import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from p2pinfer.engine import ENGINE_NAME, ENGINE_VERSION
from p2pinfer.errors import ErrorCode, ManifestError
from p2pinfer.manifest import (
    chunk_hashes, manifest_fingerprint, merkle_root, sign_manifest, verify_manifest,
    verify_partition_chunk,
)
from p2pinfer.model import ModelConfig, PartitionSpec, full_tensor_shapes, init_state_dict, partition_tensor_shapes

# --- CLÉ DE DÉVELOPPEMENT PUBLIQUE (DEV-ONLY, JAMAIS EN PRODUCTION) ---
DEV_KEY_ID = "p2pinfer-dev-key"
DEV_KEY_SEED = bytes.fromhex("de7e" * 16)

DEV_ISSUED_AT = "2026-01-01T00:00:00Z"
DEV_EXPIRES_AT = "2036-01-01T00:00:00Z"
CHUNK_SIZE = 64 * 1024
EMBEDDING_ID = "embedding"
HEAD_ID = "output-head"
_DTYPE_TAG = {"float32": "f32", "bfloat16": "bf16"}


def _mismatch(msg: str) -> ManifestError:
    return ManifestError(ErrorCode.E_MANIFEST_MISMATCH, msg)


def _sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def layer_partition_id(i: int) -> str:
    return f"layer-{i:04d}"


def dev_public_key(seed: bytes = DEV_KEY_SEED) -> bytes:
    pub = Ed25519PrivateKey.from_private_bytes(seed).public_key()
    return pub.public_bytes(Encoding.Raw, PublicFormat.Raw)


def dev_trusted_keys() -> dict[str, bytes]:
    """Liste de confiance de développement : la seule clé de dev."""
    return {DEV_KEY_ID: dev_public_key()}


def numerical_class_slug(cfg: ModelConfig) -> str:
    """Classe numérique au format du manifeste (``runtime_compatibility``)."""
    return f"{ENGINE_NAME}-{ENGINE_VERSION}-cpu-{cfg.dtype}"


# --------------------------------------------------------------------------- sérialisation


def tensor_bytes(t: torch.Tensor) -> bytes:
    """Octets bruts little-endian d'un tenseur dense CPU."""
    t = t.detach().to("cpu").contiguous()
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
    if sys.byteorder != "little":  # pragma: no cover - plateformes big-endian
        raise ManifestError(ErrorCode.E_UNSUPPORTED, "hôte big-endian non supporté")
    return raw


def serialize_partition(weights: Mapping[str, torch.Tensor], names: list[str]) -> bytes:
    """Sérialisation normative d'une partition : noms triés, octets concaténés."""
    out = bytearray()
    for name in sorted(names):
        out += tensor_bytes(weights[name])
    return bytes(out)


def _partition_layout(cfg: ModelConfig) -> list[tuple[str, str, Optional[tuple[int, int]], list[str]]]:
    """(partition_id, rôle, plage, noms de tenseurs) dans l'ordre de la chaîne."""
    emb = [EMBEDDING_ID, "embedding", None, ["embed_tokens.weight"]]
    layers = []
    for i in range(cfg.n_layers):
        names = sorted(partition_tensor_shapes(cfg, PartitionSpec(i, i + 1)))
        layers.append((layer_partition_id(i), "layers", (i, i + 1), names))
    head = ["norm.weight"] + ([] if cfg.tie_embeddings else ["lm_head.weight"])
    return [tuple(emb)] + layers + [(HEAD_ID, "output_head", None, head)]  # type: ignore[list-item]


# --------------------------------------------------------------------------- construction


def expected_architecture(cfg: ModelConfig) -> dict:
    return {
        "family": "transformer-decoder-dense", "layers": cfg.n_layers, "hidden_size": cfg.d_model,
        "num_attention_heads": cfg.n_heads, "num_kv_heads": cfg.n_kv_heads, "head_dim": cfg.head_dim,
        "vocab_size": cfg.vocab_size, "max_context": cfg.max_context, "intermediate_size": cfg.ffn_dim,
        "rope_theta": float(cfg.rope_theta), "norm_eps": float(cfg.norm_eps),
    }


def _boundary(cfg: ModelConfig) -> list:
    return [{"name": "residual_stream", "shape": ["tokens", cfg.d_model], "dtype": _DTYPE_TAG[cfg.dtype],
             "role": "main"}]


def build_dev_manifest(cfg: ModelConfig, seed: int,
                       weights: Optional[Mapping[str, torch.Tensor]] = None) -> dict:
    """Manifeste NON signé, conforme au schéma, racines Merkle calculées sur les poids réels."""
    cfg.validate()
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < (1 << 63):
        raise ManifestError(ErrorCode.E_MALFORMED, "graine de poids hors [0, 2^63)")
    if weights is None:
        weights = init_state_dict(cfg, seed)
    tag = _DTYPE_TAG[cfg.dtype]
    itemsize = torch.empty((), dtype=cfg.torch_dtype).element_size()
    kv_layer = 2 * cfg.n_kv_heads * cfg.head_dim * itemsize
    shapes = full_tensor_shapes(cfg)
    partitions, tensors = [], []
    for pid, role, rng, names in _partition_layout(cfg):
        data = serialize_partition(weights, names)
        hashes = chunk_hashes(data, CHUNK_SIZE)
        desc = [[n, list(shapes[n]), tag] for n in sorted(names)]
        p: dict[str, Any] = {
            "partition_id": pid, "role": role,
            "tensor_set_hash": _sha(json.dumps(desc, separators=(",", ":")).encode()),
            "merkle_root": merkle_root(hashes), "chunk_size": CHUNK_SIZE, "chunk_hashes": hashes,
            "size_bytes": len(data), "kv_bytes_per_token": kv_layer if role == "layers" else 0,
        }
        if rng is not None:
            p["layer_range"] = list(rng)
        if role in ("layers", "output_head"):
            p["boundary_in"] = _boundary(cfg)
        if role in ("layers", "embedding"):
            p["boundary_out"] = _boundary(cfg)
        if role == "output_head" and cfg.tie_embeddings:
            p["depends_on"] = [EMBEDDING_ID]
        partitions.append(p)
        tensors += [{"name": n, "shape": list(shapes[n]), "dtype": tag, "quantization": {"method": "none"},
                     "partition_id": pid} for n in sorted(names)]
    weights_bytes = sum(p["size_bytes"] for p in partitions)
    return {
        "manifest_schema_version": 1,
        "model_id": f"p2pinfer-dev/{cfg.architecture}",
        "model_revision": f"seed-{seed}.{cfg.dtype}",
        "publisher": "p2pinfer dev (cle de developpement publique)",
        "license": {"id": "LicenseRef-p2pinfer-dev", "usage_constraints": ["dev-only"]},
        "architecture": expected_architecture(cfg),
        "storage": {"container_format": "safetensors"},
        "tensors": tensors,
        "tokenizer": {
            "files_sha256": _sha(b"p2pinfer-dev:sans-tokenizer"),
            "chat_template": {"kind": "declarative-precompiled", "sha256": _sha(b"p2pinfer-dev:sans-gabarit")},
            "kat_token_ids_sha256": _sha(b"p2pinfer-dev:sans-kat"),
        },
        "partitions": partitions,
        "runtime_compatibility": [{
            "engine": ENGINE_NAME, "version_range": f"=={ENGINE_VERSION}", "backend": "cpu",
            "numerical_class": numerical_class_slug(cfg), "native_boundary_dtype": tag,
        }],
        "activation_compression": {"outlier_channels": []},
        "memory": {"weights_bytes": weights_bytes, "kv_bytes_per_token": kv_layer * cfg.n_layers,
                   "buffers_bytes": cfg.max_context * cfg.d_model * itemsize * 4, "margin_bytes": 1 << 20},
        "issued_at": DEV_ISSUED_AT,
        "expires_at": DEV_EXPIRES_AT,
    }


@lru_cache(maxsize=16)
def _cached_signed(cfg: ModelConfig, seed: int) -> dict:
    return sign_manifest(build_dev_manifest(cfg, seed), DEV_KEY_SEED, DEV_KEY_ID)


def dev_manifest(cfg: ModelConfig, seed: int) -> dict:
    """Manifeste signé par la clé de développement (copie indépendante)."""
    return copy.deepcopy(_cached_signed(cfg, seed))


def dev_fingerprint(cfg: ModelConfig, seed: int) -> str:
    return manifest_fingerprint(_cached_signed(cfg, seed))


# --------------------------------------------------------------------------- vérification


def check_architecture(manifest: Mapping[str, Any], cfg: ModelConfig) -> None:
    """Le manifeste décrit exactement ``cfg`` (architecture, tenseurs, dtype natif)."""
    if manifest["architecture"] != expected_architecture(cfg):
        raise _mismatch("architecture du manifeste différente de la configuration")
    tag = _DTYPE_TAG[cfg.dtype]
    got = {t["name"]: (tuple(t["shape"]), t["dtype"]) for t in manifest["tensors"]}
    want = {n: (s, tag) for n, s in full_tensor_shapes(cfg).items()}
    if got != want:
        raise _mismatch("liste de tenseurs du manifeste différente du modèle")
    if not any(r["native_boundary_dtype"] == tag and r["engine"] == ENGINE_NAME
               for r in manifest["runtime_compatibility"]):
        raise _mismatch("aucune compatibilité moteur / dtype natif")


def required_partitions(manifest: Mapping[str, Any], spec: PartitionSpec) -> list[Mapping[str, Any]]:
    """Partitions du manifeste nécessaires à ``spec`` (dépendances incluses)."""
    by_id = {p["partition_id"]: p for p in manifest["partitions"]}
    need: list[str] = []
    for p in manifest["partitions"]:
        role = p["role"]
        if (role == "embedding" and spec.has_embedding) or (role == "output_head" and spec.has_head) or (
                role == "layers" and spec.start <= p["layer_range"][0] and p["layer_range"][1] <= spec.end):
            need.append(p["partition_id"])
    for pid in list(need):
        need += [d for d in by_id[pid].get("depends_on", []) if d not in need]
    return [by_id[pid] for pid in need]


def verify_partition_weights(manifest: Mapping[str, Any], cfg: ModelConfig, spec: PartitionSpec,
                             weights: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Vérifie chaque chunk des partitions requises AVANT exécution (§6.4) ; rend le sous-ensemble vérifié.

    Chaque tenseur est lu UNE fois et copié : les octets hachés sont exactement ceux rendus
    (pas de fenêtre entre vérification et chargement, même si ``weights`` est paresseux ou partagé).
    """
    tag = _DTYPE_TAG[cfg.dtype]
    names_by_part: dict[str, list[str]] = {}
    for t in manifest["tensors"]:
        names_by_part.setdefault(t["partition_id"], []).append(t["name"])
    covered: set[str] = set()
    snap: dict[str, torch.Tensor] = {}
    for p in required_partitions(manifest, spec):
        names = names_by_part.get(p["partition_id"], [])
        for t in manifest["tensors"]:
            if t["partition_id"] != p["partition_id"] or t["name"] in snap:
                continue
            w = weights.get(t["name"])
            if not isinstance(w, torch.Tensor) or tuple(w.shape) != tuple(t["shape"]) \
                    or w.dtype != cfg.torch_dtype or tag != t["dtype"]:
                raise _mismatch(f"tenseur {t['name']!r} absent ou de forme/dtype différent")
            if w.layout is not torch.strided or w.device.type != "cpu" or w.is_quantized:
                raise ManifestError(ErrorCode.E_UNSUPPORTED, f"tenseur {t['name']!r} non dense ou hors CPU")
            snap[t["name"]] = w.detach().clone(memory_format=torch.contiguous_format)
        data = serialize_partition(snap, names)
        if len(data) != p["size_bytes"]:
            raise _mismatch(f"taille de la partition {p['partition_id']!r} différente")
        cs = p["chunk_size"]
        mv = memoryview(data)
        for i in range(len(p["chunk_hashes"])):
            verify_partition_chunk(p, i, mv[i * cs:(i + 1) * cs])
        if merkle_root(p["chunk_hashes"]) != p["merkle_root"]:
            raise _mismatch("racine Merkle incohérente")
        covered.update(names)
    needed = partition_tensor_shapes(cfg, spec)
    if not set(needed) <= covered:
        raise _mismatch("tenseurs requis non couverts par le manifeste")
    return {n: snap[n] for n in needed}


def verify_for_stage(manifest: Any, trusted_keys: Mapping[str, Any], cfg: ModelConfig, spec: PartitionSpec,
                     weights: Mapping[str, torch.Tensor], *, revoked_ids: Any = (),
                     now: Optional[datetime] = None) -> tuple[str, dict[str, torch.Tensor]]:
    """Signature et validité, puis architecture, puis Merkle des poids : (empreinte, poids vérifiés)."""
    fp = verify_manifest(manifest, trusted_keys, revoked_ids, now)
    check_architecture(manifest, cfg)
    return fp, verify_partition_weights(manifest, cfg, spec, weights)


__all__ = [
    "DEV_KEY_ID", "DEV_KEY_SEED", "CHUNK_SIZE", "build_dev_manifest", "dev_manifest", "dev_fingerprint",
    "dev_public_key", "dev_trusted_keys", "check_architecture", "required_partitions",
    "verify_partition_weights", "verify_for_stage", "serialize_partition", "numerical_class_slug",
    "layer_partition_id",
]
