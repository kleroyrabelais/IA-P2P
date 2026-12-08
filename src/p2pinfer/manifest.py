"""Manifeste de modèle signé (CDC §6.1–§6.4, §6.6, §2.7, §12.6, annexe A).

Forme canonique (signature et empreinte) :
  JSON, clés triées, séparateurs ``,`` et ``:`` sans espace, UTF-8 sans échappement ASCII,
  NaN/Infinity interdits, champ ``signatures`` exclu. Les nombres flottants suivent la
  représentation ``repr`` de Python (plus courte représentation aller-retour) ; une autre
  implémentation DOIT reproduire ces octets (voir ``conformance/manifests``).

Merkle :
  - chunks de taille fixe (``chunk_size``, défaut 4 Mio), le dernier peut être plus court ;
  - feuille = ``sha256(chunk)`` (c'est la valeur listée dans ``chunk_hashes``) ;
  - nœud interne = ``sha256(0x01 || gauche || droite)`` (préfixe de séparation de domaine) ;
  - nœud impair en fin de niveau : il est **promu** tel quel au niveau supérieur
    (jamais dupliqué, ce qui évite l'ambiguïté de type CVE-2012-2459) ;
  - un seul chunk : la racine est le hash de ce chunk.

Révocation : ``revoked_ids`` contient des empreintes (hex ou ``sha256:hex``) ou des
identifiants ``model_id@model_revision``.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from jsonschema import Draft202012Validator, validators
from jsonschema.exceptions import best_match

from p2pinfer.errors import ErrorCode, ManifestError

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_CHUNK_SIZE = 4 * 1024 * 1024
MAX_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_NESTING_DEPTH = 32
SIDE_TENSOR_MAX_RATIO = 0.25  # §2.7
FORBIDDEN_KEYS = frozenset({"trust_remote_code"})
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "manifest.schema.json"

_TIME_FMT = "%Y-%m-%dT%H:%M:%SZ"
# Caractères de contrôle C0/DEL interdits dans toute chaîne/clé : le ``$`` des motifs
# du schéma (re.search Python) accepte sinon un ``\n`` final (``org/model\n``).
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_NODE_PREFIX = b"\x01"
_DTYPE_BITS = {
    "f32": 32, "f16": 16, "bf16": 16, "f8_e4m3": 8, "f8_e5m2": 8,
    "i64": 64, "i32": 32, "i16": 16, "i8": 8, "u8": 8, "i4": 4, "u4": 4,
}


def _malformed(msg: str) -> ManifestError:
    return ManifestError(ErrorCode.E_MALFORMED, msg)


# --------------------------------------------------------------------------- chargement


def load_manifest(data: bytes, max_bytes: int = MAX_MANIFEST_BYTES) -> dict:
    """Décode un manifeste JSON non fiable (taille bornée, clés dupliquées refusées)."""
    if not isinstance(data, (bytes, bytearray)):
        raise _malformed("manifest must be bytes")
    if len(data) > max_bytes:
        raise ManifestError(ErrorCode.E_LIMIT, f"manifest larger than {max_bytes} bytes")

    def _pairs(pairs: list[tuple[str, Any]]) -> dict:
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise _malformed(f"duplicate key {k!r}")
            out[k] = v
        return out

    def _no_constant(name: str) -> Any:
        raise _malformed(f"non-finite number {name}")

    def _finite_float(text: str) -> float:
        val = float(text)
        if not math.isfinite(val):  # ex. 1e999 -> inf
            raise _malformed("non-finite number")
        return val

    try:
        text = bytes(data).decode("utf-8")
        obj = json.loads(text, object_pairs_hook=_pairs, parse_constant=_no_constant,
                         parse_float=_finite_float)
    except ManifestError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise _malformed(f"invalid JSON: {exc.__class__.__name__}") from None
    if not isinstance(obj, dict):
        raise _malformed("manifest must be a JSON object")
    return obj


# --------------------------------------------------------------------------- canonique


def canonical_bytes(manifest: Mapping[str, Any]) -> bytes:
    """Octets canoniques signés : tout le manifeste sauf ``signatures``."""
    if not isinstance(manifest, Mapping):
        raise _malformed("manifest must be an object")
    body = {k: v for k, v in manifest.items() if k != "signatures"}
    try:
        text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise _malformed(f"not canonicalizable: {exc.__class__.__name__}") from None
    return text.encode("utf-8")


def manifest_fingerprint(manifest: Mapping[str, Any]) -> str:
    """Empreinte sha256 (hex) de la forme canonique, indépendante des signatures."""
    return hashlib.sha256(canonical_bytes(manifest)).hexdigest()


# --------------------------------------------------------------------------- schéma


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    try:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ManifestError(ErrorCode.E_INTERNAL, f"schema not found: {SCHEMA_PATH}") from exc
    Draft202012Validator.check_schema(schema)
    # « integer » strict : 10.0 refusé (pas de cast silencieux ni d'ambiguïté canonique).
    checker = Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", lambda _c, v: isinstance(v, int) and not isinstance(v, bool))
    strict = validators.extend(Draft202012Validator, type_checker=checker)
    return strict(schema)


def _scan_forbidden(obj: Any, depth: int = 0, path: str = "$") -> None:
    """Refuse toute clé interdite (``trust_remote_code``) et tout caractère de contrôle."""
    if depth > MAX_NESTING_DEPTH:
        raise _malformed("manifest nesting too deep")
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise _malformed(f"non-string key at {path}")
            if _CONTROL_CHARS.search(k):
                raise _malformed(f"control character in key at {path}")
            if k.lower().replace("-", "_") in FORBIDDEN_KEYS:
                raise _malformed(f"forbidden key {k!r} at {path}")
            _scan_forbidden(v, depth + 1, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _scan_forbidden(v, depth + 1, f"{path}[{i}]")
    elif isinstance(obj, str):
        if _CONTROL_CHARS.search(obj):
            raise _malformed(f"control character in string at {path}")


def _parse_time(value: str) -> datetime:
    try:
        return datetime.strptime(value, _TIME_FMT).replace(tzinfo=timezone.utc)
    except ValueError:
        raise _malformed(f"invalid UTC timestamp {value!r}") from None


def validate_manifest(manifest: Any) -> None:
    """Validation structurelle (schéma) puis sémantique. Lève ``ManifestError(E_MALFORMED)``."""
    if not isinstance(manifest, Mapping):
        raise _malformed("manifest must be an object")
    _scan_forbidden(manifest)
    err = best_match(_validator().iter_errors(manifest))
    if err is not None:
        loc = "/".join(str(p) for p in err.absolute_path) or "<root>"
        raise _malformed(f"schema violation at {loc}: {err.validator}")
    _check_semantics(manifest)


# --------------------------------------------------------------------------- sémantique


def _check_semantics(m: Mapping[str, Any]) -> None:
    arch = m["architecture"]
    n_layers = arch["layers"]
    if arch["num_kv_heads"] > arch["num_attention_heads"] or \
            arch["num_attention_heads"] % arch["num_kv_heads"] != 0:
        raise _malformed("num_attention_heads must be a multiple of num_kv_heads")
    if any(c >= arch["hidden_size"] for c in m["activation_compression"]["outlier_channels"]):
        raise _malformed("outlier channel out of range of hidden_size")
    if _parse_time(m["issued_at"]) >= _parse_time(m["expires_at"]):
        raise _malformed("issued_at must precede expires_at")

    parts = m["partitions"]
    ids = [p["partition_id"] for p in parts]
    if len(set(ids)) != len(ids):
        raise _malformed("duplicate partition_id")
    id_set = set(ids)
    for p in parts:
        for dep in p.get("depends_on", []):
            if dep not in id_set or dep == p["partition_id"]:
                raise _malformed(f"invalid dependency {dep!r} in {p['partition_id']!r}")
        _check_chunks(p)
    _check_acyclic(parts)

    names = [t["name"] for t in m["tensors"]]
    if len(set(names)) != len(names):
        raise _malformed("duplicate tensor name")
    for t in m["tensors"]:
        if t["partition_id"] not in id_set:
            raise _malformed(f"tensor {t['name']!r} references unknown partition")

    by_role: dict[str, list] = {"layers": [], "embedding": [], "output_head": []}
    for p in parts:
        by_role[p["role"]].append(p)
    if len(by_role["embedding"]) > 1 or len(by_role["output_head"]) > 1:
        raise _malformed("at most one embedding and one output_head partition")
    layers = by_role["layers"]
    if not layers:
        raise _malformed("no layers partition")
    _check_tiling(layers, n_layers)

    native = {r["native_boundary_dtype"] for r in m["runtime_compatibility"]}
    chain = by_role["embedding"] + sorted(layers, key=lambda p: p["layer_range"][0]) \
        + by_role["output_head"]
    for p in chain:
        for side in ("boundary_in", "boundary_out"):
            if side in p:
                _check_packet(p[side], native, f"{p['partition_id']}.{side}")
    for prev, nxt in zip(chain, chain[1:]):
        if prev["boundary_out"] != nxt["boundary_in"]:
            raise _malformed(
                f"boundary mismatch between {prev['partition_id']!r} and {nxt['partition_id']!r}")


def _check_acyclic(parts: list) -> None:
    """Le graphe ``depends_on`` doit être acyclique (tri topologique de Kahn)."""
    deps = {p["partition_id"]: set(p.get("depends_on", [])) for p in parts}
    users: dict[str, list[str]] = {pid: [] for pid in deps}
    for pid, ds in deps.items():
        for d in ds:
            users[d].append(pid)
    pending = {pid: len(ds) for pid, ds in deps.items()}
    ready = [pid for pid, n in pending.items() if n == 0]
    seen = 0
    while ready:
        pid = ready.pop()
        seen += 1
        for u in users[pid]:
            pending[u] -= 1
            if pending[u] == 0:
                ready.append(u)
    if seen != len(deps):
        raise _malformed("dependency cycle in partitions.depends_on")


def _check_tiling(layers: list, n_layers: int) -> None:
    """Les plages [start, end) des partitions ``layers`` pavent exactement [0, layers)."""
    for p in layers:
        start, end = p["layer_range"]
        if not start < end:
            raise _malformed(f"empty or inverted layer_range in {p['partition_id']!r}")
        if end > n_layers:
            raise _malformed(f"layer_range beyond architecture.layers in {p['partition_id']!r}")
    expected = 0
    for p in sorted(layers, key=lambda p: p["layer_range"][0]):
        start, end = p["layer_range"]
        if start != expected:
            kind = "gap" if start > expected else "overlap"
            raise _malformed(f"layer {kind} at layer {expected} ({p['partition_id']!r})")
        expected = end
    if expected != n_layers:
        raise _malformed(f"layers [{expected}, {n_layers}) not covered")


def _check_chunks(p: Mapping[str, Any]) -> None:
    n = -(-p["size_bytes"] // p["chunk_size"])
    if len(p["chunk_hashes"]) != n:
        raise _malformed(f"chunk count mismatch in {p['partition_id']!r}")
    if merkle_root(p["chunk_hashes"]) != p["merkle_root"]:
        raise _malformed(f"merkle_root inconsistent with chunk_hashes in {p['partition_id']!r}")


def _volume(t: Mapping[str, Any]) -> tuple[int, dict[str, int]]:
    """Volume symbolique en bits : (coefficient, {symbole: exposant})."""
    coef = _DTYPE_BITS[t["dtype"]]
    syms: dict[str, int] = {}
    for d in t["shape"]:
        if isinstance(d, str):
            syms[d] = syms.get(d, 0) + 1
        else:
            coef *= d
    return coef, syms


def _check_packet(packet: Sequence[Mapping[str, Any]], native: set, where: str) -> None:
    """Paquet de frontière (§2.7) : un seul tenseur principal, annexes ≤ 25 % du principal.

    Le ratio annexes/principal est majoré sur toutes les valeurs des dimensions symboliques
    (≥ 1) : si un annexe a un exposant symbolique supérieur au principal, il est non borné
    (refus) ; sinon chaque terme décroît avec les symboles et le maximum est atteint à 1.
    """
    if len({t["name"] for t in packet}) != len(packet):
        raise _malformed(f"duplicate boundary tensor name in {where}")
    mains = [t for t in packet if t["role"] == "main"]
    if len(mains) != 1:
        raise _malformed(f"boundary packet {where} must have exactly one main tensor")
    main = mains[0]
    if main["dtype"] not in native:
        raise _malformed(f"main boundary dtype of {where} is not a native_boundary_dtype")
    main_coef, main_syms = _volume(main)
    side_bits = 0
    for t in packet:
        if t is main:
            continue
        coef, syms = _volume(t)
        if any(e > main_syms.get(s, 0) for s, e in syms.items()):
            raise _malformed(f"side tensor {t['name']!r} in {where} is unbounded vs main tensor")
        side_bits += coef
    if side_bits > SIDE_TENSOR_MAX_RATIO * main_coef:
        raise _malformed(f"side tensors exceed 25% of main tensor in {where} (§2.7)")


# --------------------------------------------------------------------------- signature


def _private_key(key: Ed25519PrivateKey | bytes) -> Ed25519PrivateKey:
    if isinstance(key, Ed25519PrivateKey):
        return key
    if isinstance(key, (bytes, bytearray)) and len(key) == 32:
        return Ed25519PrivateKey.from_private_bytes(bytes(key))
    raise ManifestError(ErrorCode.E_UNTRUSTED, "invalid Ed25519 private key")


def _public_key(key: Ed25519PublicKey | bytes) -> Ed25519PublicKey:
    if isinstance(key, Ed25519PublicKey):
        return key
    if isinstance(key, (bytes, bytearray)) and len(key) == 32:
        return Ed25519PublicKey.from_public_bytes(bytes(key))
    raise ManifestError(ErrorCode.E_UNTRUSTED, "invalid Ed25519 public key")


def sign_manifest(manifest: Mapping[str, Any], private_key: Ed25519PrivateKey | bytes,
                  key_id: str, *, validate: bool = True) -> dict:
    """Retourne une copie signée (signature existante du même ``key_id`` remplacée).

    ``validate=False`` sert uniquement au générateur de vecteurs invalides.
    """
    signed = copy.deepcopy(dict(manifest))
    sig = _private_key(private_key).sign(canonical_bytes(signed))
    others = [s for s in signed.get("signatures", []) if s.get("key_id") != key_id]
    signed["signatures"] = others + [{
        "algorithm": "Ed25519",
        "key_id": key_id,
        "signature": base64.b64encode(sig).decode("ascii"),
    }]
    if validate:
        validate_manifest(signed)
    return signed


def verify_manifest(manifest: Any, trusted_keys: Mapping[str, Ed25519PublicKey | bytes],
                    revoked_ids: Iterable[str] = (), now: datetime | None = None,
                    *, clock_skew: timedelta = timedelta(minutes=5)) -> str:
    """Vérifie un manifeste non fiable ; retourne son empreinte hex.

    Ordre : structure + sémantique (E_MALFORMED) → signatures (E_MANIFEST_MISMATCH si une
    signature d'une clé de confiance est fausse, E_UNTRUSTED si aucune clé de confiance) →
    validité temporelle et révocation (E_UNTRUSTED).
    """
    if now is None:
        now = datetime.now(timezone.utc)
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ManifestError(ErrorCode.E_INTERNAL, "now must be a timezone-aware datetime")
    if isinstance(revoked_ids, (str, bytes)):  # une chaîne serait itérée caractère par caractère
        raise ManifestError(ErrorCode.E_INTERNAL, "revoked_ids must be a collection of ids")
    if not isinstance(trusted_keys, Mapping):
        raise ManifestError(ErrorCode.E_INTERNAL, "trusted_keys must be a mapping")
    validate_manifest(manifest)

    key_ids = [s["key_id"] for s in manifest["signatures"]]
    if len(set(key_ids)) != len(key_ids):
        raise _malformed("duplicate signature key_id")
    payload = canonical_bytes(manifest)
    trusted_ok = False
    for s in manifest["signatures"]:
        if s["key_id"] not in trusted_keys:
            continue  # clé inconnue : ignorée, mais ne confère aucune confiance
        raw = base64.b64decode(s["signature"], validate=True)
        try:
            _public_key(trusted_keys[s["key_id"]]).verify(raw, payload)
        except InvalidSignature:
            raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH,
                                f"bad signature for key {s['key_id']!r}") from None
        trusted_ok = True
    if not trusted_ok:
        raise ManifestError(ErrorCode.E_UNTRUSTED, "no signature from a trusted key")

    if now >= _parse_time(manifest["expires_at"]):
        raise ManifestError(ErrorCode.E_UNTRUSTED, "manifest expired")
    if now + clock_skew < _parse_time(manifest["issued_at"]):
        raise ManifestError(ErrorCode.E_UNTRUSTED, "manifest not yet valid")

    fp = manifest_fingerprint(manifest)
    revoked = set(revoked_ids)
    if revoked & {fp, "sha256:" + fp, f"{manifest['model_id']}@{manifest['model_revision']}"}:
        raise ManifestError(ErrorCode.E_UNTRUSTED, "manifest revoked")
    return fp


# --------------------------------------------------------------------------- Merkle


def _h(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _raw(h: str) -> bytes:
    if not (isinstance(h, str) and h.startswith("sha256:") and len(h) == 71):
        raise _malformed("invalid sha256 hash string")
    try:
        return bytes.fromhex(h[7:])
    except ValueError:
        raise _malformed("invalid sha256 hash string") from None


def _check_chunk_size(chunk_size: int) -> None:
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise _malformed("chunk_size must be a positive integer")


def chunk_hashes(data: bytes, chunk_size: int = DEFAULT_CHUNK_SIZE) -> list[str]:
    """Hash sha256 de chaque chunk de taille fixe (le dernier peut être plus court)."""
    _check_chunk_size(chunk_size)
    if not data:
        raise _malformed("empty data has no chunks")
    mv = memoryview(data)
    return [_h(mv[i:i + chunk_size]) for i in range(0, len(mv), chunk_size)]


def file_chunk_hashes(path: str | os.PathLike, chunk_size: int = DEFAULT_CHUNK_SIZE) -> list[str]:
    """Comme ``chunk_hashes`` mais en flux depuis un fichier."""
    _check_chunk_size(chunk_size)
    out: list[str] = []
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            out.append(_h(chunk))
    if not out:
        raise _malformed("empty file has no chunks")
    return out


def merkle_root(hashes: Sequence[str]) -> str:
    """Racine Merkle binaire ; nœud impair promu (non dupliqué), nœud = sha256(0x01||g||d)."""
    if not hashes:
        raise _malformed("merkle tree needs at least one chunk")
    level = [_raw(h) for h in hashes]
    while len(level) > 1:
        nxt = [hashlib.sha256(_NODE_PREFIX + level[i] + level[i + 1]).digest()
               for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return "sha256:" + level[0].hex()


def verify_chunk(index: int, data: bytes, chunk_hashes: Sequence[str],
                 expected_len: int | None = None) -> None:
    """Vérifie un chunk AVANT écriture ou exécution (§6.4). Lève E_MANIFEST_MISMATCH."""
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(chunk_hashes):
        raise _malformed(f"chunk index {index!r} out of range")
    if expected_len is not None and len(data) != expected_len:
        raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH, f"chunk {index} has wrong length")
    if _h(data) != chunk_hashes[index]:
        raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH, f"chunk {index} hash mismatch")


def expected_chunk_len(partition: Mapping[str, Any], index: int) -> int:
    """Longueur attendue du chunk ``index`` d'une partition."""
    size, cs = partition["size_bytes"], partition["chunk_size"]
    n = -(-size // cs)
    if not 0 <= index < n:
        raise _malformed(f"chunk index {index!r} out of range")
    return cs if index < n - 1 else size - cs * (n - 1)


def verify_partition_chunk(partition: Mapping[str, Any], index: int, data: bytes) -> None:
    """Vérifie un chunk reçu (longueur et hash) contre la partition du manifeste."""
    verify_chunk(index, data, partition["chunk_hashes"], expected_chunk_len(partition, index))


def verify_file_against_partition(path: str | os.PathLike, partition: Mapping[str, Any]) -> None:
    """Vérifie un fichier complet : taille (avant lecture), chaque chunk, puis racine Merkle."""
    size = os.stat(path).st_size
    if size != partition["size_bytes"]:
        raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH, "file size differs from size_bytes")
    hashes = partition["chunk_hashes"]
    if merkle_root(hashes) != partition["merkle_root"]:
        raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH, "merkle_root mismatch")
    cs = partition["chunk_size"]
    _check_chunk_size(cs)
    with open(path, "rb") as f:
        for i in range(len(hashes)):
            verify_partition_chunk(partition, i, f.read(cs))
        if f.read(1):
            raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH, "file longer than declared")
