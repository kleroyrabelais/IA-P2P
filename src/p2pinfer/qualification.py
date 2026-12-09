"""Qualification de nœud : test à réponse connue (KAT) signé (CDC §5.7, §16.3, §16.4 (f)).

Référence KAT (signée Ed25519 par un éditeur de confiance, forme canonique du manifeste,
champ ``signatures`` exclu) : modèle minuscule à poids normatifs (``kat_state_dict``),
partition de référence ``[1, 3)``, tenseur d'entrée fixe, sortie attendue (octets + sha256),
classe numérique visée et tolérance.

Résultat de qualification : signé par la clé de l'agent (nœud), horodaté, expire après 24 h,
**non transférable** (lié à la clé publique du nœud qui le présente). Un échec place le nœud
en quarantaine : ``is_admissible`` est faux tant qu'un nouveau KAT n'a pas réussi.

Poids normatifs (``p2pinfer/kat-weights/v1``) : pour chaque tenseur (ordre de nom), octets
``sha256(b"p2pinfer/kat/v1\\x00" || nom || 0x00 || u32_le(c))``, c = 0, 1, ..., lus en int8
``v`` borné à [-127, 127] ; normes : ``1 + (v >> 4) / 128`` ; autres :
``v / 128 * 2**-ceil(log2(fan_in) / 2)``. Toutes ces valeurs sont exactes en bfloat16.
Entrée : ``x[i, j] = (((i * d + j) * 37) % 255 - 127) / 64`` (exacte en bfloat16), 4 positions.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import hashlib
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

import numpy as np
import torch
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from p2pinfer import manifest as mf
from p2pinfer.engine import EngineAdapter, TorchReferenceEngine, tensor_sha256
from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.model import SUPPORTED_DTYPES, ModelConfig, PartitionSpec, full_tensor_shapes

KAT_VERSION = 1
QUALIFICATION_VERSION = 1
KAT_REFERENCE_TYPE = "p2pinfer/kat-reference/v1"
QUALIFICATION_TYPE = "p2pinfer/qualification/v1"
WEIGHTS_GENERATOR = "p2pinfer/kat-weights/v1"
WEIGHTS_DOMAIN = b"p2pinfer/kat/v1\x00"
DEFAULT_VALIDITY = timedelta(hours=24)
CLOCK_SKEW = timedelta(minutes=5)
KAT_TOKENS = 4
MAX_KAT_TENSOR_BYTES = 1 << 24
MAX_KAT_OUTPUTS = 16
_TIME_FMT = "%Y-%m-%dT%H:%M:%SZ"

KAT_CONFIGS: dict[str, ModelConfig] = {
    "float32": ModelConfig(n_layers=4, d_model=64, max_context=32, dtype="float32"),
    "bfloat16": ModelConfig(n_layers=4, d_model=64, max_context=32, dtype="bfloat16"),
}
KAT_PARTITION = PartitionSpec(1, 3)
# Tolérances provisoires (à remplacer par le plancher de bruit mesuré × 2, §16.3)
KAT_TOLERANCE = {"float32": 1e-4, "bfloat16": 0.0625}

QUALIFIED = "qualified"
QUARANTINE = "quarantine"
EXPIRED = "expired"
REJECTED = "rejected"

_TORCH_DTYPES = {**SUPPORTED_DTYPES, "int64": torch.int64}
_REF_KEYS = {"type", "kat_version", "numerical_class", "model", "weights", "partition", "input",
             "output", "tolerance", "signatures"}
_RESULT_KEYS = {"type", "qualification_version", "node_public_key", "kat_reference", "kat_class",
                "numerical_class", "engine_numerical_class", "output_sha256", "match",
                "max_abs_error", "passed", "status", "reason", "issued_at", "expires_at", "signature"}


def _err(code: ErrorCode, msg: str) -> P2PError:
    return P2PError(code, msg)


def _fmt(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime(_TIME_FMT)


def _parse_time(v: Any) -> datetime:
    if not isinstance(v, str):
        raise _err(ErrorCode.E_MALFORMED, "horodatage invalide")
    try:
        return datetime.strptime(v, _TIME_FMT).replace(tzinfo=timezone.utc)
    except ValueError:
        raise _err(ErrorCode.E_MALFORMED, "horodatage invalide") from None


def _check_now(now: Any) -> datetime:
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise _err(ErrorCode.E_INTERNAL, "now doit être un datetime avec fuseau")
    return now


def _canonical(obj: Mapping[str, Any], exclude: str) -> bytes:
    return mf.canonical_bytes({k: v for k, v in obj.items() if k != exclude})


def public_key_hex(key: Ed25519PrivateKey | Ed25519PublicKey | bytes) -> str:
    """Clé publique brute (hex) d'une clé privée Ed25519 ou d'une clé publique (objet ou 32 octets)."""
    if isinstance(key, Ed25519PrivateKey):
        key = key.public_key()
    pub = mf._public_key(key)
    return pub.public_bytes(Encoding.Raw, PublicFormat.Raw).hex()


# --------------------------------------------------------------------------- données normatives


def _hash_bytes(name: str, n: int) -> bytes:
    out, c = bytearray(), 0
    while len(out) < n:
        out += hashlib.sha256(WEIGHTS_DOMAIN + name.encode() + b"\x00" + c.to_bytes(4, "little")).digest()
        c += 1
    return bytes(out[:n])


def kat_state_dict(cfg: ModelConfig) -> dict[str, torch.Tensor]:
    """Poids normatifs du modèle KAT (indépendants de tout générateur aléatoire de bibliothèque)."""
    cfg.validate()
    out: dict[str, torch.Tensor] = {}
    for name, shape in sorted(full_tensor_shapes(cfg).items()):
        n = math.prod(shape)
        v = np.clip(np.frombuffer(_hash_bytes(name, n), dtype=np.int8).astype(np.int64), -127, 127)
        if name.endswith("norm.weight"):
            vals = 1.0 + (v >> 4).astype(np.float64) / 128.0
        else:
            k = -(-(int(shape[-1]) - 1).bit_length() // 2)  # ceil(log2(fan_in) / 2)
            vals = v.astype(np.float64) / 128.0 * 2.0 ** -k
        out[name] = torch.from_numpy(vals.reshape(shape)).to(cfg.torch_dtype)
    return out


def kat_input(cfg: ModelConfig, spec: PartitionSpec, tokens: int = KAT_TOKENS) -> dict[str, torch.Tensor]:
    """Paquet de frontière d'entrée normatif de la partition."""
    if spec.has_embedding:
        return {"token_ids": (torch.arange(tokens, dtype=torch.int64) * 7 + 3) % cfg.vocab_size}
    d = cfg.d_model
    k = (np.arange(tokens * d, dtype=np.int64) * 37) % 255 - 127
    x = torch.from_numpy((k.astype(np.float64) / 64.0).reshape(tokens, d))
    return {"residual_stream": x.to(cfg.torch_dtype)}


def _tensor_json(name: str, t: torch.Tensor) -> dict:
    dtype = next(k for k, v in _TORCH_DTYPES.items() if v == t.dtype)
    raw = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return {"name": name, "dtype": dtype, "shape": list(t.shape), "hex": raw.hex()}


def _tensor_from_json(d: Any) -> tuple[str, torch.Tensor]:
    """Décode un tenseur non fiable (dtype, forme et taille vérifiés avant allocation)."""
    if not isinstance(d, Mapping) or set(d) != {"name", "dtype", "shape", "hex"}:
        raise _err(ErrorCode.E_MALFORMED, "tenseur KAT mal formé")
    name, dtype, shape, data = d["name"], d["dtype"], d["shape"], d["hex"]
    if not isinstance(name, str) or dtype not in _TORCH_DTYPES or not isinstance(data, str):
        raise _err(ErrorCode.E_MALFORMED, "tenseur KAT mal formé")
    if (not isinstance(shape, list) or not 1 <= len(shape) <= 4
            or not all(isinstance(s, int) and not isinstance(s, bool) and 1 <= s <= MAX_KAT_TENSOR_BYTES
                       for s in shape)):
        raise _err(ErrorCode.E_MALFORMED, "forme de tenseur KAT invalide")
    dt = _TORCH_DTYPES[dtype]
    nbytes = math.prod(shape) * torch.empty((), dtype=dt).element_size()
    if nbytes > MAX_KAT_TENSOR_BYTES or len(data) != 2 * nbytes:
        raise _err(ErrorCode.E_MALFORMED, "taille de tenseur KAT incohérente")
    try:
        raw = bytearray(bytes.fromhex(data))
    except ValueError:
        raise _err(ErrorCode.E_MALFORMED, "hex invalide") from None
    return name, torch.frombuffer(raw, dtype=dt).clone().reshape(shape)


def _spec_json(spec: PartitionSpec) -> dict:
    return dataclasses.asdict(spec)


# --------------------------------------------------------------------------- référence KAT


def load_kat_engine(dtype: str, spec: PartitionSpec = KAT_PARTITION) -> TorchReferenceEngine:
    """Moteur dédié chargé avec la partition KAT (aucune session de production touchée)."""
    if dtype not in KAT_CONFIGS:
        raise _err(ErrorCode.E_UNSUPPORTED, f"pas de KAT pour le dtype {dtype!r}")
    cfg = KAT_CONFIGS[dtype]
    e = TorchReferenceEngine()
    e.load_partition(cfg, spec, kat_state_dict(cfg))
    return e


def build_kat_reference(dtype: str, publisher_key: Ed25519PrivateKey | bytes, key_id: str,
                        *, engine: TorchReferenceEngine | None = None) -> dict:
    """Construit et signe la référence KAT d'une classe numérique (exécution sur ``engine``)."""
    e = engine if engine is not None else load_kat_engine(dtype)
    p = e.partition
    if p is None or p.config != KAT_CONFIGS.get(dtype):
        raise _err(ErrorCode.E_INVALID_STATE, "moteur non chargé avec la partition KAT")
    inp = kat_input(p.config, p.spec)
    r = e.self_test(kat_input=inp)
    ref = {
        "type": KAT_REFERENCE_TYPE,
        "kat_version": KAT_VERSION,
        "numerical_class": e.kat_class(),
        "model": dataclasses.asdict(p.config),
        "weights": {"generator": WEIGHTS_GENERATOR, "sha256": p.weights_sha256},
        "partition": _spec_json(p.spec),
        "input": _tensor_json(*next(iter(inp.items()))),
        "output": {"sha256": r.sha256,
                   "tensors": [_tensor_json(k, r.outputs[k]) for k in sorted(r.outputs)]},
        "tolerance": {"max_abs": KAT_TOLERANCE[dtype]},
    }
    return mf.sign_manifest(ref, publisher_key, key_id, validate=False)


def verify_kat_reference(reference: Any, trusted_keys: Mapping[str, Ed25519PublicKey | bytes]) -> str:
    """Vérifie structure et signature d'une référence non fiable ; retourne son empreinte hex."""
    if not isinstance(trusted_keys, Mapping):
        raise _err(ErrorCode.E_INTERNAL, "trusted_keys doit être un dictionnaire")
    if not isinstance(reference, Mapping) or set(reference) != _REF_KEYS:
        raise _err(ErrorCode.E_MALFORMED, "référence KAT mal formée")
    if reference["type"] != KAT_REFERENCE_TYPE or reference["kat_version"] != KAT_VERSION:
        raise _err(ErrorCode.E_VERSION, "version de référence KAT non supportée")
    sigs = reference["signatures"]
    if not isinstance(sigs, list) or not sigs:
        raise _err(ErrorCode.E_UNTRUSTED, "référence KAT non signée")
    payload = _canonical(reference, "signatures")
    ok = False
    for s in sigs:
        if not isinstance(s, Mapping) or s.get("algorithm") != "Ed25519" or not isinstance(s.get("key_id"), str):
            raise _err(ErrorCode.E_MALFORMED, "signature de référence mal formée")
        if s["key_id"] not in trusted_keys:
            continue
        try:
            raw = base64.b64decode(s.get("signature", ""), validate=True)
            mf._public_key(trusted_keys[s["key_id"]]).verify(raw, payload)
        except (InvalidSignature, binascii.Error, TypeError, ValueError):
            raise _err(ErrorCode.E_UNTRUSTED, f"signature invalide pour {s['key_id']!r}") from None
        ok = True
    if not ok:
        raise _err(ErrorCode.E_UNTRUSTED, "aucune signature d'une clé de confiance")
    return hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------- exécution


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _reference_payload(reference: Mapping[str, Any]) -> tuple:
    """Valide (avant toute exécution) classe, tolérance, entrée et sortie d'une référence signée."""
    kat_cls, tol = reference["numerical_class"], reference["tolerance"]
    if (not isinstance(kat_cls, str) or not kat_cls or not isinstance(tol, Mapping)
            or set(tol) != {"max_abs"}
            or not isinstance(tol["max_abs"], (int, float)) or isinstance(tol["max_abs"], bool)
            or not 0 <= tol["max_abs"] < math.inf):
        raise _err(ErrorCode.E_MALFORMED, "référence KAT mal formée")
    out_ref = reference["output"]
    if (not isinstance(out_ref, Mapping) or set(out_ref) != {"sha256", "tensors"}
            or not _is_hex64(out_ref["sha256"]) or not isinstance(out_ref["tensors"], list)
            or not 1 <= len(out_ref["tensors"]) <= MAX_KAT_OUTPUTS):
        raise _err(ErrorCode.E_MALFORMED, "sortie de référence mal formée")
    in_name, in_tensor = _tensor_from_json(reference["input"])
    expected: dict[str, torch.Tensor] = {}
    for t in out_ref["tensors"]:
        name, x = _tensor_from_json(t)
        if name in expected:
            raise _err(ErrorCode.E_MALFORMED, "tenseur de sortie dupliqué")
        expected[name] = x
    if tensor_sha256(expected) != out_ref["sha256"]:
        raise _err(ErrorCode.E_MALFORMED, "référence KAT incohérente (empreinte ≠ tenseurs)")
    return kat_cls, float(tol["max_abs"]), in_name, in_tensor, expected, out_ref["sha256"]


def _compare(out: Mapping[str, torch.Tensor], expected: Mapping[str, torch.Tensor]) -> float | None:
    """Écart absolu max avec la sortie de référence ; None si structure différente ou non finie."""
    if set(expected) != set(out):
        return None
    worst = 0.0
    for k, ref in expected.items():
        got = out[k]
        if got.dtype != ref.dtype or got.shape != ref.shape:
            return None
        diff = (got.to(torch.float64) - ref.to(torch.float64)).abs()
        if not torch.isfinite(diff).all():
            return None
        worst = max(worst, float(diff.max()) if diff.numel() else 0.0)
    return worst


def run_kat(engine: EngineAdapter, partition: PartitionSpec, reference: Mapping[str, Any],
            trusted_keys: Mapping[str, Ed25519PublicKey | bytes], now: datetime,
            node_key: Ed25519PrivateKey | bytes, *, validity: timedelta = DEFAULT_VALIDITY) -> dict:
    """Exécute le KAT et retourne un résultat signé par le nœud (§5.7).

    Une référence non fiable ou falsifiée lève ``E_UNTRUSTED`` / ``E_MALFORMED`` (aucune
    qualification possible). Tout autre échec produit un résultat signé en quarantaine.
    """
    now = _check_now(now)
    if not isinstance(validity, timedelta) or not timedelta(0) < validity <= DEFAULT_VALIDITY:
        raise _err(ErrorCode.E_INTERNAL, "validité hors ]0, 24 h]")
    priv = mf._private_key(node_key)
    ref_fp = verify_kat_reference(reference, trusted_keys)
    kat_cls, tol, in_name, in_tensor, expected, expected_sha = _reference_payload(reference)

    digest, worst, match, reason = None, None, "mismatch", None
    try:
        p = getattr(engine, "partition", None)
        cls = engine.kat_class() if hasattr(engine, "kat_class") else engine.numerical_class()
        if not isinstance(partition, PartitionSpec) or _spec_json(partition) != reference["partition"]:
            reason = "partition différente de la référence"
        elif p is None or p.spec != partition:
            reason = "partition de référence non chargée"
        elif dataclasses.asdict(p.config) != reference["model"]:
            reason = "configuration de modèle différente"
        elif reference["weights"] != {"generator": WEIGHTS_GENERATOR, "sha256": p.weights_sha256}:
            reason = "poids KAT différents"
        elif cls != kat_cls:
            reason = "classe numérique déclarée non démontrable par cette référence"
        else:
            r = engine.self_test(expected_sha, kat_input={in_name: in_tensor})
            digest = r.sha256
            if r.passed is True and digest == expected_sha:
                match, worst = "bitwise", 0.0
            else:
                worst = _compare(r.outputs or {}, expected)
                if worst is not None and worst <= tol:
                    match = "tolerance"
                else:
                    reason = "sortie hors tolérance"
    except P2PError as e:
        reason = f"erreur moteur {e.code.value}"
    passed = match != "mismatch"
    result = {
        "type": QUALIFICATION_TYPE,
        "qualification_version": QUALIFICATION_VERSION,
        "node_public_key": public_key_hex(priv),
        "kat_reference": ref_fp,
        "kat_class": kat_cls,
        "numerical_class": kat_cls if passed else None,
        "engine_numerical_class": engine.numerical_class(),
        "output_sha256": digest,
        "match": match,
        "max_abs_error": worst,
        "passed": passed,
        "status": QUALIFIED if passed else QUARANTINE,
        "reason": reason,
        "issued_at": _fmt(now),
        "expires_at": _fmt(now + validity),
    }
    result["signature"] = base64.b64encode(priv.sign(_canonical(result, "signature"))).decode("ascii")
    return result


# --------------------------------------------------------------------------- vérification


def verify_qualification(result: Any, presenter_public_key: Ed25519PublicKey | bytes) -> None:
    """Authenticité et non-transférabilité : signé par la clé du nœud qui le présente.

    ``presenter_public_key`` est la clé authentifiée par le transport du pair présentateur.
    """
    if not isinstance(result, Mapping) or set(result) != _RESULT_KEYS:
        raise _err(ErrorCode.E_MALFORMED, "résultat de qualification mal formé")
    if result["type"] != QUALIFICATION_TYPE or result["qualification_version"] != QUALIFICATION_VERSION:
        raise _err(ErrorCode.E_VERSION, "version de qualification non supportée")
    if result["node_public_key"] != public_key_hex(presenter_public_key):
        raise _err(ErrorCode.E_UNTRUSTED, "résultat d'un autre nœud (non transférable)")
    try:
        sig = base64.b64decode(result["signature"], validate=True)
        node_pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(result["node_public_key"]))
        node_pub.verify(sig, _canonical(result, "signature"))
    except (InvalidSignature, binascii.Error, TypeError, ValueError):
        raise _err(ErrorCode.E_UNTRUSTED, "signature de qualification invalide") from None
    passed = result["passed"]
    if not isinstance(passed, bool) or result["status"] != (QUALIFIED if passed else QUARANTINE):
        raise _err(ErrorCode.E_MALFORMED, "statut de qualification incohérent")
    # Cohérence sémantique : une signature valide ne suffit pas à rendre un résultat cohérent
    kat_cls = result["kat_class"]
    if (not isinstance(kat_cls, str) or not kat_cls or not _is_hex64(result["kat_reference"])
            or not isinstance(result["engine_numerical_class"], str)
            or (result["reason"] is not None and not isinstance(result["reason"], str))):
        raise _err(ErrorCode.E_MALFORMED, "résultat de qualification mal formé")
    err = result["max_abs_error"]
    if passed:
        ok = (result["match"] in ("bitwise", "tolerance") and result["numerical_class"] == kat_cls
              and _is_hex64(result["output_sha256"]) and result["reason"] is None
              and isinstance(err, (int, float)) and not isinstance(err, bool) and 0 <= err < math.inf
              and (result["match"] != "bitwise" or err == 0))
    else:
        ok = result["match"] == "mismatch" and result["numerical_class"] is None
    if not ok:
        raise _err(ErrorCode.E_MALFORMED, "résultat de qualification incohérent")


def qualification_state(result: Any, now: datetime,
                        presenter_public_key: Ed25519PublicKey | bytes, *,
                        trusted_references: Mapping[str, str] | None = None,
                        require_bitwise: bool = False) -> str:
    """Renvoie ``rejected``, ``expired``, ``quarantine`` ou ``qualified``.

    Quand ``trusted_references`` est fourni (empreinte → classe numérique), le résultat
    doit correspondre à une référence connue. Si ``require_bitwise`` est vrai, un KAT
    réussi dans la tolérance est rejeté par la politique d'admission.
    """
    now = _check_now(now)
    if not isinstance(require_bitwise, bool):
        raise _err(ErrorCode.E_INTERNAL, "require_bitwise doit être un booléen")
    try:
        verify_qualification(result, presenter_public_key)
        issued, expires = _parse_time(result["issued_at"]), _parse_time(result["expires_at"])
    except P2PError:
        return REJECTED
    if trusted_references is not None:
        if not isinstance(trusted_references, Mapping):
            raise _err(ErrorCode.E_INTERNAL, "trusted_references doit être un dictionnaire")
        if trusted_references.get(result["kat_reference"]) != result["kat_class"]:
            return REJECTED
    if expires - issued > DEFAULT_VALIDITY or expires <= issued or now + CLOCK_SKEW < issued:
        return REJECTED  # validité auto-prolongée ou résultat daté du futur
    if now >= expires:
        return EXPIRED
    if not result["passed"]:
        return QUARANTINE
    if require_bitwise and result["match"] != "bitwise":
        return REJECTED
    return QUALIFIED


def is_admissible(result: Any, now: datetime, presenter_public_key: Ed25519PublicKey | bytes, *,
                  trusted_references: Mapping[str, str] | None = None,
                  require_bitwise: bool = False) -> bool:
    """Indique si le KAT satisfait la politique de ``qualification_state``."""
    state = qualification_state(result, now, presenter_public_key,
                                trusted_references=trusted_references, require_bitwise=require_bitwise)
    return state == QUALIFIED


def demonstrated_class(result: Any, now: datetime,
                       presenter_public_key: Ed25519PublicKey | bytes, *,
                       trusted_references: Mapping[str, str] | None = None,
                       require_bitwise: bool = False) -> str | None:
    """Renvoie la classe numérique démontrée selon la politique de ``qualification_state``."""
    ok = is_admissible(result, now, presenter_public_key, trusted_references=trusted_references,
                       require_bitwise=require_bitwise)
    return result["numerical_class"] if ok else None
