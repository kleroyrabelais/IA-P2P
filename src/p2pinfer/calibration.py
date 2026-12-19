"""T-072. Calibration CPU du modèle dev. Clé de test publique uniquement."""
from dataclasses import dataclass
import hashlib
import json
import math

import torch
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .devmodel import DEV_KEY_SEED, dev_manifest, dev_public_key, dev_trusted_keys, verify_for_stage
from .engine import Phase as EnginePhase, TorchReferenceEngine
from .errors import ErrorCode, ProtocolError
from .manifest import manifest_fingerprint
from .model import ModelConfig, PartitionSpec, init_state_dict
from .prefill_codec import MixedProfile, decode_prefill, encode_prefill
from .protocol import Phase

CFG = ModelConfig(dtype="bfloat16", max_context=512)
SEED = 72
CUT = 3
ROWS = CFG.max_context
MAX_KL = 0.0001
MAX_DELTA = 0.25
DOMAIN = b"p2pinfer/dev/MX01/v1\0"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def corpus(seed):
    # Le vocabulaire dev tient sur un octet.
    return tuple(hashlib.shake_256(f"t072/{seed}/{i}".encode()).digest(ROWS + 1)
                 for i in range(4))


def check_split(train, control):
    for group in (train, control):
        if (type(group) is not tuple or len(group) != 4
                or any(type(x) is not bytes or len(x) != ROWS + 1 for x in group)):
            raise ProtocolError(ErrorCode.E_MALFORMED, "corpus invalide")
    if len({x[:-1] for x in train + control}) != 8:
        raise ProtocolError(ErrorCode.E_MALFORMED, "recouvrement des entrées")


def stage(seed, spec):
    manifest = dev_manifest(CFG, seed)
    _, weights = verify_for_stage(manifest, dev_trusted_keys(), CFG, spec,
                                  init_state_dict(CFG, seed))
    engine = TorchReferenceEngine()
    engine.load_partition(CFG, spec, weights)
    return engine


def forward(engine, **inputs):
    engine.kv_reserve("calibration", ROWS)
    try:
        return engine.forward("calibration", inputs, 0, EnginePhase.PREFILL)
    finally:
        engine.kv_release("calibration")


def residual(engine, sample):
    ids = torch.tensor(list(sample[:-1]), dtype=torch.long)
    return forward(engine, token_ids=ids)["residual_stream"]


def identity(seed, cut):
    if type(cut) is not int or not 0 < cut < CFG.n_layers:
        raise ProtocolError(ErrorCode.E_MALFORMED, "coupure invalide")
    manifest = dev_manifest(CFG, seed)
    return dict(version=1, codec="MX01", model=manifest["model_id"],
                revision=manifest["model_revision"], manifest_sha256=manifest_fingerprint(manifest),
                boundary=cut, width=CFG.d_model, max_kl=MAX_KL, max_delta_ppl=MAX_DELTA,
                positions=4 * ROWS, train_sha256=hashlib.sha256(b"".join(corpus(0))).hexdigest(),
                control_sha256=hashlib.sha256(b"".join(corpus(1))).hexdigest())


@dataclass(frozen=True)
class Verified:
    profile: MixedProfile
    digest: bytes
    kl: float
    delta_ppl: float

    @property
    def passed(self):
        return self.kl < MAX_KL and self.delta_ppl < MAX_DELTA


def verify_dev(report, seed=SEED, cut=CUT):
    """Entrée locale JSON. Le réseau ne transporte que le condensat."""
    expected = identity(seed, cut)
    try:
        data = report["profile"]
        signature = report["signature"]
        if type(signature) is not str or len(signature) != 128:
            raise ValueError
        body = DOMAIN + canonical(data)
        Ed25519PublicKey.from_public_bytes(dev_public_key()).verify(bytes.fromhex(signature), body)
        fields = {"channels", "kl", "ppl", "raw_ppl"}
        if (set(data) != set(expected) | fields
                or canonical({k: data[k] for k in expected}) != canonical(expected)
                or type(data["channels"]) is not list or len(data["channels"]) != 4):
            raise ValueError
        for key in ("kl", "ppl", "raw_ppl"):
            v = data[key]
            if type(v) not in (int, float) or not math.isfinite(v) or not (0 if key == "kl" else 1) <= v <= 1e99:
                raise ValueError
        profile = MixedProfile(data["manifest_sha256"], cut, CFG.d_model, tuple(data["channels"]))
        return Verified(profile, hashlib.sha256(body).digest(), data["kl"],
                        abs(data["ppl"] - data["raw_ppl"]))
    except (InvalidSignature, KeyError, TypeError, ValueError, OverflowError, RecursionError):
        raise ProtocolError(ErrorCode.E_MANIFEST_MISMATCH, "profil dev incompatible ou signature invalide") from None


def calibrate(seed=SEED, cut=CUT):
    data = identity(seed, cut)
    train, control = corpus(0), corpus(1)
    check_split(train, control)
    first = stage(seed, PartitionSpec(0, cut, has_embedding=True))
    last = stage(seed, PartitionSpec(cut, CFG.n_layers, has_head=True))
    peaks = torch.stack([residual(first, s).abs().amax(0) for s in train]).amax(0)
    channels = sorted(peaks.argsort(descending=True, stable=True)[:4].tolist())
    profile = MixedProfile(data["manifest_sha256"], cut, CFG.d_model, tuple(channels))
    kl = raw_loss = loss = 0.0
    for sample in control:
        x = residual(first, sample)
        wire = encode_prefill(x, profile, phase=Phase.PREFILL)
        y = decode_prefill(wire, profile, rows=ROWS, phase=Phase.PREFILL)
        logp, logq = [forward(last, residual_stream=t)["logits"].double().log_softmax(-1)
                      for t in (x, y)]
        target = torch.tensor(list(sample[1:]), dtype=torch.long)
        kl += (logp.exp() * (logp - logq)).sum().item()
        raw_loss -= logp[torch.arange(ROWS), target].sum().item()
        loss -= logq[torch.arange(ROWS), target].sum().item()
    n = data["positions"]
    data.update(channels=channels, kl=kl/n, raw_ppl=math.exp(raw_loss/n), ppl=math.exp(loss/n))
    key = Ed25519PrivateKey.from_private_bytes(DEV_KEY_SEED)
    return dict(profile=data, signature=key.sign(DOMAIN + canonical(data)).hex())
