"""T-058. Codec BF16 de laboratoire, hors négociation et protocole public."""
from dataclasses import dataclass
import hashlib
import math
import re
import struct

import numpy as np
import torch

from .errors import ErrorCode, ProtocolError
from .protocol import DEFAULT_LIMITS, Phase

MAX_BYTES = DEFAULT_LIMITS.max_tensor_bytes
MAX_WIDTH = 65536
MIN_BYTES = 64 << 10
HEADER = struct.Struct("<4s32sII")
MAGIC = b"MX01"


def _require(ok, message, code=ErrorCode.E_MALFORMED):
    if not ok:
        raise ProtocolError(code, message)


@dataclass(frozen=True)
class MixedProfile:
    manifest_sha256: str
    boundary: int
    width: int
    outliers: tuple[int, ...]

    def __post_init__(self):
        _require(type(self.manifest_sha256) is str and len(self.manifest_sha256) == 64
                 and re.fullmatch("[0-9a-f]{64}", self.manifest_sha256), "empreinte invalide")
        _require(type(self.boundary) is int and 0 < self.boundary <= 65535, "frontière invalide")
        _require(type(self.width) is int and 1 <= self.width <= MAX_WIDTH, "largeur invalide")
        _require(type(self.outliers) is tuple and len(self.outliers) < self.width, "canaux invalides")
        last = -1
        for i in self.outliers:
            _require(type(i) is int and last < i < self.width, "canaux non canoniques")
            last = i

    def digest(self):
        params = struct.pack("<HI", self.boundary, self.width)
        channels = np.asarray(self.outliers, dtype="<u2").tobytes()
        return hashlib.sha256(MAGIC + bytes.fromhex(self.manifest_sha256) + params + channels).digest()


def _size(profile, rows):
    _require(type(profile) is MixedProfile, "profil requis")
    _require(type(rows) is int and 1 <= rows <= DEFAULT_LIMITS.max_dim, "nombre de positions invalide")
    raw = rows * profile.width * 2
    packed = HEADER.size + rows * (4 + profile.width + len(profile.outliers))
    _require(max(raw, packed) <= MAX_BYTES, "tenseur hors budget", ErrorCode.E_LIMIT)
    return raw, packed


def _blocks(profile, rows):
    step = MAX_WIDTH // profile.width
    for start in range(0, rows, step):
        yield slice(start, min(start + step, rows))


def _layout(buf, profile, rows):
    channels = np.asarray(profile.outliers, dtype=np.intp)
    kept = np.ones(profile.width, dtype=bool)
    kept[channels] = False
    scales = np.frombuffer(buf, "<f4", rows, HEADER.size)
    offset = HEADER.size + 4 * rows
    n = rows * (profile.width - len(channels))
    quant = np.frombuffer(buf, "i1", n, offset).reshape(rows, -1)
    extra = np.frombuffer(buf, "<f2", rows * len(channels), offset + n).reshape(rows, -1)
    return kept, channels, scales, quant, extra


def encode_prefill(x, profile, *, phase):
    _require(phase is Phase.PREFILL, "Prefill uniquement", ErrorCode.E_UNSUPPORTED)
    _require(isinstance(x, torch.Tensor) and x.ndim == 2 and x.device.type == "cpu"
             and x.dtype == torch.bfloat16 and x.layout == torch.strided, "matrice BF16 CPU requise")
    rows, width = x.shape
    _, size = _size(profile, rows)
    _require(width == profile.width, "largeur différente du profil")
    buf = bytearray(size)
    HEADER.pack_into(buf, 0, MAGIC, profile.digest(), rows, width)
    kept, channels, scales, quant, extra = _layout(buf, profile, rows)
    for block in _blocks(profile, rows):
        data = x[block].detach().float().numpy()
        _require(np.isfinite(data).all(), "entrée non finie")
        side = data[:, channels]
        _require((np.abs(side) <= 65504).all(), "canal hors FP16", ErrorCode.E_LIMIT)
        extra[block] = side
        normal = data[:, kept]
        maximum = np.max(np.abs(normal), axis=1)
        scale = np.where(maximum == 0, np.float32(1), maximum / np.float32(127))
        _require((scale > 0).all(), "échelle non représentable", ErrorCode.E_LIMIT)
        scales[block] = scale
        quant[block] = np.rint(normal / scale[:, None]).clip(-127, 127).astype(np.int8)
    return bytes(buf)


def decode_prefill(payload, profile, *, rows, phase):
    _require(phase is Phase.PREFILL, "Prefill uniquement", ErrorCode.E_UNSUPPORTED)
    _, size = _size(profile, rows)
    _require(type(payload) is bytes and len(payload) == size, "taille du flux mixte incorrecte")
    _require(HEADER.unpack_from(payload) == (MAGIC, profile.digest(), rows, profile.width),
             "profil ou forme inattendus", ErrorCode.E_MANIFEST_MISMATCH)
    kept, channels, scales, quant, extra = _layout(payload, profile, rows)
    for block in _blocks(profile, rows):
        s = scales[block]
        _require(np.isfinite(s).all() and (s > 0).all()
                 and (s <= np.float32(torch.finfo(torch.bfloat16).max / 127)).all(),
                 "échelle invalide")
        _require((quant[block] != -128).all() and np.isfinite(extra[block]).all(), "données invalides")
    result = torch.empty((rows, profile.width), dtype=torch.bfloat16)
    for block in _blocks(profile, rows):
        data = np.empty((len(scales[block]), profile.width), dtype=np.float32)
        data[:, kept] = quant[block] * scales[block, None]
        data[:, channels] = extra[block]
        result[block].copy_(torch.from_numpy(data))
    return result


def prefer_mixed(profile, rows, *, phase, link_bps, encode_ms, decode_ms,
                 kl, delta_ppl, max_kl, max_delta_ppl):
    """Décision pour un profil déjà calibré. Les durées incluent les copies."""
    raw, packed = _size(profile, rows)
    _require(phase is Phase.PREFILL or phase is Phase.DECODE, "phase inconnue")
    _require(type(link_bps) is int and 0 < link_bps <= 2**63 - 1, "débit invalide")
    for number in (encode_ms, decode_ms, kl, delta_ppl, max_kl, max_delta_ppl):
        _require(type(number) in (float, int) and 0 <= number <= 1e100 and math.isfinite(number),
                 "mesure ou seuil invalide")
    return (phase is Phase.PREFILL and raw >= MIN_BYTES and bool(profile.outliers)
            and kl < max_kl and delta_ppl < max_delta_ppl
            and (encode_ms + decode_ms) * link_bps < (raw - packed) * 8000)
