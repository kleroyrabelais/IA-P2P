"""Trame binaire d'activation, handshake et contrôle de flux (CDC §7.5, §7.6, Annexe B).

Format little-endian. Toute trame reçue est non fiable : les tailles annoncées sont vérifiées
contre ``Limits`` avant toute allocation, toute valeur inconnue est rejetée (``ProtocolError``).

Disposition d'une trame ::

    en-tête fixe (HEADER_SIZE = 60 octets)
      magic "P2PF" | version u8 | message_type u8 | flags u16 | session_id 16o
      operation_id u64 | sequence_id u64 | index u64 | phase u8 | tensor_count u8
      reserved u16 (=0) | body_length u64
    corps
      tenseurs * tensor_count :
        name_id u16 | dtype u8 | compression u8 | rank u8 | reserved u8 (=0)
        dims u64 * rank | payload_length u64 | payload
      [sampling_state]  (flag 0x1) : seed u64 | token_index u64 | draw_index u64
      [token_mask]      (flag 0x2) : n_bits u32 | ceil(n_bits/8) octets
      [contrôle]        (flag 0x4) : length u32 | corps HELLO / CREDIT / ERROR / SESSION_OPEN / SESSION_ACK
      [checksum]        (flag 0x8) : CRC32 u32 de tous les octets précédents

Corps SESSION_OPEN (§2.6, §8.8, §9.6 ; session_id = celui de l'en-tête, non nul) ::

    max_context u32 | output_option u8 | privacy u8 | top_k u32 | seed u64
    temperature f64 | top_p f64 | min_p f64 | repetition_penalty f64
    presence_penalty f64 | frequency_penalty f64        (bits IEEE-754 exacts, finis)
    manifest_sha256 32o | n_bias u32 | (token_id u32 | valeur f64) * n_bias (ids strictement croissants)
    numeric_class (u16 + UTF-8)

Corps SESSION_ACK : max_context u32 (contexte réservé sur toute la chaîne).
"""

from __future__ import annotations

import asyncio
import math
import struct
import threading
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Awaitable, Callable, Optional, Union

import numpy as np

from p2pinfer.errors import ErrorCode, ProtocolError

MAGIC = b"P2PF"
PROTOCOL_VERSION = 1
SUPPORTED_VERSIONS = frozenset({1})


class MessageType(IntEnum):
    ACTIVATION = 1
    CANCEL = 2
    ACK = 3
    ERROR = 4
    HEARTBEAT = 5
    KV_CONTROL = 6
    JOURNAL = 7
    RECEIPT = 8
    HELLO = 9
    CREDIT = 10
    SESSION_OPEN = 11
    SESSION_ACK = 12


class Phase(IntEnum):
    NONE = 0  # messages hors flux d'activation
    PREFILL = 1
    DECODE = 2
    SPECULATIVE = 3


class DType(IntEnum):
    F16 = 1
    BF16 = 2
    F32 = 3
    I32 = 4
    I64 = 5

    @property
    def itemsize(self) -> int:
        return _ITEMSIZE[self]

    @property
    def is_float(self) -> bool:
        return self in (DType.F16, DType.BF16, DType.F32)


_ITEMSIZE = {DType.F16: 2, DType.BF16: 2, DType.F32: 4, DType.I32: 4, DType.I64: 8}


class OutputOption(IntEnum):
    """Option de frontière de sortie (§9.5)."""

    A = 1
    B = 2
    C = 3
    D = 4


class PrivacyProfile(IntEnum):
    """Niveau de confidentialité demandé (§12.4)."""

    PUBLIC = 1
    PRIVATE = 2
    TRUSTED = 3
    LOCAL = 4


class Compression(IntEnum):
    NONE = 0
    INT8_MIXED = 1
    FP8 = 2


class Flags(IntEnum):
    SAMPLING = 0x1
    TOKEN_MASK = 0x2
    CONTROL = 0x4
    CHECKSUM = 0x8


_KNOWN_FLAGS = 0xF

# Identifiants filaires des codes d'erreur : table figée (changer = changer de version).
ERROR_CODE_IDS: dict[ErrorCode, int] = {
    ErrorCode.E_VERSION: 1,
    ErrorCode.E_MANIFEST_MISMATCH: 2,
    ErrorCode.E_NUMERIC_CLASS: 3,
    ErrorCode.E_UNTRUSTED: 4,
    ErrorCode.E_NO_CAPACITY: 5,
    ErrorCode.E_BACKPRESSURE: 6,
    ErrorCode.E_CANCELLED: 7,
    ErrorCode.E_INTERNAL: 8,
    ErrorCode.E_MALFORMED: 9,
    ErrorCode.E_LIMIT: 10,
    ErrorCode.E_UNSUPPORTED: 11,
    ErrorCode.E_INVALID_STATE: 12,
    ErrorCode.E_PEER_LOST: 13,
}
_ERROR_CODE_BY_ID = {v: k for k, v in ERROR_CODE_IDS.items()}

_HEADER = struct.Struct("<4sBBH16sQQQBBHQ")
HEADER_SIZE = _HEADER.size  # 60
_TENSOR_HEAD = struct.Struct("<HBBBB")
_SAMPLING = struct.Struct("<QQQ")
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_SESSION_OPEN_HEAD = struct.Struct("<IBBIQdddddd")
_BIAS_ENTRY = struct.Struct("<Id")

_TENSOR_TYPES = frozenset({MessageType.ACTIVATION, MessageType.JOURNAL})
_CONTROL_TYPES = frozenset({MessageType.HELLO, MessageType.CREDIT, MessageType.ERROR,
                            MessageType.SESSION_OPEN, MessageType.SESSION_ACK})
_SESSION_TYPES = frozenset({MessageType.SESSION_OPEN, MessageType.SESSION_ACK})

U32_MAX = 0xFFFFFFFF
U64_MAX = 0xFFFFFFFFFFFFFFFF


def _malformed(msg: str) -> ProtocolError:
    return ProtocolError(ErrorCode.E_MALFORMED, msg)


def _limit(msg: str) -> ProtocolError:
    return ProtocolError(ErrorCode.E_LIMIT, msg)


def _enum(cls: type[IntEnum], value: int, what: str) -> Any:
    try:
        return cls(value)
    except ValueError:
        raise _malformed(f"{what} inconnu: {value}") from None


# ---------------------------------------------------------------------------
# Plafonds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Limits:
    """Plafonds vérifiés avant toute allocation (§7.5)."""

    max_frame_bytes: int = 64 * 1024 * 1024
    max_control_frame_bytes: int = 64 * 1024  # plafond par type : messages de contrôle
    max_tensors: int = 8
    max_rank: int = 4
    max_dim: int = 1 << 20
    max_tensor_bytes: int = 32 * 1024 * 1024
    max_mask_bits: int = 1 << 18
    max_control_bytes: int = 16 * 1024
    max_string_bytes: int = 1024
    max_list_items: int = 32
    max_logit_bias: int = 1024  # entrées logit_bias d'un SESSION_OPEN

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ValueError(f"Limits.{name} doit être un entier >= 1")
        if self.max_tensors > 255 or self.max_rank > 255:
            raise ValueError("max_tensors et max_rank sont codés sur u8")


DEFAULT_LIMITS = Limits()
NONE_ONLY = frozenset({Compression.NONE})


# ---------------------------------------------------------------------------
# Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameTensor:
    """Tenseur du paquet de frontière (§2.7) ; ``payload`` en octets little-endian."""

    name_id: int
    dtype: DType
    dims: tuple[int, ...]
    payload: bytes
    compression: Compression = Compression.NONE

    @property
    def numel(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n


@dataclass(frozen=True)
class SamplingState:
    """État du générateur à compteur (§9.6)."""

    seed: int
    token_index: int
    draw_index: int


@dataclass(frozen=True)
class TokenMask:
    """Masque de tokens autorisés ; bit i = octet i//8, bit (i%8) (LSB d'abord)."""

    n_bits: int
    bits: bytes

    def allowed(self, token: int) -> bool:
        if not 0 <= token < self.n_bits:
            return False
        return bool(self.bits[token >> 3] >> (token & 7) & 1)

    @classmethod
    def from_allowed(cls, n_bits: int, allowed: Any) -> "TokenMask":
        buf = bytearray((n_bits + 7) // 8)
        for t in allowed:
            if not 0 <= t < n_bits:
                raise _malformed(f"token hors masque: {t}")
            buf[t >> 3] |= 1 << (t & 7)
        return cls(n_bits, bytes(buf))


@dataclass(frozen=True)
class Hello:
    """Message d'ouverture de lien (§7.6, Annexe B)."""

    min_version: int
    max_version: int
    dtypes: tuple[DType, ...]
    compressions: tuple[Compression, ...]
    max_chunk_tokens: int
    numeric_class: str
    manifest_sha256: str  # hexadécimal minuscule, 64 caractères
    boundary_dtype: DType
    initial_credit: int


@dataclass(frozen=True)
class Credit:
    """Mise à jour de la fenêtre de crédits d'un saut."""

    credits: int


@dataclass(frozen=True)
class ErrorMessage:
    """Erreur structurée transmise au pair (§7.6)."""

    code: ErrorCode
    ref_operation_id: int = 0
    message: str = ""

    @property
    def fatal(self) -> bool:
        return ProtocolError(self.code).fatal

    def to_exception(self) -> ProtocolError:
        return ProtocolError(self.code, self.message)


@dataclass(frozen=True)
class SessionOpen:
    """Ouverture de session (§2.6, §8.8) : paramètres exacts, transmis une seule fois."""

    max_context: int
    output_option: OutputOption
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    repetition_penalty: float
    presence_penalty: float
    frequency_penalty: float
    seed: int
    privacy: PrivacyProfile
    numeric_class: str
    manifest_sha256: str
    logit_bias: tuple[tuple[int, float], ...] = ()  # (token_id, valeur), ids croissants


@dataclass(frozen=True)
class SessionAck:
    """Acquittement d'ouverture : contexte réservé sur toute la chaîne aval."""

    max_context: int


Control = Union[Hello, Credit, ErrorMessage, SessionOpen, SessionAck]
_CONTROL_CLASS = {MessageType.HELLO: Hello, MessageType.CREDIT: Credit, MessageType.ERROR: ErrorMessage,
                  MessageType.SESSION_OPEN: SessionOpen, MessageType.SESSION_ACK: SessionAck}


@dataclass(frozen=True)
class Frame:
    message_type: MessageType
    session_id: bytes = bytes(16)
    operation_id: int = 0
    sequence_id: int = 0
    index: int = 0  # token_index ou chunk_index
    phase: Phase = Phase.NONE
    tensors: tuple[FrameTensor, ...] = ()
    sampling: Optional[SamplingState] = None
    token_mask: Optional[TokenMask] = None
    control: Optional[Control] = None
    checksum: bool = False  # inclure un CRC32 (diagnostic uniquement)


@dataclass(frozen=True)
class FrameHeader:
    version: int
    message_type: MessageType
    flags: int
    session_id: bytes
    operation_id: int
    sequence_id: int
    index: int
    phase: Phase
    tensor_count: int
    body_length: int


# ---------------------------------------------------------------------------
# Validation partagée (encodage et décodage)
# ---------------------------------------------------------------------------


def _check_u(value: Any, bits: int, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < (1 << bits):
        raise _malformed(f"{what} hors u{bits}: {value!r}")
    return value


def _expected_bytes(dtype: DType, dims: tuple[int, ...], limits: Limits) -> int:
    """Taille attendue avec arrêt anticipé dès le dépassement du plafond."""
    n = dtype.itemsize
    for d in dims:
        n *= d
        if n > limits.max_tensor_bytes:
            raise _limit(f"tenseur > {limits.max_tensor_bytes} octets")
    return n


def _check_dims(dims: tuple[int, ...], limits: Limits) -> None:
    if len(dims) > limits.max_rank:
        raise _limit(f"rang {len(dims)} > {limits.max_rank}")
    for d in dims:
        _check_u(d, 64, "dimension")
        if d > limits.max_dim:
            raise _limit(f"dimension {d} > {limits.max_dim}")
        if d == 0:
            raise _malformed("dimension nulle")


def _check_finite(dtype: DType, payload: bytes) -> None:
    """Rejet NaN / Inf (§12.3) par motif d'exposant, sans conversion flottante."""
    if dtype is DType.F32:
        bad = np.any((np.frombuffer(payload, "<u4") & 0x7F800000) == 0x7F800000)
    elif dtype is DType.F16:
        bad = np.any((np.frombuffer(payload, "<u2") & 0x7C00) == 0x7C00)
    elif dtype is DType.BF16:
        bad = np.any((np.frombuffer(payload, "<u2") & 0x7F80) == 0x7F80)
    else:
        return
    if bad:
        raise _malformed("NaN ou Inf dans un tenseur flottant")


def _validate_tensor(t: FrameTensor, limits: Limits, allowed: frozenset) -> None:
    _check_u(t.name_id, 16, "name_id")
    dtype = _enum(DType, int(t.dtype), "dtype")
    comp = _enum(Compression, int(t.compression), "compression")
    _check_dims(tuple(t.dims), limits)
    if not isinstance(t.payload, (bytes, bytearray, memoryview)):
        raise _malformed("payload doit être des octets")
    plen = len(t.payload)
    if plen > limits.max_tensor_bytes:
        raise _limit(f"payload {plen} > {limits.max_tensor_bytes}")
    if comp not in allowed:
        raise ProtocolError(ErrorCode.E_UNSUPPORTED, f"compression {comp.name} non négociée")
    if comp is Compression.NONE:
        expected = _expected_bytes(dtype, tuple(t.dims), limits)
        if plen != expected:
            raise _malformed(f"payload_length {plen} != prod(dims)*itemsize {expected}")
        _check_finite(dtype, bytes(t.payload))
    elif plen == 0:
        raise _malformed("payload compressé vide")


def _validate_mask(m: TokenMask, limits: Limits) -> None:
    _check_u(m.n_bits, 32, "n_bits")
    if not isinstance(m.bits, (bytes, bytearray)):
        raise _malformed("bits du masque doivent être des octets")
    if m.n_bits == 0:
        raise _malformed("masque vide")
    if m.n_bits > limits.max_mask_bits:
        raise _limit(f"masque {m.n_bits} bits > {limits.max_mask_bits}")
    if len(m.bits) != (m.n_bits + 7) // 8:
        raise _malformed("longueur de masque incohérente")
    rem = m.n_bits & 7
    if rem and m.bits[-1] >> rem:
        raise _malformed("bits de bourrage du masque non nuls")


def _validate_structure(f: Frame, limits: Limits) -> None:
    mt = _enum(MessageType, int(f.message_type), "message_type")
    phase = _enum(Phase, int(f.phase), "phase")
    if len(f.tensors) > limits.max_tensors:
        raise _limit(f"{len(f.tensors)} tenseurs > {limits.max_tensors}")
    if mt in _TENSOR_TYPES:
        if phase is Phase.NONE:
            raise _malformed(f"{mt.name} exige une phase")
        if not f.tensors:
            raise _malformed(f"{mt.name} sans tenseur")
    else:
        if f.tensors:
            raise _malformed(f"{mt.name} ne porte pas de tenseur")
        if phase is not Phase.NONE:
            raise _malformed(f"{mt.name} ne porte pas de phase")
    if mt is not MessageType.ACTIVATION and (f.sampling is not None or f.token_mask is not None):
        raise _malformed("sampling_state / token_mask réservés à ACTIVATION")
    expected_cls = _CONTROL_CLASS.get(mt)
    if expected_cls is None:
        if f.control is not None:
            raise _malformed(f"{mt.name} ne porte pas de corps de contrôle")
    elif not isinstance(f.control, expected_cls):
        raise _malformed(f"{mt.name} exige un corps {expected_cls.__name__}")
    names = [t.name_id for t in f.tensors]
    if len(set(names)) != len(names):
        raise _malformed("name_id dupliqué")
    if mt in _SESSION_TYPES and not any(f.session_id):
        raise _malformed(f"{mt.name} exige un session_id non nul")


# ---------------------------------------------------------------------------
# Corps de contrôle
# ---------------------------------------------------------------------------


class _Reader:
    """Curseur borné : toute lecture au-delà de la fin est une troncature."""

    __slots__ = ("buf", "pos", "end")

    def __init__(self, buf: memoryview, pos: int = 0, end: Optional[int] = None) -> None:
        self.buf, self.pos, self.end = buf, pos, len(buf) if end is None else end

    def take(self, n: int) -> memoryview:
        if n > self.end - self.pos:
            raise _malformed("trame tronquée")
        v = self.buf[self.pos : self.pos + n]
        self.pos += n
        return v

    def unpack(self, s: struct.Struct) -> tuple:
        return s.unpack(self.take(s.size))

    def u8(self) -> int:
        return self.take(1)[0]

    def u16(self) -> int:
        return self.unpack(_U16)[0]

    def u32(self) -> int:
        return self.unpack(_U32)[0]

    def u64(self) -> int:
        return self.unpack(_U64)[0]

    def remaining(self) -> int:
        return self.end - self.pos


def _enc_str(s: str, limits: Limits) -> bytes:
    if not isinstance(s, str):
        raise _malformed("chaîne attendue")
    raw = s.encode("utf-8")
    if len(raw) > limits.max_string_bytes:
        raise _limit("chaîne trop longue")
    return _U16.pack(len(raw)) + raw


def _dec_str(r: _Reader, limits: Limits) -> str:
    n = r.u16()
    if n > limits.max_string_bytes:
        raise _limit("chaîne trop longue")
    try:
        return bytes(r.take(n)).decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise _malformed("chaîne UTF-8 invalide") from None


def _check_numeric_class(s: str) -> None:
    if not s or not all(0x21 <= ord(c) <= 0x7E for c in s):
        raise _malformed("numeric_class doit être ASCII imprimable non vide")


def _check_sha_hex(h: Any) -> bytes:
    if not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
        raise _malformed("manifest_sha256 doit être 64 caractères hex minuscules")
    return bytes.fromhex(h)


def _validate_hello(h: Hello, limits: Limits) -> None:
    _check_u(h.min_version, 8, "min_version")
    _check_u(h.max_version, 8, "max_version")
    if h.min_version < 1 or h.min_version > h.max_version:
        raise _malformed("plage de versions invalide")
    for what, items, cls in (("dtypes", h.dtypes, DType), ("compressions", h.compressions, Compression)):
        if not items:
            raise _malformed(f"liste {what} vide")
        if len(items) > limits.max_list_items:
            raise _limit(f"liste {what} trop longue")
        vals = [_enum(cls, int(x), what) for x in items]
        if len(set(vals)) != len(vals):
            raise _malformed(f"{what} dupliqués")
    if Compression.NONE not in h.compressions:
        raise _malformed("NONE doit figurer dans les compressions")
    _check_u(h.max_chunk_tokens, 32, "max_chunk_tokens")
    _check_u(h.initial_credit, 32, "initial_credit")
    if h.max_chunk_tokens == 0 or h.initial_credit == 0:
        raise _malformed("max_chunk_tokens et initial_credit doivent être >= 1")
    _check_numeric_class(h.numeric_class)
    _check_sha_hex(h.manifest_sha256)
    if _enum(DType, int(h.boundary_dtype), "boundary_dtype") not in h.dtypes:
        raise _malformed("boundary_dtype absent des dtypes annoncés")


def _check_f64(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise _malformed(f"{what} doit être un flottant fini")
    return float(v)


def _validate_session_open(c: SessionOpen, limits: Limits) -> None:
    _check_u(c.max_context, 32, "max_context")
    if c.max_context == 0:
        raise _malformed("max_context doit être >= 1")
    _enum(OutputOption, int(c.output_option), "output_option")
    _enum(PrivacyProfile, int(c.privacy), "privacy")
    _check_u(c.top_k, 32, "top_k")
    _check_u(c.seed, 64, "seed")
    for name in ("temperature", "top_p", "min_p", "repetition_penalty", "presence_penalty",
                 "frequency_penalty"):
        _check_f64(getattr(c, name), name)
    _check_numeric_class(c.numeric_class)
    _check_sha_hex(c.manifest_sha256)
    if not isinstance(c.logit_bias, tuple):
        raise _malformed("logit_bias doit être un tuple de paires")
    if len(c.logit_bias) > limits.max_logit_bias:
        raise _limit(f"logit_bias > {limits.max_logit_bias} entrées")
    prev = -1
    for e in c.logit_bias:
        if not isinstance(e, tuple) or len(e) != 2:
            raise _malformed("entrée logit_bias invalide")
        tid = _check_u(e[0], 32, "token_id de logit_bias")
        _check_f64(e[1], "valeur de logit_bias")
        if tid <= prev:
            raise _malformed("logit_bias : ids non strictement croissants")
        prev = tid


def _encode_control(c: Control, limits: Limits) -> bytes:
    if isinstance(c, SessionOpen):
        _validate_session_open(c, limits)
        out = bytearray(_SESSION_OPEN_HEAD.pack(
            c.max_context, int(c.output_option), int(c.privacy), c.top_k, c.seed, float(c.temperature),
            float(c.top_p), float(c.min_p), float(c.repetition_penalty), float(c.presence_penalty),
            float(c.frequency_penalty)))
        out += bytes.fromhex(c.manifest_sha256)
        out += _U32.pack(len(c.logit_bias))
        for tid, v in c.logit_bias:
            out += _BIAS_ENTRY.pack(tid, float(v))
        out += _enc_str(c.numeric_class, limits)
        body = bytes(out)
    elif isinstance(c, SessionAck):
        _check_u(c.max_context, 32, "max_context")
        if c.max_context == 0:
            raise _malformed("max_context doit être >= 1")
        body = _U32.pack(c.max_context)
    elif isinstance(c, Hello):
        _validate_hello(c, limits)
        out = bytearray((c.min_version, c.max_version, len(c.dtypes)))
        out += bytes(int(d) for d in c.dtypes)
        out.append(len(c.compressions))
        out += bytes(int(x) for x in c.compressions)
        out += _U32.pack(c.max_chunk_tokens)
        out.append(int(c.boundary_dtype))
        out += _U32.pack(c.initial_credit)
        out += bytes.fromhex(c.manifest_sha256)
        out += _enc_str(c.numeric_class, limits)
        body = bytes(out)
    elif isinstance(c, Credit):
        _check_u(c.credits, 32, "credits")
        if c.credits == 0:
            raise _malformed("crédit nul")
        body = _U32.pack(c.credits)
    elif isinstance(c, ErrorMessage):
        if not isinstance(c.code, ErrorCode) or c.code not in ERROR_CODE_IDS:
            raise _malformed(f"code d'erreur inconnu: {c.code!r}")
        _check_u(c.ref_operation_id, 64, "ref_operation_id")
        body = bytes((ERROR_CODE_IDS[c.code],)) + _U64.pack(c.ref_operation_id) + _enc_str(c.message, limits)
    else:
        raise _malformed("corps de contrôle inconnu")
    if len(body) > limits.max_control_bytes:
        raise _limit("corps de contrôle trop grand")
    return body


def _decode_control(mt: MessageType, r: _Reader, limits: Limits) -> Control:
    if mt is MessageType.HELLO:
        vmin, vmax = r.u8(), r.u8()
        n = r.u8()
        if n > limits.max_list_items:
            raise _limit("trop de dtypes")
        dtypes = tuple(_enum(DType, b, "dtype") for b in bytes(r.take(n)))
        n = r.u8()
        if n > limits.max_list_items:
            raise _limit("trop de compressions")
        comps = tuple(_enum(Compression, b, "compression") for b in bytes(r.take(n)))
        chunk = r.u32()
        bdt = _enum(DType, r.u8(), "boundary_dtype")
        credit = r.u32()
        sha = bytes(r.take(32)).hex()
        ncls = _dec_str(r, limits)
        c: Control = Hello(vmin, vmax, dtypes, comps, chunk, ncls, sha, bdt, credit)
        _validate_hello(c, limits)
    elif mt is MessageType.CREDIT:
        c = Credit(r.u32())
        if c.credits == 0:
            raise _malformed("crédit nul")
    elif mt is MessageType.SESSION_OPEN:
        (ctx, opt, priv, top_k, seed, temp, top_p, min_p, rep, pres, freq) = r.unpack(_SESSION_OPEN_HEAD)
        opt = _enum(OutputOption, opt, "output_option")
        priv = _enum(PrivacyProfile, priv, "privacy")
        sha = bytes(r.take(32)).hex()
        n = r.u32()
        if n > limits.max_logit_bias:
            raise _limit(f"logit_bias > {limits.max_logit_bias} entrées")
        if n * _BIAS_ENTRY.size > r.remaining():
            raise _malformed("trame tronquée")
        bias = tuple(r.unpack(_BIAS_ENTRY) for _ in range(n))
        ncls = _dec_str(r, limits)
        c = SessionOpen(ctx, opt, temp, top_k, top_p, min_p, rep, pres, freq, seed, priv, ncls, sha, bias)
        _validate_session_open(c, limits)
    elif mt is MessageType.SESSION_ACK:
        c = SessionAck(r.u32())
        if c.max_context == 0:
            raise _malformed("max_context doit être >= 1")
    else:
        cid = r.u8()
        if cid not in _ERROR_CODE_BY_ID:
            raise _malformed(f"code d'erreur inconnu: {cid}")
        c = ErrorMessage(_ERROR_CODE_BY_ID[cid], r.u64(), _dec_str(r, limits))
    if r.remaining():
        raise _malformed("octets résiduels dans le corps de contrôle")
    return c


# ---------------------------------------------------------------------------
# Encodage / décodage de trame
# ---------------------------------------------------------------------------


def encode_frame(
    frame: Frame, limits: Limits = DEFAULT_LIMITS, allowed_compressions: frozenset = NONE_ONLY
) -> bytes:
    """Sérialise une trame après validation complète (aucune trame invalide n'est émise)."""
    _validate_structure(frame, limits)
    if not isinstance(frame.session_id, (bytes, bytearray)) or len(frame.session_id) != 16:
        raise _malformed("session_id doit faire 16 octets")
    for name in ("operation_id", "sequence_id", "index"):
        _check_u(getattr(frame, name), 64, name)
    body = bytearray()
    flags = 0
    for t in frame.tensors:
        _validate_tensor(t, limits, allowed_compressions)
        body += _TENSOR_HEAD.pack(t.name_id, int(t.dtype), int(t.compression), len(t.dims), 0)
        for d in t.dims:
            body += _U64.pack(d)
        body += _U64.pack(len(t.payload))
        body += t.payload
    if frame.sampling is not None:
        s = frame.sampling
        body += _SAMPLING.pack(
            _check_u(s.seed, 64, "seed"), _check_u(s.token_index, 64, "token_index"),
            _check_u(s.draw_index, 64, "draw_index"),
        )
        flags |= Flags.SAMPLING
    if frame.token_mask is not None:
        _validate_mask(frame.token_mask, limits)
        body += _U32.pack(frame.token_mask.n_bits) + bytes(frame.token_mask.bits)
        flags |= Flags.TOKEN_MASK
    if frame.control is not None:
        cb = _encode_control(frame.control, limits)
        body += _U32.pack(len(cb)) + cb
        flags |= Flags.CONTROL
    if frame.checksum:
        flags |= Flags.CHECKSUM
    body_len = len(body) + (4 if frame.checksum else 0)
    _check_frame_size(MessageType(frame.message_type), body_len, limits)
    header = _HEADER.pack(
        MAGIC, PROTOCOL_VERSION, int(frame.message_type), flags, bytes(frame.session_id),
        frame.operation_id, frame.sequence_id, frame.index, int(frame.phase), len(frame.tensors), 0, body_len,
    )
    out = header + bytes(body)
    if frame.checksum:
        out += _U32.pack(zlib.crc32(out))
    return out


def _check_frame_size(mt: MessageType, body_length: int, limits: Limits) -> None:
    cap = limits.max_frame_bytes if mt in _TENSOR_TYPES else min(limits.max_frame_bytes, limits.max_control_frame_bytes)
    if body_length > cap - HEADER_SIZE:
        raise _limit(f"trame {mt.name} de {HEADER_SIZE + body_length} octets > {cap}")


def parse_header(data: bytes, limits: Limits = DEFAULT_LIMITS) -> FrameHeader:
    """Analyse l'en-tête fixe ; vérifie version, enums et taille annoncée avant toute lecture du corps."""
    if len(data) < HEADER_SIZE:
        raise _malformed("en-tête tronqué")
    magic, ver, mt, flags, sid, op, seq, idx, ph, tc, res, blen = _HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        raise _malformed("magic invalide")
    if ver not in SUPPORTED_VERSIONS:
        raise ProtocolError(ErrorCode.E_VERSION, f"version de protocole {ver} non supportée")
    mtype = _enum(MessageType, mt, "message_type")
    phase = _enum(Phase, ph, "phase")
    if flags & ~_KNOWN_FLAGS:
        raise _malformed(f"flags inconnus: {flags:#x}")
    if res != 0:
        raise _malformed("champ réservé non nul")
    if tc > limits.max_tensors:
        raise _limit(f"{tc} tenseurs > {limits.max_tensors}")
    if mtype in _TENSOR_TYPES:
        if phase is Phase.NONE or tc == 0:
            raise _malformed(f"{mtype.name} exige une phase et au moins un tenseur")
    elif tc or phase is not Phase.NONE:
        raise _malformed(f"{mtype.name} ne porte ni tenseur ni phase")
    _check_frame_size(mtype, blen, limits)
    if mtype is not MessageType.ACTIVATION and flags & (Flags.SAMPLING | Flags.TOKEN_MASK):
        raise _malformed("sampling_state / token_mask réservés à ACTIVATION")
    if (mtype in _CONTROL_TYPES) != bool(flags & Flags.CONTROL):
        raise _malformed(f"flag CONTROL incohérent pour {mtype.name}")
    crc_len = 4 if flags & Flags.CHECKSUM else 0
    if mtype not in _TENSOR_TYPES and mtype not in _CONTROL_TYPES and blen != crc_len:
        # message sans corps : taille exacte connue dès l'en-tête
        raise _malformed(f"{mtype.name} sans corps annonce {blen} octets")
    return FrameHeader(ver, mtype, flags, bytes(sid), op, seq, idx, phase, tc, blen)


def _decode_body(
    hdr: FrameHeader, buf: memoryview, limits: Limits, allowed: frozenset,
    allowed_dtypes: Optional[frozenset] = None,
) -> Frame:
    """Décode le corps (buf = trame complète) ; aucune allocation avant validation des tailles."""
    end = HEADER_SIZE + hdr.body_length
    if hdr.flags & Flags.CHECKSUM:
        if hdr.body_length < 4:
            raise _malformed("trame tronquée")
        end -= 4
        (crc,) = _U32.unpack_from(buf, end)
        if zlib.crc32(buf[:end]) != crc:
            raise _malformed("CRC32 invalide")
    r = _Reader(buf, HEADER_SIZE, end)
    tensors = []
    for _ in range(hdr.tensor_count):
        name_id, dt, comp, rank, res = r.unpack(_TENSOR_HEAD)
        dtype = _enum(DType, dt, "dtype")
        compression = _enum(Compression, comp, "compression")
        if res != 0:
            raise _malformed("champ réservé de tenseur non nul")
        if allowed_dtypes is not None and dtype not in allowed_dtypes:
            raise ProtocolError(ErrorCode.E_NUMERIC_CLASS, f"dtype {dtype.name} non négocié")
        if rank > limits.max_rank:
            raise _limit(f"rang {rank} > {limits.max_rank}")
        dims = tuple(r.u64() for _ in range(rank))
        _check_dims(dims, limits)
        plen = r.u64()
        if plen > limits.max_tensor_bytes:
            raise _limit(f"payload {plen} > {limits.max_tensor_bytes}")
        if compression is Compression.NONE:
            expected = _expected_bytes(dtype, dims, limits)
            if plen != expected:
                raise _malformed(f"payload_length {plen} != prod(dims)*itemsize {expected}")
        elif compression not in allowed:
            raise ProtocolError(ErrorCode.E_UNSUPPORTED, f"compression {compression.name} non négociée")
        payload = bytes(r.take(plen))  # copie dans un buffer propre, après validation des tailles
        t = FrameTensor(name_id, dtype, dims, payload, compression)
        _validate_tensor(t, limits, allowed)
        tensors.append(t)
    sampling = mask = control = None
    if hdr.flags & Flags.SAMPLING:
        sampling = SamplingState(*r.unpack(_SAMPLING))
    if hdr.flags & Flags.TOKEN_MASK:
        nbits = r.u32()
        if nbits > limits.max_mask_bits:
            raise _limit(f"masque {nbits} bits > {limits.max_mask_bits}")
        mask = TokenMask(nbits, bytes(r.take((nbits + 7) // 8)))
        _validate_mask(mask, limits)
    if hdr.flags & Flags.CONTROL:
        clen = r.u32()
        if clen > limits.max_control_bytes:
            raise _limit("corps de contrôle trop grand")
        sub = _Reader(r.buf, r.pos, r.pos + clen)
        if clen > r.remaining():
            raise _malformed("trame tronquée")
        r.pos += clen
        control = _decode_control(hdr.message_type, sub, limits) if hdr.message_type in _CONTROL_TYPES else None
        if control is None:
            raise _malformed(f"{hdr.message_type.name} ne porte pas de corps de contrôle")
    if r.remaining():
        raise _malformed("octets résiduels dans la trame")
    frame = Frame(
        hdr.message_type, hdr.session_id, hdr.operation_id, hdr.sequence_id, hdr.index, hdr.phase,
        tuple(tensors), sampling, mask, control, bool(hdr.flags & Flags.CHECKSUM),
    )
    _validate_structure(frame, limits)
    return frame


def _dtypes_or_none(allowed_dtypes: Any) -> Optional[frozenset]:
    return None if allowed_dtypes is None else frozenset(DType(int(d)) for d in allowed_dtypes)


def decode_frame(
    data: bytes, limits: Limits = DEFAULT_LIMITS, allowed_compressions: frozenset = NONE_ONLY,
    allowed_dtypes: Optional[frozenset] = None,
) -> Frame:
    """Décode une trame complète ; rejette troncature, octets résiduels, valeurs inconnues.

    ``allowed_dtypes`` (ex. ``Negotiated.dtypes``) : tout autre dtype est refusé (E_NUMERIC_CLASS)
    avant lecture du payload.
    """
    if len(data) > limits.max_frame_bytes:
        raise _limit("trame trop grande")
    hdr = parse_header(data, limits)
    total = HEADER_SIZE + hdr.body_length
    if len(data) < total:
        raise _malformed("trame tronquée")
    if len(data) > total:
        raise _malformed("octets résiduels après la trame")
    return _decode_body(hdr, memoryview(data), limits, frozenset(allowed_compressions),
                        _dtypes_or_none(allowed_dtypes))


# ---------------------------------------------------------------------------
# Lecture sur flux
# ---------------------------------------------------------------------------


def _checked_chunk(chunk: bytes, n: int) -> bytes:
    if not isinstance(chunk, (bytes, bytearray)) or len(chunk) != n:
        raise _malformed("flux tronqué")
    return bytes(chunk)


def read_frame(
    recv_exact: Callable[[int], bytes], limits: Limits = DEFAULT_LIMITS,
    allowed_compressions: frozenset = NONE_ONLY, allowed_dtypes: Optional[frozenset] = None,
    on_header: Optional[Callable[[FrameHeader], None]] = None,
) -> Frame:
    """Lit l'en-tête, valide la taille annoncée, puis seulement lit le corps.

    ``on_header`` est appelé après validation de l'en-tête et avant lecture du corps
    (plafonds par session, par type) ; une exception levée y interrompt la lecture.
    """
    head = _checked_chunk(recv_exact(HEADER_SIZE), HEADER_SIZE)
    hdr = parse_header(head, limits)
    if on_header is not None:
        on_header(hdr)
    body = _checked_chunk(recv_exact(hdr.body_length), hdr.body_length) if hdr.body_length else b""
    return _decode_body(hdr, memoryview(head + body), limits, frozenset(allowed_compressions),
                        _dtypes_or_none(allowed_dtypes))


async def read_frame_async(
    recv_exact: Callable[[int], Awaitable[bytes]], limits: Limits = DEFAULT_LIMITS,
    allowed_compressions: frozenset = NONE_ONLY, allowed_dtypes: Optional[frozenset] = None,
    on_header: Optional[Callable[[FrameHeader], None]] = None,
) -> Frame:
    """Variante asynchrone (ex. ``asyncio.StreamReader.readexactly``)."""
    try:
        head = _checked_chunk(await recv_exact(HEADER_SIZE), HEADER_SIZE)
        hdr = parse_header(head, limits)
        if on_header is not None:
            on_header(hdr)
        body = _checked_chunk(await recv_exact(hdr.body_length), hdr.body_length) if hdr.body_length else b""
    except asyncio.IncompleteReadError:
        raise _malformed("flux tronqué") from None
    return _decode_body(hdr, memoryview(head + body), limits, frozenset(allowed_compressions),
                        _dtypes_or_none(allowed_dtypes))


def make_recv_exact(source: Any) -> Callable[[int], bytes]:
    """Construit ``recv_exact`` depuis un objet fichier (``read``) ou une socket (``recv``)."""
    pull = getattr(source, "recv", None) or getattr(source, "read", None)
    if pull is None:
        raise TypeError("source sans méthode read/recv")

    def recv_exact(n: int) -> bytes:
        parts, got = [], 0
        while got < n:
            chunk = pull(min(n - got, 1 << 20))
            if not chunk:
                raise _malformed("flux tronqué")
            parts.append(chunk)
            got += len(chunk)
        return b"".join(parts)

    return recv_exact


# ---------------------------------------------------------------------------
# Handshake et négociation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Negotiated:
    protocol_version: int
    dtypes: frozenset
    compressions: frozenset
    max_chunk_tokens: int
    numeric_class: str
    manifest_sha256: str
    boundary_dtype: DType
    send_credit: int  # crédit accordé par le pair (ce que l'on peut émettre)
    recv_credit: int  # crédit accordé au pair


def negotiate(local: Hello, remote: Hello, limits: Limits = DEFAULT_LIMITS) -> Negotiated:
    """Confronte deux HELLO ; toute incompatibilité est rejetée explicitement (§7.6)."""
    _validate_hello(local, limits)
    _validate_hello(remote, limits)
    common_versions = set(range(local.min_version, local.max_version + 1)) & set(
        range(remote.min_version, remote.max_version + 1)) & SUPPORTED_VERSIONS
    if not common_versions:
        raise ProtocolError(ErrorCode.E_VERSION, "aucune version de protocole commune")
    if local.manifest_sha256 != remote.manifest_sha256:
        raise ProtocolError(ErrorCode.E_MANIFEST_MISMATCH, "empreintes de manifeste différentes")
    if local.numeric_class != remote.numeric_class:
        raise ProtocolError(ErrorCode.E_NUMERIC_CLASS, "classes numériques différentes")
    if local.boundary_dtype != remote.boundary_dtype:
        raise ProtocolError(ErrorCode.E_NUMERIC_CLASS, "dtypes natifs de frontière différents")
    dtypes = frozenset(local.dtypes) & frozenset(remote.dtypes)
    comps = frozenset(local.compressions) & frozenset(remote.compressions)
    return Negotiated(
        max(common_versions), dtypes, comps, min(local.max_chunk_tokens, remote.max_chunk_tokens),
        local.numeric_class, local.manifest_sha256, local.boundary_dtype,
        remote.initial_credit, local.initial_credit,
    )


# ---------------------------------------------------------------------------
# Contrôle de flux et idempotence
# ---------------------------------------------------------------------------


class CreditWindow:
    """Fenêtre de crédits par saut (§7.5) : le producteur s'arrête quand elle est épuisée."""

    def __init__(self, initial: int, max_window: int = U32_MAX) -> None:
        if not isinstance(initial, int) or isinstance(initial, bool) or not 0 <= initial <= max_window:
            raise ValueError("crédit initial invalide")
        self._available = initial
        self._max = max_window
        self._lock = threading.Lock()

    @property
    def available(self) -> int:
        return self._available

    def consume(self, n: int = 1) -> None:
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise _malformed("consommation de crédit invalide")
        with self._lock:
            if n > self._available:
                raise ProtocolError(ErrorCode.E_BACKPRESSURE, "fenêtre de crédits épuisée")
            self._available -= n

    def try_consume(self, n: int = 1) -> bool:
        try:
            self.consume(n)
            return True
        except ProtocolError as e:
            if e.code is ErrorCode.E_BACKPRESSURE:
                return False
            raise

    def grant(self, n: int) -> None:
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise _malformed("octroi de crédit invalide")
        with self._lock:
            if self._available + n > self._max:
                raise _limit("fenêtre de crédits au-delà du plafond")
            self._available += n


class OperationDeduper:
    """Mémoire LRU bornée des operation_id vus (idempotence, §7.5, §11)."""

    def __init__(self, capacity: int = 4096) -> None:
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacité invalide")
        self._cap = capacity
        self._seen: OrderedDict[int, None] = OrderedDict()
        self._lock = threading.Lock()

    def register(self, operation_id: int) -> bool:
        """Retourne True si l'opération est nouvelle, False si c'est un doublon."""
        _check_u(operation_id, 64, "operation_id")
        with self._lock:
            if operation_id in self._seen:
                self._seen.move_to_end(operation_id)
                return False
            self._seen[operation_id] = None
            if len(self._seen) > self._cap:
                self._seen.popitem(last=False)
            return True

    def __contains__(self, operation_id: int) -> bool:
        return operation_id in self._seen

    def __len__(self) -> int:
        return len(self._seen)


# ---------------------------------------------------------------------------
# Conversion tenseur <-> trame
# ---------------------------------------------------------------------------

_NP_DTYPES = {DType.F16: "<f2", DType.F32: "<f4", DType.I32: "<i4", DType.I64: "<i8", DType.BF16: "<u2"}
_FROM_NP = {np.dtype("float16"): DType.F16, np.dtype("float32"): DType.F32,
            np.dtype("int32"): DType.I32, np.dtype("int64"): DType.I64}


def _torch_dtype_map() -> dict:
    import torch

    return {torch.float16: DType.F16, torch.bfloat16: DType.BF16, torch.float32: DType.F32,
            torch.int32: DType.I32, torch.int64: DType.I64}


def tensor_from_array(name_id: int, x: Any, limits: Limits = DEFAULT_LIMITS) -> FrameTensor:
    """Construit un ``FrameTensor`` depuis un ndarray numpy ou un torch.Tensor (bf16 bit-exact)."""
    if isinstance(x, np.ndarray):
        dt = _FROM_NP.get(x.dtype.newbyteorder("="))
        if dt is None:
            raise ProtocolError(ErrorCode.E_UNSUPPORTED, f"dtype numpy non supporté: {x.dtype}")
        payload = np.ascontiguousarray(x, dtype=_NP_DTYPES[dt]).tobytes()
        dims = tuple(int(d) for d in x.shape)
    else:
        import torch

        if not isinstance(x, torch.Tensor):
            raise TypeError("ndarray ou torch.Tensor attendu")
        dt = _torch_dtype_map().get(x.dtype)
        if dt is None:
            raise ProtocolError(ErrorCode.E_UNSUPPORTED, f"dtype torch non supporté: {x.dtype}")
        t = x.detach().to("cpu").contiguous()
        if dt is DType.BF16:
            t = t.view(torch.int16)  # numpy ignore bf16 : réinterprétation des bits
        payload = np.ascontiguousarray(t.numpy(), dtype=_NP_DTYPES[dt].replace("u", "i")).tobytes()
        dims = tuple(int(d) for d in x.shape)
    ft = FrameTensor(name_id, dt, dims, payload)
    _validate_tensor(ft, limits, NONE_ONLY)
    return ft


def tensor_to_numpy(t: FrameTensor) -> np.ndarray:
    """Décode en ndarray (copie inscriptible). BF16 est rendu en uint16 brut (bits bf16)."""
    comp = _enum(Compression, int(t.compression), "compression")
    if comp is not Compression.NONE:
        raise ProtocolError(ErrorCode.E_UNSUPPORTED, f"décompression {comp.name} non implémentée")
    dtype = _enum(DType, int(t.dtype), "dtype")
    dims = tuple(t.dims)
    for d in dims:
        _check_u(d, 64, "dimension")
    expected = dtype.itemsize
    for d in dims:
        expected *= d
    if not isinstance(t.payload, (bytes, bytearray, memoryview)) or len(t.payload) != expected:
        raise _malformed("payload incohérent avec dims et dtype")
    arr = np.frombuffer(t.payload, dtype=_NP_DTYPES[dtype]).reshape(dims)
    return arr.astype(arr.dtype.newbyteorder("="), copy=True)


def tensor_to_torch(t: FrameTensor) -> Any:
    """Décode en torch.Tensor ; BF16 reconstruit bit à bit via une vue int16."""
    import torch

    arr = tensor_to_numpy(t)
    if int(t.dtype) == DType.BF16:
        return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


__all__ = [
    "MAGIC", "PROTOCOL_VERSION", "SUPPORTED_VERSIONS", "HEADER_SIZE", "ERROR_CODE_IDS",
    "MessageType", "Phase", "DType", "Compression", "Flags", "Limits", "DEFAULT_LIMITS", "NONE_ONLY",
    "OutputOption", "PrivacyProfile", "SessionOpen", "SessionAck",
    "FrameTensor", "SamplingState", "TokenMask", "Hello", "Credit", "ErrorMessage", "Frame", "FrameHeader",
    "Negotiated", "encode_frame", "decode_frame", "parse_header", "read_frame", "read_frame_async",
    "make_recv_exact", "negotiate", "CreditWindow", "OperationDeduper",
    "tensor_from_array", "tensor_to_numpy", "tensor_to_torch",
]
