"""Génère de façon déterministe les vecteurs de conformance des trames (CDC §7.5, Annexe B).

Usage : ``py conformance/gen_frames.py`` (réécrit conformance/frames/). Les vecteurs sont
normatifs : les modifier revient à changer de version de protocole.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from p2pinfer.errors import ErrorCode  # noqa: E402
from p2pinfer.protocol import (  # noqa: E402
    MAGIC, Compression, Credit, DType, ErrorMessage, Frame, FrameTensor, Hello, MessageType, OutputOption,
    Phase, PrivacyProfile, SamplingState, SessionAck, SessionOpen, TokenMask, encode_frame,
)

OUT = ROOT / "frames"
SID = bytes(range(16))
SHA = hashlib.sha256(b"manifest-de-reference").hexdigest()


def describe(f: Frame) -> dict:
    """Forme JSON canonique d'une trame décodée (comparée par les tests)."""
    c = f.control
    if isinstance(c, Hello):
        ctrl = {"kind": "HELLO", "min_version": c.min_version, "max_version": c.max_version,
                "dtypes": [DType(d).name for d in c.dtypes],
                "compressions": [Compression(x).name for x in c.compressions],
                "max_chunk_tokens": c.max_chunk_tokens, "numeric_class": c.numeric_class,
                "manifest_sha256": c.manifest_sha256, "boundary_dtype": DType(c.boundary_dtype).name,
                "initial_credit": c.initial_credit}
    elif isinstance(c, Credit):
        ctrl = {"kind": "CREDIT", "credits": c.credits}
    elif isinstance(c, SessionOpen):
        ctrl = {"kind": "SESSION_OPEN", "max_context": c.max_context,
                "output_option": OutputOption(c.output_option).name, "privacy": PrivacyProfile(c.privacy).name,
                "top_k": c.top_k, "seed": c.seed,
                "f64_bits": {k: struct.pack(">d", getattr(c, k)).hex() for k in (
                    "temperature", "top_p", "min_p", "repetition_penalty", "presence_penalty",
                    "frequency_penalty")},
                "logit_bias": [[t, struct.pack(">d", v).hex()] for t, v in c.logit_bias],
                "numeric_class": c.numeric_class, "manifest_sha256": c.manifest_sha256}
    elif isinstance(c, SessionAck):
        ctrl = {"kind": "SESSION_ACK", "max_context": c.max_context}
    elif isinstance(c, ErrorMessage):
        ctrl = {"kind": "ERROR", "code": c.code.value, "ref_operation_id": c.ref_operation_id, "message": c.message}
    else:
        ctrl = None
    return {
        "message_type": MessageType(f.message_type).name, "session_id": bytes(f.session_id).hex(),
        "operation_id": f.operation_id, "sequence_id": f.sequence_id, "index": f.index,
        "phase": Phase(f.phase).name, "checksum": f.checksum,
        "tensors": [{"name_id": t.name_id, "dtype": DType(t.dtype).name, "dims": list(t.dims),
                     "compression": Compression(t.compression).name,
                     "payload_sha256": hashlib.sha256(bytes(t.payload)).hexdigest()} for t in f.tensors],
        "sampling": None if f.sampling is None else
        {"seed": f.sampling.seed, "token_index": f.sampling.token_index, "draw_index": f.sampling.draw_index},
        "token_mask": None if f.token_mask is None else
        {"n_bits": f.token_mask.n_bits, "bits_sha256": hashlib.sha256(f.token_mask.bits).hexdigest()},
        "control": ctrl,
    }


# --- constructeur brut (sans validation) pour les vecteurs invalides -------------------------

def raw_tensor(name_id=0, dtype=3, comp=0, dims=(2,), payload=None, plen=None, rank=None, res=0) -> bytes:
    if payload is None:
        payload = np.arange(int(np.prod(dims)), dtype="<f4").tobytes()
    out = struct.pack("<HBBBB", name_id, dtype, comp, len(dims) if rank is None else rank, res)
    out += b"".join(struct.pack("<Q", d) for d in dims)
    out += struct.pack("<Q", len(payload) if plen is None else plen) + payload
    return out


def raw_frame(mt=1, body=b"", tc=1, phase=2, flags=0, version=1, magic=MAGIC, res=0,
              blen=None, crc=False) -> bytes:
    blen_v = len(body) + (4 if crc else 0) if blen is None else blen
    head = struct.pack("<4sBBH16sQQQBBHQ", magic, version, mt, flags, SID, 7, 3, 5, phase, tc, res, blen_v)
    out = head + body
    if crc:
        out += struct.pack("<I", zlib.crc32(out))
    return out


def _hello() -> Hello:
    return Hello(1, 1, (DType.BF16, DType.F16, DType.F32), (Compression.NONE, Compression.INT8_MIXED),
                 512, "torch-cpu-bf16-v1", SHA, DType.BF16, 16)


def _session_open(**kw) -> SessionOpen:
    base = dict(max_context=128, output_option=OutputOption.A, temperature=0.8, top_k=40, top_p=0.9,
                min_p=0.0, repetition_penalty=1.3, presence_penalty=-0.0, frequency_penalty=0.2,
                seed=(1 << 64) - 2, privacy=PrivacyProfile.PRIVATE, numeric_class="torch-cpu-bf16-v1",
                manifest_sha256=SHA, logit_bias=((7, 3.0), (9, -50.0), (255, 5e-324)))
    base.update(kw)
    return SessionOpen(**base)


# Décalages dans une trame SESSION_OPEN : en-tête 60 + longueur de contrôle 4.
_SO = 64
_SO_OPTION, _SO_PRIVACY, _SO_TEMP, _SO_NBIAS = _SO + 4, _SO + 5, _SO + 18, _SO + 98


def _valid() -> list[tuple[str, Frame, list[str]]]:
    bf = np.array([0x3F80, 0xBF80, 0x0001, 0x8000, 0x7F7F, 0x4049, 0x0000, 0xC2F7], dtype="<u2").tobytes()
    f32 = (np.arange(16, dtype="<f4") / 7).tobytes()
    pos = np.arange(4, dtype="<i8").tobytes()
    f16 = np.array([1.0, -2.5, 0.0, 65504.0], dtype="<f2").tobytes()
    return [
        ("activation_decode_bf16", Frame(MessageType.ACTIVATION, SID, 7, 3, 5, Phase.DECODE,
                                         (FrameTensor(0, DType.BF16, (1, 8), bf),),
                                         sampling=SamplingState(42, 5, 0)), ["NONE"]),
        ("activation_prefill_f32_crc", Frame(MessageType.ACTIVATION, SID, 8, 4, 2, Phase.PREFILL,
                                             (FrameTensor(0, DType.F32, (4, 4), f32),
                                              FrameTensor(1, DType.I64, (4,), pos)), checksum=True), ["NONE"]),
        ("activation_spec_f16_mask", Frame(MessageType.ACTIVATION, SID, 9, 5, 6, Phase.SPECULATIVE,
                                           (FrameTensor(0, DType.F16, (1, 4), f16),),
                                           token_mask=TokenMask.from_allowed(100, [0, 7, 8, 99])), ["NONE"]),
        ("journal_f32", Frame(MessageType.JOURNAL, SID, 10, 6, 2, Phase.PREFILL,
                              (FrameTensor(3, DType.F32, (4, 4), f32),)), ["NONE"]),
        ("activation_int8_negotiated", Frame(MessageType.ACTIVATION, SID, 11, 7, 5, Phase.DECODE,
                                             (FrameTensor(0, DType.BF16, (1, 8), bytes(range(12)),
                                                          Compression.INT8_MIXED),)), ["NONE", "INT8_MIXED"]),
        ("hello", Frame(MessageType.HELLO, control=_hello()), ["NONE"]),
        ("credit", Frame(MessageType.CREDIT, SID, 12, control=Credit(32)), ["NONE"]),
        ("error_backpressure", Frame(MessageType.ERROR, SID, 13,
                                     control=ErrorMessage(ErrorCode.E_BACKPRESSURE, 7, "file saturée")), ["NONE"]),
        ("heartbeat", Frame(MessageType.HEARTBEAT, SID, 14), ["NONE"]),
        ("cancel_crc", Frame(MessageType.CANCEL, SID, 15, checksum=True), ["NONE"]),
        ("session_open", Frame(MessageType.SESSION_OPEN, SID, 16, control=_session_open()), ["NONE"]),
        ("session_open_greedy_no_bias", Frame(MessageType.SESSION_OPEN, SID, 17, control=_session_open(
            temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0, presence_penalty=0.0,
            frequency_penalty=0.0, seed=0, privacy=PrivacyProfile.LOCAL, logit_bias=())), ["NONE"]),
        ("session_ack", Frame(MessageType.SESSION_ACK, SID, 16, control=SessionAck(132)), ["NONE"]),
        ("error_peer_lost", Frame(MessageType.ERROR, SID, 18,
                                  control=ErrorMessage(ErrorCode.E_PEER_LOST, 16, "saut aval perdu")), ["NONE"]),
    ]


def _invalid() -> list[tuple]:
    """(nom, octets, code, compressions[, dtypes négociés])."""
    return [v if len(v) == 5 else (*v, None) for v in _invalid_raw()]


def _invalid_raw() -> list[tuple]:
    t = raw_tensor()
    nan = raw_tensor(payload=np.array([1.0, np.nan], dtype="<f4").tobytes())
    inf_bf = raw_tensor(dtype=2, dims=(2,), payload=np.array([0x3F80, 0x7F80], dtype="<u2").tobytes())
    hello_ok = encode_frame(Frame(MessageType.HELLO, control=_hello()))
    hello_bad_dtype = bytearray(hello_ok)
    hello_bad_dtype[60 + 4 + 3] = 99  # premier dtype annoncé inconnu
    err_body = struct.pack("<I", 1 + 8 + 2) + bytes([200]) + struct.pack("<QH", 0, 0)
    mask_bad = struct.pack("<I", 4) + bytes([0x10])  # bit 4 hors de n_bits=4
    good = raw_frame(body=t)
    so = encode_frame(Frame(MessageType.SESSION_OPEN, SID, 16, control=_session_open()))

    def so_patch(off: int, raw: bytes) -> bytes:
        d = bytearray(so)
        d[off:off + len(raw)] = raw
        return bytes(d)
    first, second = so[_SO_NBIAS + 4:_SO_NBIAS + 16], so[_SO_NBIAS + 16:_SO_NBIAS + 28]
    so_zero_sid = bytearray(so)
    so_zero_sid[8:24] = bytes(16)
    ack_zero = encode_frame(Frame(MessageType.SESSION_ACK, SID, 16, control=SessionAck(1)))[:-4] + bytes(4)
    M, L, V, U, N = "E_MALFORMED", "E_LIMIT", "E_VERSION", "E_UNSUPPORTED", "E_NUMERIC_CLASS"
    return [
        ("bad_magic", raw_frame(body=t, magic=b"XXXX"), M, ["NONE"]),
        ("bad_version", raw_frame(body=t, version=2), V, ["NONE"]),
        ("unknown_message_type", raw_frame(mt=99, body=t), M, ["NONE"]),
        ("unknown_phase", raw_frame(body=t, phase=9), M, ["NONE"]),
        ("unknown_flag", raw_frame(body=t, flags=0x80), M, ["NONE"]),
        ("reserved_nonzero", raw_frame(body=t, res=1), M, ["NONE"]),
        ("truncated", good[:-1], M, ["NONE"]),
        ("trailing_byte", good + b"\x00", M, ["NONE"]),
        ("header_only_truncated", good[:30], M, ["NONE"]),
        ("unknown_dtype", raw_frame(body=raw_tensor(dtype=77)), M, ["NONE"]),
        ("unknown_compression", raw_frame(body=raw_tensor(comp=9)), M, ["NONE"]),
        ("compression_not_negotiated", raw_frame(body=raw_tensor(comp=2, payload=b"\x01\x02")), U, ["NONE"]),
        ("payload_length_mismatch", raw_frame(body=raw_tensor(dims=(3,), payload=bytes(8))), M, ["NONE"]),
        ("tensor_reserved_nonzero", raw_frame(body=raw_tensor(res=1)), M, ["NONE"]),
        ("rank_too_big", raw_frame(body=raw_tensor(dims=(1, 1, 1, 1, 2))), L, ["NONE"]),
        ("dim_too_big", raw_frame(body=raw_tensor(dims=((1 << 20) + 1,), payload=b"")), L, ["NONE"]),
        ("dim_zero", raw_frame(body=raw_tensor(dims=(0,), payload=b"")), M, ["NONE"]),
        ("tensor_bytes_limit", raw_frame(body=raw_tensor(dims=(1 << 20, 1 << 20), payload=b"")), L, ["NONE"]),
        ("payload_length_huge", raw_frame(body=raw_tensor(plen=(1 << 64) - 1, payload=b"")), L, ["NONE"]),
        ("tensor_count_limit", raw_frame(body=t, tc=9), L, ["NONE"]),
        ("body_length_huge", raw_frame(body=t, blen=(1 << 63)), L, ["NONE"]),
        ("control_frame_too_big", raw_frame(mt=5, tc=0, phase=0, blen=1 << 20), L, ["NONE"]),
        ("nan_f32", raw_frame(body=nan), M, ["NONE"]),
        ("inf_bf16", raw_frame(body=inf_bf), M, ["NONE"]),
        ("crc_mismatch", raw_frame(body=t, flags=0x8, crc=True)[:-1] + b"\x00", M, ["NONE"]),
        ("duplicate_name_id", raw_frame(body=t + t, tc=2), M, ["NONE"]),
        ("activation_without_phase", raw_frame(body=t, phase=0), M, ["NONE"]),
        ("activation_without_tensor", raw_frame(tc=0), M, ["NONE"]),
        ("cancel_with_tensor", raw_frame(mt=2, body=t, phase=0), M, ["NONE"]),
        ("heartbeat_with_control", raw_frame(mt=5, tc=0, phase=0, flags=0x4,
                                             body=struct.pack("<I", 4) + bytes(4)), M, ["NONE"]),
        ("hello_without_control", raw_frame(mt=9, tc=0, phase=0), M, ["NONE"]),
        ("hello_unknown_dtype", bytes(hello_bad_dtype), M, ["NONE"]),
        ("credit_zero", raw_frame(mt=10, tc=0, phase=0, flags=0x4, body=struct.pack("<II", 4, 0)), M, ["NONE"]),
        ("error_unknown_code", raw_frame(mt=4, tc=0, phase=0, flags=0x4, body=err_body), M, ["NONE"]),
        ("mask_padding_nonzero", raw_frame(body=t + mask_bad, flags=0x2),
         M, ["NONE"]),
        ("mask_too_big", raw_frame(body=t + struct.pack("<I", (1 << 18) + 1), flags=0x2), L, ["NONE"]),
        ("sampling_truncated", raw_frame(body=t + bytes(10), flags=0x1), M, ["NONE"]),
        ("session_open_nan_temperature", so_patch(_SO_TEMP, struct.pack("<d", float("nan"))), M, ["NONE"]),
        ("session_open_inf_top_p", so_patch(_SO_TEMP + 8, struct.pack("<d", float("inf"))), M, ["NONE"]),
        ("session_open_unknown_option", so_patch(_SO_OPTION, bytes([5])), M, ["NONE"]),
        ("session_open_unknown_privacy", so_patch(_SO_PRIVACY, bytes([0])), M, ["NONE"]),
        ("session_open_bias_unsorted", so_patch(_SO_NBIAS + 4, second + first), M, ["NONE"]),
        ("session_open_bias_too_many", so_patch(_SO_NBIAS, struct.pack("<I", 1025)), L, ["NONE"]),
        ("session_open_bias_truncated", so_patch(_SO_NBIAS, struct.pack("<I", 1000)), M, ["NONE"]),
        ("session_open_zero_session_id", bytes(so_zero_sid), M, ["NONE"]),
        ("session_open_without_control", raw_frame(mt=11, tc=0, phase=0), M, ["NONE"]),
        ("session_ack_zero_context", ack_zero, M, ["NONE"]),
        ("dtype_not_negotiated", raw_frame(body=t), N, ["NONE"], ["BF16", "I64"]),
    ]


def build_vectors() -> tuple[list[dict], dict[str, bytes]]:
    """Retourne (index, {nom_fichier: octets}) ; sans effet de bord."""
    index, files = [], {}
    for name, frame, comps in _valid():
        fn = f"{name}.bin"
        files[fn] = encode_frame(frame, allowed_compressions=frozenset(Compression[c] for c in comps))
        index.append({"name": name, "file": fn, "valid": True, "allowed_compressions": comps,
                      "error_code": None, "expected": describe(frame)})
    for name, data, code, comps, dtypes in _invalid():
        fn = f"{name}.bin"
        files[fn] = data
        entry = {"name": name, "file": fn, "valid": False, "allowed_compressions": comps,
                 "error_code": code, "expected": None}
        if dtypes is not None:
            entry["allowed_dtypes"] = dtypes  # dtypes négociés (Negotiated.dtypes)
        index.append(entry)
    return index, files


def index_json(index: list[dict]) -> str:
    return json.dumps({"protocol_version": 1, "limits": "DEFAULT_LIMITS", "vectors": index},
                      indent=2, ensure_ascii=False) + "\n"


def main() -> None:
    index, files = build_vectors()
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.bin"):
        if old.name not in files:
            old.unlink()
    for fn, data in files.items():
        (OUT / fn).write_bytes(data)
    (OUT / "index.json").write_text(index_json(index), encoding="utf-8", newline="\n")
    print(f"{len(files)} vecteurs écrits dans {OUT}")


if __name__ == "__main__":
    main()
