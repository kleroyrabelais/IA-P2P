"""Tests de la trame binaire, du handshake et du contrôle de flux (CDC §7.5, §7.6, Annexe B)."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import socket
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.protocol import (
    HEADER_SIZE, Compression, Credit, CreditWindow, DType, ErrorMessage, Frame, FrameTensor, Hello, Limits,
    MessageType, OperationDeduper, Phase, SamplingState, TokenMask, decode_frame, encode_frame, make_recv_exact,
    negotiate, parse_header, read_frame, read_frame_async, tensor_from_array, tensor_to_numpy, tensor_to_torch,
)

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "conformance" / "frames"
SID = bytes(range(16))
SHA = "ab" * 32


def _gen():
    spec = importlib.util.spec_from_file_location("gen_frames", ROOT / "conformance" / "gen_frames.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _err(code: ErrorCode, fn, *a, **kw):
    with pytest.raises(ProtocolError) as ei:
        fn(*a, **kw)
    assert ei.value.code is code, str(ei.value)
    return ei.value


def _act(*tensors, **kw) -> Frame:
    return Frame(MessageType.ACTIVATION, SID, 1, 2, 3, Phase.DECODE, tuple(tensors), **kw)


def _hello(**kw) -> Hello:
    base = dict(min_version=1, max_version=1, dtypes=(DType.BF16, DType.F32),
                compressions=(Compression.NONE,), max_chunk_tokens=256, numeric_class="cls-a",
                manifest_sha256=SHA, boundary_dtype=DType.BF16, initial_credit=8)
    base.update(kw)
    return Hello(**base)


# --- aller-retour -------------------------------------------------------------------------

def test_roundtrip_activation_full():
    t = tensor_from_array(0, np.arange(12, dtype=np.float32).reshape(3, 4))
    pos = tensor_from_array(1, np.arange(3, dtype=np.int64))
    f = _act(t, pos, sampling=SamplingState(2**64 - 1, 9, 3),
             token_mask=TokenMask.from_allowed(13, [0, 12]), checksum=True)
    data = encode_frame(f)
    assert decode_frame(data) == f
    h = parse_header(data)
    assert h.body_length == len(data) - HEADER_SIZE and h.tensor_count == 2


@pytest.mark.parametrize("ctrl,mt", [
    (_hello(), MessageType.HELLO), (Credit(5), MessageType.CREDIT),
    (ErrorMessage(ErrorCode.E_NO_CAPACITY, 77, "plus de VRAM"), MessageType.ERROR),
])
def test_roundtrip_control(ctrl, mt):
    f = Frame(mt, SID, 4, control=ctrl)
    assert decode_frame(encode_frame(f)) == f


def test_error_message_exception():
    e = ErrorMessage(ErrorCode.E_BACKPRESSURE, 1, "x")
    assert not e.fatal and e.to_exception().code is ErrorCode.E_BACKPRESSURE
    assert ErrorMessage(ErrorCode.E_VERSION).fatal


def test_token_mask():
    m = TokenMask.from_allowed(10, [1, 9])
    assert m.allowed(1) and m.allowed(9) and not m.allowed(2) and not m.allowed(10) and not m.allowed(-1)
    _err(ErrorCode.E_MALFORMED, TokenMask.from_allowed, 10, [10])


# --- conversions tenseur ------------------------------------------------------------------

def test_bf16_bit_exact_roundtrip():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 64, generator=g).to(torch.bfloat16)
    x[0, 0] = -0.0
    x[0, 1] = torch.finfo(torch.bfloat16).tiny / 4  # sous-normal
    ft = tensor_from_array(0, x)
    f = decode_frame(encode_frame(_act(ft)))
    y = tensor_to_torch(f.tensors[0])
    assert y.dtype is torch.bfloat16 and y.shape == x.shape
    assert torch.equal(y.view(torch.int16), x.view(torch.int16))


@pytest.mark.parametrize("dt", [torch.float16, torch.float32, torch.int32, torch.int64])
def test_torch_roundtrip(dt):
    x = (torch.arange(24) - 12).to(dt).reshape(2, 3, 4)
    y = tensor_to_torch(decode_frame(encode_frame(_act(tensor_from_array(0, x)))).tensors[0])
    assert y.dtype == dt and torch.equal(x, y)


def test_numpy_roundtrip_noncontiguous_and_bigendian():
    x = np.arange(20, dtype=np.float32).reshape(4, 5)[:, ::2]
    assert np.array_equal(tensor_to_numpy(tensor_from_array(0, x)), x)
    be = np.arange(6, dtype=">i4")
    out = tensor_to_numpy(tensor_from_array(0, be))
    assert np.array_equal(out, be) and out.flags.writeable


def test_unsupported_array_dtypes():
    _err(ErrorCode.E_UNSUPPORTED, tensor_from_array, 0, np.zeros(2, dtype=np.float64))
    _err(ErrorCode.E_UNSUPPORTED, tensor_from_array, 0, torch.zeros(2, dtype=torch.uint8))
    with pytest.raises(TypeError):
        tensor_from_array(0, [1.0])


def test_nonfinite_rejected_on_encode():
    for v in (float("nan"), float("inf"), float("-inf")):
        for dt in (torch.float16, torch.bfloat16, torch.float32):
            _err(ErrorCode.E_MALFORMED, tensor_from_array, 0, torch.tensor([1.0, v], dtype=dt))


def test_compressed_tensor_requires_negotiation():
    ft = FrameTensor(0, DType.BF16, (1, 8), b"\x01" * 5, Compression.FP8)
    _err(ErrorCode.E_UNSUPPORTED, encode_frame, _act(ft))
    allowed = frozenset({Compression.NONE, Compression.FP8})
    data = encode_frame(_act(ft), allowed_compressions=allowed)
    _err(ErrorCode.E_UNSUPPORTED, decode_frame, data)
    got = decode_frame(data, allowed_compressions=allowed)
    _err(ErrorCode.E_UNSUPPORTED, tensor_to_numpy, got.tensors[0])


# --- rejets à l'encodage ------------------------------------------------------------------

def test_encode_rejects_invalid_frames():
    t = tensor_from_array(0, np.zeros(2, dtype=np.float32))
    M = ErrorCode.E_MALFORMED
    _err(M, encode_frame, Frame(MessageType.ACTIVATION, SID, tensors=(t,)))  # pas de phase
    _err(M, encode_frame, _act())  # pas de tenseur
    _err(M, encode_frame, Frame(MessageType.CANCEL, SID, tensors=(t,)))
    _err(M, encode_frame, Frame(MessageType.HELLO, SID))
    _err(M, encode_frame, Frame(MessageType.CREDIT, SID, control=_hello()))
    _err(M, encode_frame, Frame(MessageType.ACK, SID, control=Credit(1)))
    _err(M, encode_frame, Frame(MessageType.ACK, SID, sampling=SamplingState(1, 1, 1)))
    _err(M, encode_frame, _act(t, t))
    _err(M, encode_frame, replace(_act(t), session_id=b"court"))
    _err(M, encode_frame, replace(_act(t), operation_id=2**64))
    _err(M, encode_frame, replace(_act(t), operation_id=-1))
    _err(M, encode_frame, _act(FrameTensor(0, DType.F32, (3,), bytes(8))))
    _err(M, encode_frame, _act(FrameTensor(2**16, DType.F32, (2,), bytes(8))))
    _err(M, encode_frame, _act(t, sampling=SamplingState(-1, 0, 0)))
    _err(M, encode_frame, Frame(MessageType.CREDIT, SID, control=Credit(0)))
    _err(M, encode_frame, Frame(MessageType.ERROR, SID, control=ErrorMessage("E_BOGUS")))  # type: ignore[arg-type]


def test_encode_rejects_limits():
    L = ErrorCode.E_LIMIT
    lim = Limits(max_tensors=1, max_rank=2, max_dim=8, max_tensor_bytes=64, max_frame_bytes=200)
    t = tensor_from_array(0, np.zeros(2, dtype=np.float32))
    _err(L, encode_frame, _act(t, tensor_from_array(1, np.zeros(2, dtype=np.float32))), lim)
    _err(L, encode_frame, _act(FrameTensor(0, DType.F32, (1, 1, 1), bytes(4))), lim)
    _err(L, encode_frame, _act(FrameTensor(0, DType.F32, (9,), bytes(36))), lim)
    _err(L, encode_frame, _act(FrameTensor(0, DType.F32, (8, 8), bytes(256))), lim)
    _err(L, encode_frame, _act(t, token_mask=TokenMask.from_allowed(1 << 12, [])), Limits(max_mask_bits=1 << 11))
    big = tensor_from_array(0, np.zeros(40, dtype=np.float32))
    _err(L, encode_frame, _act(big), Limits(max_frame_bytes=200))
    _err(L, encode_frame, Frame(MessageType.ERROR, SID, control=ErrorMessage(ErrorCode.E_INTERNAL, 0, "x" * 2000)))


def test_limits_validation():
    with pytest.raises(ValueError):
        Limits(max_tensors=0)
    with pytest.raises(ValueError):
        Limits(max_rank=256)


# --- rejets au décodage -------------------------------------------------------------------

def test_decode_rejects_oversized_input_before_parsing():
    _err(ErrorCode.E_LIMIT, decode_frame, b"\x00" * 300, Limits(max_frame_bytes=200))


def test_every_truncation_is_rejected():
    f = _act(tensor_from_array(0, np.ones(4, dtype=np.float32)), sampling=SamplingState(1, 2, 3),
             token_mask=TokenMask.from_allowed(9, [8]), checksum=True)
    data = encode_frame(f)
    for n in range(len(data)):
        _err(ErrorCode.E_MALFORMED, decode_frame, data[:n])


def test_every_single_bitflip_is_rejected_with_crc_or_handled():
    data = encode_frame(_act(tensor_from_array(0, np.ones(4, dtype=np.float32)), checksum=True))
    for i in range(len(data)):
        bad = bytearray(data)
        bad[i] ^= 0x01
        with pytest.raises(ProtocolError):
            decode_frame(bytes(bad))


def test_decode_nonfinite_payload():
    data = bytearray(encode_frame(_act(tensor_from_array(0, np.ones(2, dtype=np.float16)))))
    data[-2:] = np.array([np.inf], dtype="<f2").tobytes()
    _err(ErrorCode.E_MALFORMED, decode_frame, bytes(data))


def test_decode_hello_invalid_fields():
    for bad in (dict(boundary_dtype=DType.F16), dict(compressions=(Compression.FP8,)),
                dict(min_version=2, max_version=1), dict(numeric_class=""), dict(numeric_class="a b"),
                dict(manifest_sha256="AB" * 32), dict(manifest_sha256="ab"), dict(initial_credit=0),
                dict(max_chunk_tokens=0), dict(dtypes=(DType.BF16, DType.BF16)), dict(dtypes=())):
        _err(ErrorCode.E_MALFORMED, encode_frame, Frame(MessageType.HELLO, control=_hello(**bad)))


def test_decode_control_trailing_bytes():
    data = bytearray(encode_frame(Frame(MessageType.CREDIT, SID, control=Credit(3))))
    # agrandit le corps de contrôle d'un octet (longueur, body_length) sans le rendre cohérent
    data[HEADER_SIZE:HEADER_SIZE + 4] = (5).to_bytes(4, "little")
    data += b"\x00"
    data[52:60] = (len(data) - HEADER_SIZE).to_bytes(8, "little")
    _err(ErrorCode.E_MALFORMED, decode_frame, bytes(data))


def test_decode_invalid_utf8_in_error():
    data = bytearray(encode_frame(Frame(MessageType.ERROR, SID, control=ErrorMessage(ErrorCode.E_INTERNAL, 0, "ab"))))
    data[-1] = 0xFF
    _err(ErrorCode.E_MALFORMED, decode_frame, bytes(data))


# --- lecture sur flux ---------------------------------------------------------------------

def test_read_frame_from_file_and_socket():
    f1 = _act(tensor_from_array(0, np.arange(8, dtype=np.float32)))
    f2 = Frame(MessageType.HEARTBEAT, SID, 9)
    stream = io.BytesIO(encode_frame(f1) + encode_frame(f2))
    rx = make_recv_exact(stream)
    assert read_frame(rx) == f1 and read_frame(rx) == f2
    _err(ErrorCode.E_MALFORMED, read_frame, rx)  # EOF
    a, b = socket.socketpair()
    try:
        a.sendall(encode_frame(f1))
        assert read_frame(make_recv_exact(b)) == f1
    finally:
        a.close()
        b.close()


def test_read_frame_checks_size_before_reading_body():
    data = bytearray(encode_frame(_act(tensor_from_array(0, np.ones(2, dtype=np.float32)))))
    data[52:60] = (1 << 40).to_bytes(8, "little")
    calls = []

    def rx(n):
        calls.append(n)
        return bytes(data[:n])

    _err(ErrorCode.E_LIMIT, read_frame, rx)
    assert calls == [HEADER_SIZE]


def test_read_frame_short_recv_and_type():
    _err(ErrorCode.E_MALFORMED, read_frame, lambda n: b"\x00" * (n - 1))
    with pytest.raises(TypeError):
        make_recv_exact(object())


def test_read_frame_async():
    f = _act(tensor_from_array(0, torch.ones(3, dtype=torch.bfloat16)))
    data = encode_frame(f)

    async def run(payload):
        r = asyncio.StreamReader()
        r.feed_data(payload)
        r.feed_eof()
        return await read_frame_async(r.readexactly)

    assert asyncio.run(run(data)) == f
    _err(ErrorCode.E_MALFORMED, asyncio.run, run(data[:-3]))


# --- négociation --------------------------------------------------------------------------

def test_negotiate_ok():
    a = _hello(max_version=1, dtypes=(DType.BF16, DType.F32, DType.F16),
               compressions=(Compression.NONE, Compression.FP8), max_chunk_tokens=512, initial_credit=4)
    b = _hello(compressions=(Compression.NONE, Compression.FP8, Compression.INT8_MIXED), initial_credit=10)
    n = negotiate(a, b)
    assert n.protocol_version == 1 and n.max_chunk_tokens == 256
    assert n.dtypes == {DType.BF16, DType.F32} and n.compressions == {Compression.NONE, Compression.FP8}
    assert n.send_credit == 10 and n.recv_credit == 4 and n.boundary_dtype is DType.BF16


def test_negotiate_failures():
    a = _hello()
    _err(ErrorCode.E_VERSION, negotiate, a, _hello(min_version=2, max_version=3))
    _err(ErrorCode.E_MANIFEST_MISMATCH, negotiate, a, _hello(manifest_sha256="cd" * 32))
    _err(ErrorCode.E_NUMERIC_CLASS, negotiate, a, _hello(numeric_class="cls-b"))
    _err(ErrorCode.E_NUMERIC_CLASS, negotiate, a, _hello(boundary_dtype=DType.F32))
    _err(ErrorCode.E_MALFORMED, negotiate, a, _hello(boundary_dtype=DType.I64))


# --- contrôle de flux et idempotence ------------------------------------------------------

def test_credit_window():
    w = CreditWindow(2, max_window=4)
    w.consume()
    w.consume()
    e = _err(ErrorCode.E_BACKPRESSURE, w.consume)
    assert not e.fatal and e.recovery == "wait_for_credit"
    assert not w.try_consume()
    w.grant(3)
    _err(ErrorCode.E_BACKPRESSURE, w.consume, 4)
    assert w.available == 3  # aucune consommation partielle
    _err(ErrorCode.E_LIMIT, w.grant, 2)
    _err(ErrorCode.E_MALFORMED, w.grant, 0)
    _err(ErrorCode.E_MALFORMED, w.consume, 0)
    with pytest.raises(ValueError):
        CreditWindow(5, max_window=4)


def test_operation_deduper_lru():
    d = OperationDeduper(capacity=2)
    assert d.register(1) and d.register(2)
    assert not d.register(1)  # doublon, 1 devient récent
    assert d.register(3)  # évince 2
    assert 2 not in d and 1 in d and len(d) == 2
    _err(ErrorCode.E_MALFORMED, d.register, -1)


# --- vecteurs de conformance --------------------------------------------------------------

def _index():
    return json.loads((FRAMES / "index.json").read_text(encoding="utf-8"))


def test_conformance_vectors_are_reproducible():
    gen = _gen()
    index, files = gen.build_vectors()
    assert gen.index_json(index) == (FRAMES / "index.json").read_text(encoding="utf-8")
    for fn, data in files.items():
        assert (FRAMES / fn).read_bytes() == data, fn
    assert sorted(p.name for p in FRAMES.glob("*.bin")) == sorted(files)


@pytest.mark.parametrize("vec", _index()["vectors"], ids=lambda v: v["name"])
def test_conformance_vector(vec):
    data = (FRAMES / vec["file"]).read_bytes()
    allowed = frozenset(Compression[c] for c in vec["allowed_compressions"])
    if "allowed_dtypes" in vec:
        dts = frozenset(DType[d] for d in vec["allowed_dtypes"])
        _err(ErrorCode(vec["error_code"]), decode_frame, data, allowed_compressions=allowed, allowed_dtypes=dts)
        _err(ErrorCode(vec["error_code"]), read_frame, make_recv_exact(io.BytesIO(data)),
             allowed_compressions=allowed, allowed_dtypes=dts)
        decode_frame(data, allowed_compressions=allowed)  # valide sans contrainte de dtype
        return
    if vec["valid"]:
        f = decode_frame(data, allowed_compressions=allowed)
        assert _gen().describe(f) == vec["expected"]
        assert encode_frame(f, allowed_compressions=allowed) == data
        assert read_frame(make_recv_exact(io.BytesIO(data)), allowed_compressions=allowed) == f
    else:
        _err(ErrorCode(vec["error_code"]), decode_frame, data, allowed_compressions=allowed)


# --- régressions (revue T-010) ------------------------------------------------------------

def _patched_header(frame: Frame, *, flags=None, body_length=None) -> bytes:
    data = bytearray(encode_frame(frame))
    if flags is not None:
        data[6:8] = flags.to_bytes(2, "little")
    if body_length is not None:
        data[52:60] = body_length.to_bytes(8, "little")
    return bytes(data)


def test_header_rejects_body_on_bodyless_type_before_reading():
    data = _patched_header(Frame(MessageType.HEARTBEAT, SID), body_length=60000)
    _err(ErrorCode.E_MALFORMED, parse_header, data)
    calls = []

    def rx(n):
        calls.append(n)
        return data[:n]

    _err(ErrorCode.E_MALFORMED, read_frame, rx)
    assert calls == [HEADER_SIZE]
    # avec CRC : exactement 4 octets de corps
    crc = encode_frame(Frame(MessageType.CANCEL, SID, checksum=True))
    assert parse_header(crc).body_length == 4
    _err(ErrorCode.E_MALFORMED, parse_header, _patched_header(Frame(MessageType.CANCEL, SID, checksum=True),
                                                               body_length=8))


def test_header_rejects_flags_inconsistent_with_type():
    M = ErrorCode.E_MALFORMED
    _err(M, parse_header, _patched_header(Frame(MessageType.ACK, SID), flags=0x1))  # sampling
    _err(M, parse_header, _patched_header(Frame(MessageType.ACK, SID), flags=0x2))  # masque
    _err(M, parse_header, _patched_header(Frame(MessageType.ACK, SID), flags=0x4))  # contrôle
    _err(M, parse_header, _patched_header(Frame(MessageType.CREDIT, SID, control=Credit(1)), flags=0))
    j = Frame(MessageType.JOURNAL, SID, phase=Phase.PREFILL,
              tensors=(tensor_from_array(0, np.ones(2, dtype=np.float32)),))
    _err(M, parse_header, _patched_header(j, flags=0x1))


def test_tensor_to_numpy_validates_handbuilt_tensor():
    _err(ErrorCode.E_MALFORMED, tensor_to_numpy, FrameTensor(0, DType.F32, (3,), bytes(8)))
    _err(ErrorCode.E_MALFORMED, tensor_to_numpy, FrameTensor(0, 99, (2,), bytes(8)))  # type: ignore[arg-type]
    out = tensor_to_numpy(FrameTensor(0, 3, (2,), bytes(8), 0))  # type: ignore[arg-type]
    assert out.shape == (2,) and out.dtype == np.float32
    _err(ErrorCode.E_UNSUPPORTED, tensor_to_numpy, FrameTensor(0, DType.F32, (2,), bytes(8), 2))  # type: ignore[arg-type]


def test_bf16_scalar_roundtrip():
    x = torch.tensor(-1.5, dtype=torch.bfloat16)
    y = tensor_to_torch(decode_frame(encode_frame(_act(tensor_from_array(0, x)))).tensors[0])
    assert y.shape == () and torch.equal(y.view(torch.int16), x.view(torch.int16))


def test_hello_list_too_long_is_limit():
    lim = Limits(max_list_items=1)
    _err(ErrorCode.E_LIMIT, encode_frame, Frame(MessageType.HELLO, control=_hello()), lim)
    data = encode_frame(Frame(MessageType.HELLO, control=_hello()))
    _err(ErrorCode.E_LIMIT, decode_frame, data, lim)


def test_mask_bits_type_and_bool_credits():
    t = tensor_from_array(0, np.ones(2, dtype=np.float32))
    _err(ErrorCode.E_MALFORMED, encode_frame, _act(t, token_mask=TokenMask(8, "a")))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CreditWindow(True)  # type: ignore[arg-type]
    w = CreditWindow(2)
    _err(ErrorCode.E_MALFORMED, w.consume, True)
    _err(ErrorCode.E_MALFORMED, w.grant, True)


def test_fuzz_mutations_only_raise_protocol_error():
    import random

    rng = random.Random(1234)
    seeds = [p.read_bytes() for p in sorted(FRAMES.glob("*.bin"))]
    allc = frozenset(Compression)
    for _ in range(5000):
        d = bytearray(rng.choice(seeds))
        for _ in range(rng.randint(1, 3)):
            op = rng.random()
            if op < 0.6 and d:
                d[rng.randrange(len(d))] = rng.randrange(256)
            elif op < 0.8:
                d.insert(rng.randrange(len(d) + 1), rng.randrange(256))
            elif d:
                del d[rng.randrange(len(d))]
        try:
            f = decode_frame(bytes(d), allowed_compressions=allc)
        except ProtocolError:
            continue
        assert encode_frame(f, allowed_compressions=allc) == bytes(d)  # forme canonique unique
