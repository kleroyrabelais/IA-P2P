"""SESSION_OPEN / SESSION_ACK, dtypes négociés au décodage, E_PEER_LOST (CDC §2.6, §7.5, §7.6, §9.6)."""

from __future__ import annotations

import io
import struct
from dataclasses import replace

import numpy as np
import pytest

from p2pinfer.errors import ErrorCode, P2PError, ProtocolError
from p2pinfer.protocol import (
    ERROR_CODE_IDS, HEADER_SIZE, DType, ErrorMessage, Frame, Limits, MessageType, OutputOption, Phase,
    PrivacyProfile, SessionAck, SessionOpen, decode_frame, encode_frame, make_recv_exact, read_frame,
    read_frame_async, tensor_from_array,
)
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import params_from_session_open, session_open_from_params

SID = bytes(range(16))
SHA = "cd" * 32


def _err(code, fn, *a, **kw):
    with pytest.raises(ProtocolError) as ei:
        fn(*a, **kw)
    assert ei.value.code is code, str(ei.value)


def _open(**kw) -> SessionOpen:
    base = dict(max_context=64, output_option=OutputOption.A, temperature=0.1 + 0.2, top_k=5, top_p=0.95,
                min_p=5e-324, repetition_penalty=1.1, presence_penalty=-0.0, frequency_penalty=-1.5,
                seed=(1 << 64) - 1, privacy=PrivacyProfile.TRUSTED, numeric_class="cls-a",
                manifest_sha256=SHA, logit_bias=((0, -100.0), (3, 1e-300)))
    base.update(kw)
    return SessionOpen(**base)


def _frame(c, sid=SID) -> Frame:
    return Frame(MessageType.SESSION_OPEN, sid, 9, control=c)


def _bits(x: float) -> bytes:
    return struct.pack("<d", x)


def test_session_open_roundtrip_is_bit_exact():
    f = _frame(_open())
    got = decode_frame(encode_frame(f)).control
    assert got == f.control
    for name in ("temperature", "top_p", "min_p", "repetition_penalty", "presence_penalty",
                 "frequency_penalty"):
        assert _bits(getattr(got, name)) == _bits(getattr(f.control, name)), name
    assert _bits(got.presence_penalty) == _bits(-0.0)
    assert [(_bits(v)) for _, v in got.logit_bias] == [_bits(-100.0), _bits(1e-300)]
    assert isinstance(got.output_option, OutputOption) and isinstance(got.privacy, PrivacyProfile)


def test_session_ack_roundtrip():
    f = Frame(MessageType.SESSION_ACK, SID, 9, control=SessionAck(64))
    assert decode_frame(encode_frame(f)) == f


@pytest.mark.parametrize("kw", [
    {"temperature": float("nan")}, {"top_p": float("inf")}, {"min_p": True},
    {"logit_bias": ((3, 1.0), (1, 1.0))}, {"logit_bias": ((3, 1.0), (3, 2.0))},
    {"logit_bias": ((1, float("nan")),)}, {"logit_bias": [(1, 1.0)]}, {"max_context": 0},
    {"seed": -1}, {"top_k": 1 << 32}, {"numeric_class": ""}, {"manifest_sha256": "AB" * 32},
    {"output_option": 7}, {"privacy": 0},
])
def test_session_open_invalid_fields_refused_on_encode(kw):
    _err(ErrorCode.E_MALFORMED, encode_frame, _frame(_open(**kw)))


def test_session_open_bias_limit_on_encode_and_decode():
    lim = Limits(max_logit_bias=1)
    _err(ErrorCode.E_LIMIT, encode_frame, _frame(_open()), lim)
    _err(ErrorCode.E_LIMIT, decode_frame, encode_frame(_frame(_open())), lim)


def test_session_types_require_session_id_and_control():
    _err(ErrorCode.E_MALFORMED, encode_frame, _frame(_open(), sid=bytes(16)))
    _err(ErrorCode.E_MALFORMED, encode_frame, Frame(MessageType.SESSION_ACK, bytes(16), control=SessionAck(1)))
    _err(ErrorCode.E_MALFORMED, encode_frame, Frame(MessageType.SESSION_OPEN, SID))
    _err(ErrorCode.E_MALFORMED, encode_frame, Frame(MessageType.SESSION_ACK, SID, control=_open()))
    _err(ErrorCode.E_MALFORMED, encode_frame, Frame(MessageType.SESSION_ACK, SID, control=SessionAck(0)))


def test_session_open_trailing_byte_in_control_is_refused():
    data = bytearray(encode_frame(_frame(_open())))
    # allonge le corps de contrôle d'un octet (longueur de contrôle et body_length cohérents)
    clen = struct.unpack_from("<I", data, HEADER_SIZE)[0]
    struct.pack_into("<I", data, HEADER_SIZE, clen + 1)
    struct.pack_into("<Q", data, 52, struct.unpack_from("<Q", data, 52)[0] + 1)
    _err(ErrorCode.E_MALFORMED, decode_frame, bytes(data) + b"\x00")


def test_params_conversion_is_exact_and_validated():
    p = SamplingParams(temperature=0.7, top_k=3, top_p=0.9, min_p=0.05, repetition_penalty=1.2,
                       presence_penalty=0.3, frequency_penalty=-0.1, logit_bias={9: 2.5, 1: -3.0}, seed=77)
    c = session_open_from_params(p, 32, "cls", SHA)
    assert c.logit_bias == ((1, -3.0), (9, 2.5)) and c.privacy is PrivacyProfile.LOCAL
    back = params_from_session_open(decode_frame(encode_frame(_frame(c))).control, vocab=16)
    for name in ("temperature", "top_k", "top_p", "min_p", "repetition_penalty", "presence_penalty",
                 "frequency_penalty", "logit_bias", "seed"):
        assert getattr(back, name) == getattr(p, name), name
    with pytest.raises(P2PError) as ei:
        params_from_session_open(c, vocab=8)  # id 9 hors vocabulaire
    assert ei.value.code is ErrorCode.E_MALFORMED
    with pytest.raises(P2PError):
        params_from_session_open(replace(c, temperature=1000.0), vocab=16)


# --- dtypes négociés ------------------------------------------------------------------------------

def _act(arr) -> Frame:
    return Frame(MessageType.ACTIVATION, SID, 1, 0, 0, Phase.DECODE, (tensor_from_array(0, arr),))


def test_decode_rejects_dtype_not_negotiated():
    data = encode_frame(_act(np.ones(4, dtype=np.float16)))
    allowed = frozenset({DType.F32, DType.I64})
    _err(ErrorCode.E_NUMERIC_CLASS, decode_frame, data, allowed_dtypes=allowed)
    _err(ErrorCode.E_NUMERIC_CLASS, read_frame, make_recv_exact(io.BytesIO(data)), allowed_dtypes=allowed)
    assert decode_frame(data).tensors[0].dtype is DType.F16  # sans contrainte : accepté
    ok = encode_frame(_act(np.ones(4, dtype=np.float32)))
    assert decode_frame(ok, allowed_dtypes=allowed).tensors[0].dtype is DType.F32


def test_read_frame_async_honours_dtypes_and_hook():
    import asyncio

    data = encode_frame(_act(np.ones(4, dtype=np.float16)))
    buf = io.BytesIO(data)

    async def rx(n):
        return buf.read(n)

    seen = []
    with pytest.raises(ProtocolError) as ei:
        asyncio.run(read_frame_async(rx, allowed_dtypes={DType.F32}, on_header=seen.append))
    assert ei.value.code is ErrorCode.E_NUMERIC_CLASS and len(seen) == 1


def test_on_header_runs_before_body_is_read():
    data = encode_frame(_act(np.ones(4, dtype=np.float32)))
    calls = []

    def rx(n):
        calls.append(n)
        return data[:n] if len(calls) == 1 else data[HEADER_SIZE:HEADER_SIZE + n]

    def refuse(h):
        assert h.message_type is MessageType.ACTIVATION and h.session_id == SID
        raise ProtocolError(ErrorCode.E_LIMIT, "plafond")

    _err(ErrorCode.E_LIMIT, read_frame, rx, on_header=refuse)
    assert calls == [HEADER_SIZE]  # corps jamais lu
    calls.clear()
    assert read_frame(rx, on_header=lambda h: None).tensors[0].dims == (4,)


# --- E_PEER_LOST ----------------------------------------------------------------------------------

def test_peer_lost_is_recoverable_and_on_the_wire():
    e = P2PError(ErrorCode.E_PEER_LOST, "x")
    assert not e.fatal and e.recovery == "select_other_node"
    assert ERROR_CODE_IDS[ErrorCode.E_PEER_LOST] == 13
    f = Frame(MessageType.ERROR, SID, control=ErrorMessage(ErrorCode.E_PEER_LOST, 4, "saut perdu"))
    got = decode_frame(encode_frame(f))
    assert got == f and not got.control.fatal
