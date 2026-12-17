from dataclasses import replace
import struct

import pytest
import torch

from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.prefill_codec import HEADER, MixedProfile, decode_prefill, encode_prefill, prefer_mixed
from p2pinfer.protocol import Phase

P = MixedProfile("a" * 64, 14, 8, (1, 7))
PREFILL = Phase.PREFILL


@pytest.mark.parametrize("channels", [(1, 7), (), (0,)])
def test_round_trip(channels):
    p = replace(P, outliers=channels)
    x = torch.randn((8, 8200), generator=torch.Generator().manual_seed(7)).bfloat16().T
    x[0] = 0
    x[:, list(channels)] = 1024
    wire = encode_prefill(x, p, phase=PREFILL)
    assert len(wire) == HEADER.size + len(x) * (4 + 8 + len(channels))
    y = decode_prefill(wire, p, rows=len(x), phase=PREFILL)
    assert torch.equal(y[:, list(channels)], x[:, list(channels)])
    assert (x.float() - y.float()).abs().max() < 0.03
    assert y.dtype == torch.bfloat16
    assert encode_prefill(x, p, phase=PREFILL) == wire


def test_canonical_bytes_and_round_nearest_even():
    x = torch.tensor([[127, 3, 0.5, 1.5, -1.5, -127, 0, -2]], dtype=torch.bfloat16)
    wire = encode_prefill(x, P, phase=PREFILL)
    assert wire[HEADER.size:] == struct.pack("<f6b2e", 1, 127, 0, 2, -2, -127, 0, 3, -2)


@pytest.mark.parametrize("channels", [(True,), (1, 1), (-1,), (2, 1), (8,), list(range(2)), tuple(range(8))])
def test_bad_channels(channels):
    with pytest.raises(ProtocolError):
        replace(P, outliers=channels)


def test_refuse_before_output(monkeypatch):
    x = torch.zeros((1, 8), dtype=torch.bfloat16)
    wire = encode_prefill(x, P, phase=PREFILL)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: pytest.fail("allocation avant validation"))
    for offset, value in [(0, b"bad"), (HEADER.size, struct.pack("<f", float("nan"))),
                          (HEADER.size, bytes(4)), (HEADER.size, struct.pack("<f", 1e38)),
                          (HEADER.size+4, b"\x80"), (len(wire)-2, struct.pack("<e", float("inf")))]:
        with pytest.raises(ProtocolError):
            decode_prefill(wire[:offset]+value+wire[offset+len(value):], P, rows=1, phase=PREFILL)
    for payload in (wire[:-1], wire+b"x", bytearray(wire)):
        with pytest.raises(ProtocolError):
            decode_prefill(payload, P, rows=1, phase=PREFILL)
    for p in (replace(P, boundary=1), replace(P, outliers=(0, 2)), replace(P, manifest_sha256="b"*64)):
        with pytest.raises(ProtocolError) as err:
            decode_prefill(wire, p, rows=1, phase=PREFILL)
        assert err.value.code == ErrorCode.E_MANIFEST_MISMATCH
    with pytest.raises(ProtocolError) as err:
        decode_prefill(wire, replace(P, width=3584), rows=4682, phase=PREFILL)
    assert err.value.code == ErrorCode.E_LIMIT


def test_invalid_input_and_phase():
    x = torch.zeros((1, 8), dtype=torch.bfloat16)
    for item in (x.float(), x[:, :5], x.fill_(float("nan")).clone(), x.fill_(1e6)):
        with pytest.raises(ProtocolError):
            encode_prefill(item, P, phase=PREFILL)
    for phase in (Phase.DECODE, Phase.SPECULATIVE, 1):
        with pytest.raises(ProtocolError):
            encode_prefill(x, P, phase=phase)
        with pytest.raises(ProtocolError):
            decode_prefill(b"", P, rows=1, phase=phase)


def test_cost_and_quality():
    p = replace(P, width=1024)
    options = dict(phase=PREFILL, link_bps=20_000_000, encode_ms=1, decode_ms=1,
                   kl=0.01, max_kl=0.02, delta_ppl=0.02, max_delta_ppl=0.03)
    assert prefer_mixed(p, 32, **options)
    assert not prefer_mixed(p, 31, **options)
    assert not prefer_mixed(replace(p, outliers=()), 32, **options)
    for edit in (dict(phase=Phase.DECODE), dict(kl=0.02), dict(delta_ppl=0.03),
                 dict(link_bps=10**9), dict(link_bps=(32 * (1024 - 6) - HEADER.size) * 4000)):
        assert not prefer_mixed(p, 32, **(options | edit))
    for edit in (dict(link_bps=True), dict(kl=float("nan")), dict(max_kl=float("inf")), dict(encode_ms=-1)):
        with pytest.raises(ProtocolError):
            prefer_mixed(p, 32, **(options | edit))
