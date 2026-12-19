from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import socket

import pytest
import torch

from bench.t073_lan import BPS, PROFILE, exercise
from p2pinfer.calibration import MAX_DELTA, MAX_KL, ROWS, verify_dev
from p2pinfer.codec_negotiation import negotiate, offer
from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.lan import _Channel
from p2pinfer.protocol import Compression, Phase
from scripts.test_lan_cpu import pair


@pytest.fixture
def verified():
    return verify_dev(json.loads(PROFILE.read_text(encoding="utf-8")))


def test_policy(verified):
    def decision(v, cost=100, rows=ROWS):
        packet = offer(v, rows, Phase.PREFILL, BPS, cost)
        return negotiate(v, packet, packet)

    assert decision(verified) is Compression.INT8_MIXED
    assert decision(verified, rows=ROWS-1) is Compression.NONE
    assert decision(verified, 100_000_000) is Compression.NONE
    assert decision(replace(verified, kl=MAX_KL)) is Compression.NONE
    assert decision(replace(verified, delta_ppl=MAX_DELTA)) is Compression.NONE
    raw = offer(verified, ROWS, Phase.PREFILL, BPS, 1, Compression.NONE)
    mixed = offer(verified, ROWS, Phase.PREFILL, BPS, 1)
    assert negotiate(verified, raw, mixed) is Compression.NONE


@pytest.mark.parametrize("index,value", [(0, 0), (4, 255), (4, Phase.DECODE), (5, 255), (5, Compression.FP8)])
def test_bad_capabilities(verified, index, value):
    packet = offer(verified, ROWS, Phase.PREFILL, BPS, 0)
    with pytest.raises(ProtocolError) as exc:
        negotiate(verified, packet, packet[:index] + bytes([value]) + packet[index+1:])
    assert exc.value.code == ErrorCode.E_UNSUPPORTED


def test_disagreement(verified):
    packet = offer(verified, ROWS, Phase.PREFILL, BPS, 1)
    for bad in (packet[:-1], packet + b"x", offer(verified, 1, Phase.PREFILL, BPS, 1),
                offer(verified, ROWS, Phase.PREFILL, BPS+1, 1)):
        with pytest.raises(ProtocolError):
            negotiate(verified, packet, bad)
    with pytest.raises(ProtocolError) as exc:
        negotiate(verified, packet, packet[:6] + bytes(32) + packet[38:])
    assert exc.value.code == ErrorCode.E_MANIFEST_MISMATCH


def test_noise_local():
    pytest.importorskip("noise.connection")
    def run(sock, server):
        torch.set_num_threads(1)
        route = pair(sock, server, lambda _: True)
        sock.settimeout(10)
        return exercise(_Channel(sock, route, not server), server)

    a, b = socket.socketpair()
    with ThreadPoolExecutor(2) as pool, a, b:
        worker = pool.submit(run, a, True)
        client = pool.submit(run, b, False)
        result = client.result(timeout=30)
        assert worker.result(timeout=30) == result
        assert result["both_verified"]
        assert result["saved_bytes"] == (28628 if result["mode"] == "INT8_MIXED" else 0)
