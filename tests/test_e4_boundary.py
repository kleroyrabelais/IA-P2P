"""T-035 : comptabilité des octets de frontière E4, testée sur CPU (sans transformers ni GPU)."""

import numpy as np
import pytest
import torch

from bench.e4_boundary_bytes import (CountingLink, account, boundary_frame, check_rows, client_frame,
                                     link_row, max_positions_per_frame, return_frame, wire_estimate)
from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.protocol import Phase, encode_frame

D = 3584


def residual(n):
    return torch.zeros(n, D, dtype=torch.bfloat16)


@pytest.mark.parametrize("n", [1, 16, 4681])
def test_principal_is_d_times_b_per_position_with_114_descriptor_bytes(n):
    frame = boundary_frame(residual(n), 0, 0, Phase.PREFILL, 42)
    acc = account(frame, encode_frame(frame))
    assert acc["principal"]["bytes_per_position"] == D * 2 == 7168
    assert acc["principal"]["dims"] == [n, D] and acc["principal"]["dtype"] == "BF16"
    assert acc["annex_bytes"] == 0 and acc["annex_ratio"] == 0
    assert acc["descriptor_bytes"] == {"header": 60, "tensor_descriptors": 30, "sampling": 24, "crc": 0,
                                       "other": 0}
    assert acc["frame_bytes"] == 7168 * n + 114


def test_frame_beyond_tensor_cap_is_refused():
    assert max_positions_per_frame(D, 2) == 4681
    with pytest.raises(ProtocolError) as e:
        encode_frame(boundary_frame(residual(4682), 0, 0, Phase.PREFILL, 42))
    assert e.value.code is ErrorCode.E_LIMIT


def test_client_and_return_frames():
    f = client_frame(list(range(10)), 0, 0, Phase.PREFILL, 42)
    acc = account(f, encode_frame(f))
    assert acc["principal"]["name"] == "TOKEN_IDS" and acc["frame_bytes"] == 106 + 8 * 10
    for k, size in [(2, 168), (4, 216)]:
        r = return_frame(5, [[1, 2, 3]] * k, 1, 10, Phase.DECODE)
        acc = account(r, encode_frame(r))
        assert acc["frame_bytes"] == size
        assert acc["principal"]["name"] == "SAMPLED_TOKEN" and acc["principal"]["bytes"] == 8
        assert acc["annexes"][0]["name"] == "HOP_STATS"


def test_annexes_are_reported_separately():
    f = client_frame([1, 2, 3], 0, 0, Phase.PREFILL, 42, history=[1, 2, 3])
    acc = account(f, encode_frame(f))
    assert acc["principal"]["bytes"] == 24
    assert acc["annexes"] == [{"name": "PROMPT_HISTORY", "dtype": "I64", "dims": [3], "bytes": 24}]
    assert acc["annex_ratio"] == 1.0


def test_counting_link_transmits_frame_intact():
    link = CountingLink.open()
    try:
        x = torch.randn(300, D).to(torch.bfloat16)
        frame = boundary_frame(x, 3, 7, Phase.PREFILL, 42)
        before = (link.sent, link.received)
        got, data = link.transfer(frame)
        row = link_row("s0→s1", "Prefill", 300, frame, data, got, before, link)
        assert row["intact"] and link.sent == link.received == len(data) == 7168 * 300 + 114
        assert row["transport_app_bytes"] == {"sent": len(data), "received": len(data)}
        assert check_rows([row], D, 2) == []
    finally:
        link.close()


def test_check_rows_flags_a_wrong_volume():
    frame = boundary_frame(torch.zeros(4, 100, dtype=torch.bfloat16), 0, 0, Phase.DECODE, 1)
    row = {"link": "s0→s1", "phase": "Decode", "n": 4, "intact": True, **account(frame, encode_frame(frame))}
    assert check_rows([row], D, 2)


def test_wire_estimate_counts_segments():
    assert wire_estimate(1460) == 1500
    assert wire_estimate(1461) == 1461 + 80
    assert wire_estimate(7282) == 7282 + 5 * 40


def test_no_activation_values_in_accounting():
    frame = boundary_frame(torch.ones(2, D, dtype=torch.bfloat16), 0, 0, Phase.DECODE, 1)
    acc = account(frame, encode_frame(frame))
    assert "payload" not in str(acc) and isinstance(np.asarray(acc["principal"]["dims"]), np.ndarray)
