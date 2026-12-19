"""T-089, T-358 et T-359 : parité et refus atomiques."""
import hashlib
import struct

import pytest
import torch

from bench.t089_ssm_cpu import run
from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.t089_ssm import HEADER, MAX_POSITION, TinySSM, VOCAB


def test_oracle_and_restore():
    report = run((1, 16, 128))
    assert report["state_bytes"] == 128
    assert report["oracle_max_abs"] <= 1e-6 and report["oracle_top1_exact"]
    assert all(row["bit_exact"] and row["snapshot_bytes"] == 200 for row in report["cuts"])


def test_memory_and_rollback():
    m = TinySSM()
    m.step(2, 0)
    saved = m.snapshot()
    expected = m.step(3, 1)
    assert not torch.equal(expected, TinySSM().step(3, 0))
    m.step(7, 2)
    m.restore(saved, 1)
    assert torch.equal(expected, m.step(3, 1))


def rehash(body):
    return body + hashlib.sha256(body).digest()


@pytest.mark.parametrize("case,code", [
    ("truncated", ErrorCode.E_MALFORMED),
    ("oversized", ErrorCode.E_MALFORMED),
    ("revision", ErrorCode.E_MANIFEST_MISMATCH),
    ("position", ErrorCode.E_INVALID_STATE),
    ("bool", ErrorCode.E_INVALID_STATE),
    ("corrupt", ErrorCode.E_MALFORMED),
    ("version", ErrorCode.E_VERSION),
    ("limit", ErrorCode.E_LIMIT),
    ("nan", ErrorCode.E_MALFORMED),
    ("huge", ErrorCode.E_MALFORMED),
])
def test_atomic_refusal(case, code):
    source = TinySSM(seed=90 if case == "revision" else 89)
    source.step(1, 0)
    data = source.snapshot()
    body = data[:-32]
    position = 1
    if case == "truncated":
        data = data[:-1]
    elif case == "oversized":
        data += b"x"
    elif case == "corrupt":
        data = bytes([data[0] ^ 1]) + data[1:]
    elif case == "version":
        data = rehash(b"SSM2" + body[4:])
    elif case == "position":
        position = 2
    elif case == "bool":
        position = True
    elif case == "limit":
        position = MAX_POSITION + 1
        data = rehash(HEADER.pack(b"SSM1", source.revision, position) + body[HEADER.size:])
    elif case in ("nan", "huge"):
        data = rehash(body[:-4] + struct.pack("<f", float("nan") if case == "nan" else 10))
    target = TinySSM()
    target.step(5, 0)
    before = target.snapshot()
    with pytest.raises(EngineError) as exc:
        target.restore(data, position)
    assert exc.value.code == code
    assert target.snapshot() == before


@pytest.mark.parametrize("token,pos", [(True, 0), (-1, 0), (VOCAB, 0), (1, 1), (1, False)])
def test_bad_step(token, pos):
    m = TinySSM()
    before = m.snapshot()
    with pytest.raises(EngineError):
        m.step(token, pos)
    assert m.snapshot() == before
