"""Tests du générateur à compteur Philox4x32-10 (§9.6)."""

import json
from pathlib import Path

import pytest

from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.prf import derive_key, philox4x32_10, prf_uint53, prf_uniform, prf_words

VECTORS = Path(__file__).resolve().parent.parent / "conformance" / "prf" / "vectors.json"
SID = bytes(range(16))


def _w(s: str) -> list[int]:
    return [int(x, 16) for x in s.split()]


@pytest.mark.parametrize("ctr,key,expected", [
    ("00000000 00000000 00000000 00000000", "00000000 00000000",
     "6627e8d5 e169c58d bc57ac4c 9b00dbd8"),
    ("ffffffff ffffffff ffffffff ffffffff", "ffffffff ffffffff",
     "408f276d 41c83b0e a20bc7c6 6d5451fd"),
    ("243f6a88 85a308d3 13198a2e 03707344", "a4093822 299f31d0",
     "d16cfe09 94fdcceb 5001e420 24126ea1"),
])
def test_random123_kat(ctr, key, expected):
    assert list(philox4x32_10(_w(ctr), _w(key))) == _w(expected)


def test_conformance_vectors():
    data = json.loads(VECTORS.read_text(encoding="utf-8"))
    assert data["prf_version"] == 1
    for v in data["philox_kat"]:
        out = philox4x32_10([int(x, 16) for x in v["counter"]], [int(x, 16) for x in v["key"]])
        assert [f"{w:08x}" for w in out] == v["output"]
    for v in data["prf"]:
        args = (int(v["seed"]), bytes.fromhex(v["session_id"]), int(v["token_index"]), v["draw_index"])
        assert [f"{w:08x}" for w in derive_key(args[0], args[1])] == v["key"]
        assert [f"{w:08x}" for w in prf_words(*args)] == v["words"]
        assert prf_uint53(*args) == int(v["uint53"], 16)
        assert prf_uniform(*args) == v["u"]


def test_counter_mapping():
    # Le compteur est (tok_lo, tok_hi, draw, 0) et la clé dérive de (session, seed)
    key = derive_key(5, SID)
    tok = (3 << 32) | 9
    assert prf_words(5, SID, tok, 11) == philox4x32_10((9, 3, 11, 0), key)


def test_deterministic_and_distinct():
    a = prf_uniform(7, SID, 10, 0)
    assert a == prf_uniform(7, SID, 10, 0)
    others = {prf_uniform(7, SID, 11, 0), prf_uniform(7, SID, 10, 1),
              prf_uniform(8, SID, 10, 0), prf_uniform(7, bytes(16), 10, 0)}
    assert a not in others and len(others) == 4


def test_range_and_mean():
    us = [prf_uniform(1, SID, i, 0) for i in range(5000)]
    assert all(0.0 <= u < 1.0 for u in us)
    assert abs(sum(us) / len(us) - 0.5) < 0.02


@pytest.mark.parametrize("args", [
    (-1, SID, 0, 0), (1 << 64, SID, 0, 0), (0, SID, -1, 0), (0, SID, 1 << 64, 0),
    (0, SID, 0, 1 << 32), (0, SID, 0, -1), (True, SID, 0, 0), (0.5, SID, 0, 0),
    (0, bytes(15), 0, 0), (0, bytes(17), 0, 0), (0, "x" * 16, 0, 0),
])
def test_refuses_bad_input(args):
    with pytest.raises(P2PError) as e:
        prf_uniform(*args)
    assert e.value.code == ErrorCode.E_MALFORMED


def test_philox_refuses_bad_words():
    with pytest.raises(P2PError):
        philox4x32_10((0, 0, 0), (0, 0))
    with pytest.raises(P2PError):
        philox4x32_10((0, 0, 0, 1 << 32), (0, 0))
    # Régression : un non-séquence levait TypeError au lieu de P2PError
    with pytest.raises(P2PError):
        philox4x32_10(5, (0, 0))
    with pytest.raises(P2PError):
        philox4x32_10((0, 0, 0, 0), None)
