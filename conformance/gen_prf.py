"""Génère conformance/prf/vectors.json (vecteurs normatifs du générateur à compteur, §9.6).

Usage : ``py conformance/gen_prf.py`` depuis la racine. Changer un vecteur = changer de version.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from p2pinfer.prf import PRF_VERSION, derive_key, philox4x32_10, prf_uint53, prf_words  # noqa: E402

# Vecteurs connus publiés par Random123 (kat_vectors, philox4x32_10)
PHILOX_KAT = [
    ([0, 0, 0, 0], [0, 0]),
    ([0xFFFFFFFF] * 4, [0xFFFFFFFF] * 2),
    ([0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344], [0xA4093822, 0x299F31D0]),
]

PRF_CASES = [
    (0, bytes(16), 0, 0),
    (0, bytes(16), 0, 1),
    (0, bytes(16), 1, 0),
    (1, bytes(16), 0, 0),
    (42, bytes(range(16)), 7, 0),
    (42, bytes(range(16)), 7, 2),
    (0xFFFFFFFFFFFFFFFF, b"\xff" * 16, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFF),
    (123456789, bytes.fromhex("00112233445566778899aabbccddeeff"), 1 << 32, 3),
]


def _hex(words) -> list[str]:
    return [f"{w:08x}" for w in words]


def build() -> dict:
    philox = [{"counter": _hex(c), "key": _hex(k), "output": _hex(philox4x32_10(c, k))}
              for c, k in PHILOX_KAT]
    prf = []
    for seed, sid, tok, draw in PRF_CASES:
        m = prf_uint53(seed, sid, tok, draw)
        prf.append({
            "seed": str(seed), "session_id": sid.hex(), "token_index": str(tok),
            "draw_index": draw, "key": _hex(derive_key(seed, sid)),
            "words": _hex(prf_words(seed, sid, tok, draw)),
            "uint53": f"{m:014x}", "u": m / 2**53,
        })
    return {"prf_version": PRF_VERSION, "algorithm": "philox4x32-10", "philox_kat": philox, "prf": prf}


def main() -> None:
    out = ROOT / "conformance" / "prf" / "vectors.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), indent=2) + "\n", encoding="utf-8")
    print(f"écrit {out}")


if __name__ == "__main__":
    main()
