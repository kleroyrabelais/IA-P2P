"""Génère conformance/kat/ : références KAT signées par classe numérique CPU (§5.7, §16.4 (f)).

Usage : ``py conformance/gen_kat.py`` depuis la racine. Changer une référence = changer de
version de KAT (``KAT_VERSION``).

ATTENTION : la graine Ed25519 ci-dessous est une CLÉ DE TEST PUBLIQUE, connue de tous.
Elle ne DOIT JAMAIS figurer parmi les clés de confiance de production.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402

from p2pinfer.qualification import KAT_CONFIGS, KAT_VERSION, build_kat_reference, public_key_hex  # noqa: E402

# --- CLÉ DE TEST UNIQUEMENT (TEST-ONLY, NE PAS UTILISER EN PRODUCTION) ---
TEST_ONLY_KAT_KEY_ID = "test-only-kat-publisher"
TEST_ONLY_KAT_KEY_SEED = bytes.fromhex("ca75" * 16)

OUT = ROOT / "conformance" / "kat"


def build() -> dict[str, dict]:
    files = {f"reference_{dt}.json": build_kat_reference(dt, TEST_ONLY_KAT_KEY_SEED, TEST_ONLY_KAT_KEY_ID)
             for dt in sorted(KAT_CONFIGS)}
    files["index.json"] = {
        "kat_version": KAT_VERSION,
        "trusted_keys": {TEST_ONLY_KAT_KEY_ID: public_key_hex(
            Ed25519PrivateKey.from_private_bytes(TEST_ONLY_KAT_KEY_SEED))},
        "references": {name: ref["numerical_class"] for name, ref in files.items()},
    }
    return files


def dump(obj: dict) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, obj in build().items():
        (OUT / name).write_text(dump(obj), encoding="utf-8")
    print(f"écrit {OUT}")


if __name__ == "__main__":
    main()
