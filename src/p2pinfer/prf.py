"""Générateur d'aléa à compteur (CDC §2.6 points 5 et 7, §9.6).

Implémentation pure Python de Philox4x32-10 (Salmon et al., Random123), sans dépendance torch.

Correspondance normative (version ``PRF_VERSION = 1``)
------------------------------------------------------
Tout tirage est ``u = prf_uniform(seed, session_id, token_index, draw_index)`` :

* ``seed`` : entier non signé 64 bits ; ``session_id`` : exactement 16 octets ;
  ``token_index`` : entier non signé 64 bits ; ``draw_index`` : entier non signé 32 bits.
* **Clé** (2 × u32) : ``h = SHA-256(b"p2pinfer/prf/v1\\x00" || session_id || seed en u64 little-endian)`` ;
  ``k0 = u32_le(h[0:4])``, ``k1 = u32_le(h[4:8])`` (troncature à 64 bits). Voir ``derive_key``.
* **Compteur** (4 × u32) : ``c0 = token_index & 0xFFFFFFFF``, ``c1 = token_index >> 32``,
  ``c2 = draw_index``, ``c3 = 0`` (réservé, toujours nul en v1).
* **Sortie** : ``(x0, x1, x2, x3) = philox4x32_10(c, k)`` puis
  ``m = (x0 >> 5) * 2**26 + (x1 >> 6)`` (53 bits) et ``u = m / 2**53`` ∈ [0, 1).
  ``x2`` et ``x3`` sont ignorés.

Tout nœud qui exécute le même index obtient donc exactement le même tirage (retries, hedging,
reprises, audits).
"""

from __future__ import annotations

import hashlib

from .errors import ErrorCode, P2PError

PRF_VERSION = 1
KEY_DOMAIN = b"p2pinfer/prf/v1\x00"

_M0 = 0xD2511F53
_M1 = 0xCD9E8D57
_W0 = 0x9E3779B9
_W1 = 0xBB67AE85
_MASK32 = 0xFFFFFFFF
_MASK64 = 0xFFFFFFFFFFFFFFFF
_ROUNDS = 10


def _check_uint(name: str, value: object, bits: int) -> int:
    """Valide un entier non signé de ``bits`` bits (bool refusé)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise P2PError(ErrorCode.E_MALFORMED, f"{name} doit être un entier")
    if value < 0 or value >> bits:
        raise P2PError(ErrorCode.E_MALFORMED, f"{name} hors plage u{bits}")
    return value


def philox4x32_10(counter: tuple[int, int, int, int] | list[int],
                  key: tuple[int, int] | list[int]) -> tuple[int, int, int, int]:
    """Bloc Philox4x32 à 10 tours : 4 mots de compteur, 2 mots de clé -> 4 mots u32."""
    if not isinstance(counter, (tuple, list)) or not isinstance(key, (tuple, list)):
        raise P2PError(ErrorCode.E_MALFORMED, "philox: compteur et clé doivent être des tuples/listes")
    if len(counter) != 4 or len(key) != 2:
        raise P2PError(ErrorCode.E_MALFORMED, "philox: 4 mots de compteur et 2 mots de clé attendus")
    c0, c1, c2, c3 = (_check_uint("counter", c, 32) for c in counter)
    k0, k1 = (_check_uint("key", k, 32) for k in key)
    for r in range(_ROUNDS):
        if r:
            # Incrément de clé (Weyl) avant chaque tour sauf le premier
            k0 = (k0 + _W0) & _MASK32
            k1 = (k1 + _W1) & _MASK32
        p0 = _M0 * c0
        p1 = _M1 * c2
        c0, c1, c2, c3 = (
            ((p1 >> 32) ^ c1 ^ k0) & _MASK32,
            p1 & _MASK32,
            ((p0 >> 32) ^ c3 ^ k1) & _MASK32,
            p0 & _MASK32,
        )
    return c0, c1, c2, c3


def derive_key(seed: int, session_id: bytes) -> tuple[int, int]:
    """Clé Philox de session : SHA-256(domaine || session_id || seed_le64) tronqué à 64 bits."""
    _check_uint("seed", seed, 64)
    if not isinstance(session_id, (bytes, bytearray)) or len(session_id) != 16:
        raise P2PError(ErrorCode.E_MALFORMED, "session_id doit faire exactement 16 octets")
    h = hashlib.sha256(KEY_DOMAIN + bytes(session_id) + seed.to_bytes(8, "little")).digest()
    return int.from_bytes(h[0:4], "little"), int.from_bytes(h[4:8], "little")


def prf_words(seed: int, session_id: bytes, token_index: int,
              draw_index: int) -> tuple[int, int, int, int]:
    """Les 4 mots Philox bruts pour (seed, session, index de token, indice de tirage)."""
    key = derive_key(seed, session_id)
    _check_uint("token_index", token_index, 64)
    _check_uint("draw_index", draw_index, 32)
    ctr = (token_index & _MASK32, token_index >> 32, draw_index, 0)
    return philox4x32_10(ctr, key)


def prf_uint53(seed: int, session_id: bytes, token_index: int, draw_index: int) -> int:
    """Entier 53 bits du tirage (forme exacte, utile aux vecteurs de conformité)."""
    x0, x1, _, _ = prf_words(seed, session_id, token_index, draw_index)
    return ((x0 >> 5) << 26) | (x1 >> 6)


def prf_uniform(seed: int, session_id: bytes, token_index: int, draw_index: int) -> float:
    """Tirage uniforme ``u`` ∈ [0, 1) à 53 bits de précision (exactement représentable)."""
    return prf_uint53(seed, session_id, token_index, draw_index) / 9007199254740992.0  # 2**53
