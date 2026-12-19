"""T-092 — évaluation locale uniquement, sans autorisation de production."""

from dataclasses import dataclass
from enum import Enum
from struct import Struct

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

DOMAIN = b"P2P-test-att-v1!"
BODY = Struct(">16s32s32s32sQQ")
MAX_LIFETIME = 300


class Verdict(Enum):
    VALID_TEST = "valid_test_only"
    MALFORMED = "malformed"
    UNKNOWN_ROOT = "unknown_root"
    BAD_SIGNATURE = "bad_signature"
    WRONG_CONTEXT = "wrong_context"
    INVALID_WINDOW = "invalid_window"
    FUTURE = "future"
    EXPIRED = "expired"

    def export(self) -> dict[str, str | bool]:
        return {
            "policy": "local_test_v1",
            "verdict": self.value,
            "production_trusted": False,
            "production_error": "E_UNTRUSTED",
        }


@dataclass(frozen=True)
class LocalTestPolicy:
    root: Ed25519PublicKey
    expected_digest: bytes
    challenge: bytes

    def __post_init__(self):
        if not isinstance(self.root, Ed25519PublicKey):
            raise ValueError("E_UNTRUSTED")
        for field in (self.expected_digest, self.challenge):
            if type(field) is not bytes or len(field) != 32:
                raise ValueError("E_UNTRUSTED")

    def evaluate(self, evidence: bytes, *, now: int) -> Verdict:
        """now est l'heure Unix locale en secondes, indépendante du signataire."""
        if type(evidence) is not bytes or len(evidence) != BODY.size + 64:
            return Verdict.MALFORMED
        if type(now) is not int or not 0 <= now < 2**64:
            return Verdict.INVALID_WINDOW
        domain, root, digest, challenge, issued, expires = BODY.unpack_from(evidence)
        if domain != DOMAIN:
            return Verdict.MALFORMED
        if root != self.root.public_bytes_raw():
            return Verdict.UNKNOWN_ROOT
        try:
            self.root.verify(evidence[BODY.size:], evidence[:BODY.size])
        except InvalidSignature:
            return Verdict.BAD_SIGNATURE
        if digest != self.expected_digest or challenge != self.challenge:
            return Verdict.WRONG_CONTEXT
        if not 0 < expires - issued <= MAX_LIFETIME:
            return Verdict.INVALID_WINDOW
        if now < issued:
            return Verdict.FUTURE
        if now >= expires:
            return Verdict.EXPIRED
        return Verdict.VALID_TEST
