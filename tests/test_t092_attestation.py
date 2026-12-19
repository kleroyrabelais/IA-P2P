"""T-365 — refus et limites de la politique locale."""

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from p2pinfer.test_attestation_policy import BODY, DOMAIN, LocalTestPolicy, Verdict

KEY = Ed25519PrivateKey.generate()
OTHER = Ed25519PrivateKey.generate()
POLICY = LocalTestPolicy(KEY.public_key(), b"d" * 32, b"c" * 32)


def issue(start=100, end=400, key=KEY, digest=POLICY.expected_digest,
          challenge=POLICY.challenge, domain=DOMAIN):
    body = BODY.pack(domain, key.public_key().public_bytes_raw(), digest,
                     challenge, start, end)
    return body + key.sign(body)


VALID = issue()


@pytest.mark.parametrize("proof,now,expected", [
    (VALID, 100, Verdict.VALID_TEST),
    (VALID, 399, Verdict.VALID_TEST),
    (VALID, 400, Verdict.EXPIRED),
    (VALID, 401, Verdict.EXPIRED),
    (VALID, 99, Verdict.FUTURE),
    (VALID, True, Verdict.INVALID_WINDOW),
    (issue(end=401), 100, Verdict.INVALID_WINDOW),
    (issue(end=100), 100, Verdict.INVALID_WINDOW),
    (issue(end=99), 100, Verdict.INVALID_WINDOW),
    (issue(key=OTHER), 100, Verdict.UNKNOWN_ROOT),
    (VALID[:BODY.size] + OTHER.sign(VALID[:BODY.size]), 100, Verdict.BAD_SIGNATURE),
    (issue(end=300)[:BODY.size] + VALID[BODY.size:], 100, Verdict.BAD_SIGNATURE),
    (issue(digest=b"x"*32), 100, Verdict.WRONG_CONTEXT),
    (issue(challenge=b"x"*32), 100, Verdict.WRONG_CONTEXT),
    (issue(domain=b"other"), 100, Verdict.MALFORMED),
    (VALID[:-1], 100, Verdict.MALFORMED),
    (VALID + b"x", 100, Verdict.MALFORMED),
    (None, 100, Verdict.MALFORMED),
])
def test_verdict_after_success(proof, now, expected):
    assert POLICY.evaluate(VALID, now=100) is Verdict.VALID_TEST
    result = POLICY.evaluate(proof, now=now)
    assert result is expected
    assert result.export() == {
        "policy": "local_test_v1", "verdict": expected.value,
        "production_trusted": False, "production_error": "E_UNTRUSTED",
    }


def test_invalid_policy():
    with pytest.raises(ValueError, match="E_UNTRUSTED"):
        LocalTestPolicy(KEY.public_key(), b"", POLICY.challenge)
