"""T-364 — vérification locale CPU de preuves synthétiques signées."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from secrets import token_bytes
from statistics import median
from time import perf_counter_ns, time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p2pinfer.test_attestation_policy import BODY, DOMAIN, LocalTestPolicy, Verdict


def run(count=1000):
    signer = Ed25519PrivateKey.generate()
    other = Ed25519PrivateKey.generate()
    digest = sha256(b"local-test-worker").digest()
    challenge = token_bytes(32)
    policy = LocalTestPolicy(signer.public_key(), digest, challenge)
    now = int(time())

    def issue(key, start, end):
        body = BODY.pack(DOMAIN, key.public_key().public_bytes_raw(), digest,
                         challenge, start, end)
        return body + key.sign(body)

    valid = issue(signer, now, now + 60)
    cases = {
        Verdict.VALID_TEST: valid,
        Verdict.EXPIRED: issue(signer, now - 60, now),
        Verdict.UNKNOWN_ROOT: issue(other, now, now + 60),
        Verdict.BAD_SIGNATURE: valid[:-1] + bytes([valid[-1] ^ 1]),
    }
    results = []
    for expected, evidence in cases.items():
        samples = []
        for i in range(count + 20):
            start = perf_counter_ns()
            result = policy.evaluate(evidence, now=now)
            elapsed = perf_counter_ns() - start
            if result is not expected:
                raise RuntimeError("unexpected test verdict")
            if i >= 20:
                samples.append(elapsed)
        samples.sort()
        results.append({
            **result.export(), "count": len(samples),
            "median_us": median(samples) / 1000,
            "p95_us": samples[(95 * count - 1) // 100] / 1000,
        })
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
