from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jsonschema import Draft202012Validator
from openapi_spec_validator.readers import read_from_filename
import pytest

from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.receipts import Ledger, Terms, WINDOW, countersign, offer

NOW = 1_800_000_000
A, B = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
TERMS = Terms(b"s"*16, 2**64-1, b"a"*32, b"b"*32, A.public_key().public_bytes_raw(),
              B.public_key().public_bytes_raw(), "W", 123, b"c"*32, b"d"*32)


def packet(terms=TERMS):
    return countersign(offer(terms, A, 3, now=NOW), terms, B, now=NOW)


def denied(fn, code=ErrorCode.E_UNTRUSTED):
    with pytest.raises(ProtocolError) as err:
        fn()
    assert err.value.code == code


def test_receipt_openapi():
    path = Path(__file__).parents[1] / "schemas/control-plane.openapi.yaml"
    doc, _ = read_from_filename(str(path))
    Draft202012Validator({"components": doc["components"],
                           "$ref": "#/components/schemas/Receipt"}).validate(json.loads(packet()))


def test_expiry_duplicate_and_amount_conflict(tmp_path):
    p = packet()
    other = replace(TERMS, quantity=124)
    with closing(Ledger(tmp_path / "ledger")) as ledger:
        digest, created = ledger.record(p, TERMS, now=NOW)
        assert created
        assert ledger.record(p, TERMS, now=NOW+WINDOW-1) == (digest, False)
        denied(lambda: ledger.record(p, TERMS, now=NOW+WINDOW))
        denied(lambda: ledger.record(p, TERMS, now=NOW-6))
        denied(lambda: ledger.record(packet(other), other, now=NOW), ErrorCode.E_INVALID_STATE)
        denied(lambda: ledger.transition(digest, "dispute", now=NOW+WINDOW), ErrorCode.E_INVALID_STATE)


def test_concurrent_reopen(tmp_path):
    p = packet()
    def submit(_):
        with closing(Ledger(tmp_path / "ledger")) as ledger:
            return ledger.record(p, TERMS, now=NOW)[1]
    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(submit, range(10))) == 1


def test_audit_appeal_and_redaction(tmp_path):
    with closing(Ledger(tmp_path / "ledger")) as ledger:
        digest, _ = ledger.record(packet(), TERMS, now=NOW)
        denied(lambda: ledger.transition(digest, "accept", now=NOW), ErrorCode.E_INVALID_STATE)
        for action in ("dispute", "reject", "appeal", "final_accept"):
            ledger.transition(digest, action, now=NOW+1)
        denied(lambda: ledger.transition(digest, "appeal", now=NOW+2), ErrorCode.E_INVALID_STATE)
        evidence = ledger.redacted(digest)
        assert set(evidence) == {"receipt_sha256", "history"}
        assert [e["action"] for e in evidence["history"]] == [
            "pending", "dispute", "reject", "appeal", "final_accept"]
        assert all(set(e) == {"action", "at_s"} for e in evidence["history"])


@pytest.mark.parametrize("changes", [dict(quantity=124), dict(commitment=b"x"*32),
                                     dict(provider=b"z"*32), dict(state=b"y"*32), dict(operation=0)])
def test_wrong_agreement(changes):
    denied(lambda: countersign(offer(TERMS, A, 3, now=NOW), replace(TERMS, **changes), B, now=NOW))


def test_wrong_keys_and_encoding():
    denied(lambda: offer(TERMS, B, 3))
    denied(lambda: countersign(offer(TERMS, A, 3), TERMS, A))
    denied(lambda: replace(TERMS, provider_key=TERMS.provider), ErrorCode.E_MALFORMED)
    denied(lambda: replace(TERMS, quantity=True), ErrorCode.E_MALFORMED)
    p = packet()
    with closing(Ledger(":memory:")) as ledger:
        for bad in (p + b" ", p.replace(b'"elapsed_ms":3', b'"elapsed_ms":false'),
                    p.replace(b'"metrics":{', b'"metrics":{"prompt":"x",')):
            denied(lambda: ledger.record(bad, TERMS, now=NOW), ErrorCode.E_MALFORMED)
        denied(lambda: ledger.record(p.replace(b'"elapsed_ms":3', b'"elapsed_ms":4'), TERMS, now=NOW))
        denied(lambda: ledger.record(b"x"*4097, TERMS, now=NOW), ErrorCode.E_LIMIT)
