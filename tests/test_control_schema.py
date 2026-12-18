"""T-318. Schéma v1 publié, tailles bornées et champs obligatoires."""
import json
from contextlib import closing

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jsonschema import Draft202012Validator

from p2pinfer.control import (MAX_BODY, MAX_FRAME, MAX_TTL, POST, READ, SESSION, ControlVerifier,
                              schema, sign_control)
from p2pinfer.errors import ErrorCode, ProtocolError
from scripts import control_schema

NETWORK, NOW = b"n" * 32, 1_800_000_000
SENDER = Ed25519PrivateKey.from_private_bytes(b"s" * 32)
PEER = SENDER.public_key().public_bytes_raw()
RECIPIENT = Ed25519PrivateKey.from_private_bytes(b"r" * 32).public_key().public_bytes_raw()
OPERATIONS = [*POST, *SESSION, *READ]
COMMON = ("version", "network", "sender", "recipient", "nonce", "issued_at", "expires_at",
          "body_sha256", "signature", "operation")
HEX = dict(network=64, sender=64, recipient=64, nonce=32, body_sha256=64, signature=128)


def arguments(operation, identifier="id-1"):
    if operation in POST:
        return dict(body=b"{}", idempotency_key=identifier)
    return dict(session_id=identifier) if operation in SESSION else {}


def signed(operation, **changes):
    return sign_control(SENDER, NETWORK, RECIPIENT, operation,
                        **{"now": NOW, **arguments(operation), **changes})


def extra(operation):
    return tuple(k for k in arguments(operation) if k != "body")


def refused(code, fn):
    with pytest.raises(ProtocolError) as caught:
        fn()
    assert caught.value.code == code


def verify(frame, operation):
    with closing(ControlVerifier(NETWORK, RECIPIENT)) as verifier:
        return verifier.verify(frame, PEER, body=arguments(operation).get("body", b""), now=NOW)


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def test_published_schema_is_valid_and_current():
    Draft202012Validator.check_schema(schema())
    control_schema.main(["--check"])


def test_check_reports_drift_and_generation_repairs_it(tmp_path, monkeypatch):
    target = tmp_path / "control.json"
    monkeypatch.setattr(control_schema, "TARGET", target)
    with pytest.raises(SystemExit):
        control_schema.main(["--check"])
    control_schema.main([])
    control_schema.main(["--check"])
    assert json.loads(target.read_text(encoding="utf-8")) == schema()


@pytest.mark.parametrize("operation", OPERATIONS)
def test_signed_frame_matches_schema_and_verifies(operation):
    frame = signed(operation)
    data = json.loads(frame)
    assert Draft202012Validator(schema()).is_valid(data)
    assert set(data) == {*COMMON, *extra(operation)}
    assert verify(frame, operation)["operation"] == operation


@pytest.mark.parametrize("operation,field", [(op, f) for op in OPERATIONS for f in (*COMMON, *extra(op))])
def test_each_required_field(operation, field):
    data = json.loads(signed(operation))
    del data[field]
    assert not Draft202012Validator(schema()).is_valid(data)
    refused(ErrorCode.E_MALFORMED, lambda: verify(encode(data), operation))


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("field", ["unknown", "session_id", "idempotency_key"])
def test_field_outside_operation_is_refused(operation, field):
    if field in extra(operation):
        pytest.skip("champ requis par cette opération")
    data = dict(json.loads(signed(operation)), **{field: "x"})
    assert not Draft202012Validator(schema()).is_valid(data)
    refused(ErrorCode.E_MALFORMED, lambda: verify(encode(data), operation))


@pytest.mark.parametrize("field,size", HEX.items())
def test_hex_sizes(field, size):
    data = json.loads(signed("listModels"))
    for value in ("a" * (size - 1), "a" * (size + 1), "A" * size, "g" * size, "a" * size + "\n", 1):
        assert not Draft202012Validator(schema()).is_valid(dict(data, **{field: value})), value


@pytest.mark.parametrize("operation", ["createSession", "getSession"])
def test_identifier_sizes(operation):
    (name,) = extra(operation)
    assert verify(signed(operation, **{name: "x" * 128}), operation)[name] == "x" * 128
    for value in ("", "x" * 129, "a b", "é", "x\n"):
        refused(ErrorCode.E_MALFORMED, lambda: signed(operation, **{name: value}))


@pytest.mark.parametrize("value", [True, 1.0, -1, 2**53, "1"])
def test_timestamps_are_bounded_integers(value):
    data = dict(json.loads(signed("listModels")), issued_at=value)
    refused(ErrorCode.E_MALFORMED, lambda: verify(encode(data), "listModels"))


def test_ttl_frame_and_body_limits():
    assert verify(signed("listModels", ttl=MAX_TTL), "listModels")
    for ttl in (0, -1, MAX_TTL + 1):
        refused(ErrorCode.E_LIMIT, lambda: signed("listModels", ttl=ttl))
    assert len(signed("createSession", idempotency_key="x" * 128, body=b"x" * MAX_BODY)) <= MAX_FRAME
    refused(ErrorCode.E_LIMIT, lambda: signed("createSession", body=b"x" * (MAX_BODY + 1)))
    refused(ErrorCode.E_LIMIT, lambda: verify(b" " * (MAX_FRAME + 1), "listModels"))
    refused(ErrorCode.E_MALFORMED, lambda: verify(b" " * MAX_FRAME, "listModels"))


def test_body_presence_follows_operation():
    refused(ErrorCode.E_MALFORMED, lambda: signed("createSession", body=b""))
    refused(ErrorCode.E_MALFORMED, lambda: signed("listModels", body=b"{}"))


def test_frame_is_bound_to_signature_peer_network_recipient_and_body():
    frame, body = signed("createSession"), b"{}"
    data = json.loads(frame)
    flipped = "0" if data["signature"][0] != "0" else "1"
    altered = encode(dict(data, signature=flipped + data["signature"][1:]))
    other = Ed25519PrivateKey.from_private_bytes(b"o" * 32).public_key().public_bytes_raw()
    cases = [(NETWORK, RECIPIENT, altered, PEER, body), (NETWORK, RECIPIENT, frame, other, body),
             (b"m" * 32, RECIPIENT, frame, PEER, body), (NETWORK, other, frame, PEER, body),
             (NETWORK, RECIPIENT, frame, PEER, b"[]"),
             (NETWORK, RECIPIENT, encode(dict(data, idempotency_key="id-2")), PEER, body)]
    for network, recipient, sent, peer, content in cases:
        with closing(ControlVerifier(network, recipient)) as verifier:
            refused(ErrorCode.E_UNTRUSTED, lambda: verifier.verify(sent, peer, body=content, now=NOW))


def test_only_canonical_json_is_accepted():
    data = json.loads(signed("listModels"))
    for frame in (json.dumps(data, sort_keys=True).encode(), encode(data) + b"\n",
                  encode(data).replace(b'"version":1', b'"version":1,"version":1')):
        refused(ErrorCode.E_MALFORMED, lambda: verify(frame, "listModels"))
