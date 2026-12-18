"""Reçus bilatéraux v1. Aucun versement ni calcul de tarif (§13)."""
from base64 import b64encode
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import sqlite3
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .errors import ErrorCode, ProtocolError

DOMAIN = b"p2pinfer/receipt/v1/"
MAX_PACKET = 4096
WINDOW = 72 * 3600


def _check(ok, code=ErrorCode.E_MALFORMED):
    if not ok:
        raise ProtocolError(code, "reçu refusé")


def _integer(value, low=0, high=2**64-1):
    _check(type(value) is int and low <= value <= high)


def _encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _public(key):
    return key.public_key().public_bytes_raw()


def _signature(key, role, data):
    raw = key.sign(DOMAIN + role + _encode(data))
    return dict(key_id=sha256(_public(key)).hexdigest(), signature=b64encode(raw).decode("ascii"))


@dataclass(frozen=True)
class Terms:
    """Contrat attendu localement, issu de l'admission et du calcul vérifié."""
    session: bytes
    operation: int
    provider: bytes
    consumer: bytes
    provider_key: bytes
    consumer_key: bytes
    unit: str
    quantity: int
    state: bytes
    commitment: bytes

    def __post_init__(self):
        _check(type(self.session) is bytes and len(self.session) == 16)
        _integer(self.operation)
        keys = (self.provider, self.consumer, self.provider_key, self.consumer_key)
        _check(all(type(v) is bytes and len(v) == 32 for v in (*keys, self.state, self.commitment)))
        _check(len(set(keys)) == 4 and all(any(k) for k in keys))
        _check(type(self.unit) is str and self.unit in ("W", "U"))
        _integer(self.quantity, 1, 2**53-1)

    def fields(self):
        return dict(session_id=self.session.hex(), operation_id=self.operation,
                    provider_id=self.provider.hex(), consumer_id=self.consumer.hex(),
                    unit=self.unit, quantity=self.quantity, state_hash="sha256:" + self.state.hex(),
                    output_commitment="sha256:" + self.commitment.hex())


def offer(terms, key, elapsed_ms, *, now=None):
    _check(_public(key) == terms.provider_key, ErrorCode.E_UNTRUSTED)
    _integer(elapsed_ms, 0, 86_400_000)
    timestamp = int(time.time()) if now is None else now
    _integer(timestamp, 0, 253402300799)
    date = datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    data = dict(terms.fields(), recorded_at=date, monotonic_ns=time.monotonic_ns(),
                metrics={"elapsed_ms": elapsed_ms})
    data["provider_signature"] = _signature(key, b"provider", data)
    return _encode(data)


def _verify(data, field, role, key):
    signature = data.pop(field)
    _check(type(signature) is dict and set(signature) == {"key_id", "signature"})
    _check(signature["key_id"] == sha256(key).hexdigest(), ErrorCode.E_UNTRUSTED)
    encoded = signature["signature"]
    _check(type(encoded) is str and len(encoded) == 88)
    try:
        from base64 import b64decode
        raw = b64decode(encoded, validate=True)
        _check(len(raw) == 64 and b64encode(raw).decode("ascii") == encoded)
        Ed25519PublicKey.from_public_bytes(key).verify(raw, DOMAIN + role + _encode(data))
    except (ValueError, InvalidSignature):
        raise ProtocolError(ErrorCode.E_UNTRUSTED, "signature du reçu invalide") from None
    return signature


def _validate(packet, terms, now, complete):
    _check(type(packet) is bytes and 0 < len(packet) <= MAX_PACKET, ErrorCode.E_LIMIT)
    _integer(now)
    try:
        data = json.loads(packet.decode("ascii"))
        _check(type(data) is dict and _encode(data) == packet)
        stamp = data.get("recorded_at")
        _check(type(stamp) is str and len(stamp) == 20)
        date = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        issued = int(date.timestamp())
    except (ValueError, OSError, OverflowError, RecursionError):
        raise ProtocolError(ErrorCode.E_MALFORMED, "format de reçu invalide") from None
    _check(issued <= now + 5 and now < issued + WINDOW, ErrorCode.E_UNTRUSTED)
    expected = terms.fields()
    fields = set(expected) | {"recorded_at", "metrics", "monotonic_ns", "provider_signature"}
    if complete:
        fields.add("consumer_signature")
    _check(set(data) == fields)
    _integer(data["operation_id"])
    _integer(data["quantity"], 1, 2**53-1)
    _integer(data["monotonic_ns"])
    metrics = data["metrics"]
    _check(type(metrics) is dict and set(metrics) == {"elapsed_ms"})
    _integer(metrics["elapsed_ms"], 0, 86_400_000)
    _check(all(data[k] == v for k, v in expected.items()), ErrorCode.E_UNTRUSTED)
    if complete:
        _verify(data, "consumer_signature", b"consumer", terms.consumer_key)
    data["provider_signature"] = _verify(data, "provider_signature", b"provider", terms.provider_key)
    return data, issued


def countersign(packet, terms, key, *, now=None):
    _check(_public(key) == terms.consumer_key, ErrorCode.E_UNTRUSTED)
    data, _ = _validate(packet, terms, int(time.time()) if now is None else now, False)
    data["consumer_signature"] = _signature(key, b"consumer", data)
    return _encode(data)


class Ledger:
    """Une base locale par réseau. Une opération gagne une seule fois par session."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS receipts (
                session BLOB, op TEXT, digest TEXT UNIQUE, packet BLOB, until_s INTEGER,
                state TEXT, PRIMARY KEY(session, op));
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, digest TEXT, state TEXT, at_s INTEGER);
        """)

    def close(self):
        self.db.close()

    def record(self, packet, terms, *, now=None):
        now = int(time.time()) if now is None else now
        _, issued = _validate(packet, terms, now, True)
        digest = sha256(packet).hexdigest()
        key = terms.session, str(terms.operation)
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT digest FROM receipts WHERE session=? AND op=?", key).fetchone()
            if old:
                _check(old[0] == digest, ErrorCode.E_INVALID_STATE)
                return digest, False
            db.execute("INSERT INTO receipts VALUES(?,?,?,?,?,?)",
                       (*key, digest, packet, issued+WINDOW, "pending"))
            db.execute("INSERT INTO events VALUES(NULL,?,?,?)", (digest, "pending", now))
        return digest, True

    def transition(self, digest, action, *, now=None):
        """Actions locales autorisées par l'appelant, après audit pour les décisions."""
        now = int(time.time()) if now is None else now
        _integer(now, 0, 2**63-1)
        allowed = {"pending": ("dispute",), "dispute": ("accept", "reject"),
                   "accept": ("appeal",), "reject": ("appeal",),
                   "appeal": ("final_accept", "final_reject")}
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state,until_s FROM receipts WHERE digest=?", (digest,)).fetchone()
            _check(row is not None and action in allowed.get(row[0], ()), ErrorCode.E_INVALID_STATE)
            latest, = db.execute("SELECT MAX(at_s) FROM events WHERE digest=?", (digest,)).fetchone()
            _check(now >= latest and (action != "dispute" or now < row[1]), ErrorCode.E_INVALID_STATE)
            db.execute("UPDATE receipts SET state=? WHERE digest=?", (action, digest))
            db.execute("INSERT INTO events VALUES(NULL,?,?,?)", (digest, action, now))

    def redacted(self, digest):
        events = self.db.execute("SELECT state,at_s FROM events WHERE digest=? ORDER BY id",
                                 (digest,)).fetchall()
        _check(bool(events), ErrorCode.E_INVALID_STATE)
        return {"receipt_sha256": digest, "history": [{"action": a, "at_s": t} for a, t in events]}
