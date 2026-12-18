"""T-066 — Enveloppe détachée de requête §8.8. Voir ADR-0019."""
import hashlib
import json
import secrets
import sqlite3
import threading
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from jsonschema import Draft202012Validator

from .errors import ErrorCode, ProtocolError

DOMAIN = b"p2pinfer/control/v1\0"
MAX_FRAME = 4096
MAX_BODY = 65536
MAX_TTL = 60
CLOCK_SKEW = 5
POST = ("createSession", "announceCapabilities", "submitReceipt")
SESSION = ("getSession", "cancelSession")
READ = ("listModels", "getNetworkHealth")


def schema():
    """Schéma publiable, sans dépendance au répertoire courant."""
    def hex_field(n):
        return dict(type="string", minLength=n, maxLength=n, pattern=r"^[0-9a-f]+(?![\s\S])")

    timestamp = dict(type="integer", minimum=0, maximum=2**53-1)
    fields = dict(version=dict(type="integer", const=1), network=hex_field(64),
                  sender=hex_field(64), recipient=hex_field(64), nonce=hex_field(32),
                  issued_at=timestamp, expires_at=timestamp, body_sha256=hex_field(64),
                  signature=hex_field(128), operation=dict(type="string"))
    identifier = dict(type="string", minLength=1, maxLength=128, pattern=r"^[!-~]+(?![\s\S])")
    variants = []
    for ops, extra in ((POST, "idempotency_key"), (SESSION, "session_id"), (READ, None)):
        props = {"operation": {"enum": list(ops)}}
        if extra:
            props[extra] = identifier
        variants.append(dict(properties=props, required=list(props)))
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "p2pinfer control v1",
            "description": "Le schéma ne suffit pas à accepter une trame. ADR-0019 décrit les règles "
                           "supplémentaires : JSON canonique, entiers stricts, durée, tailles, corps, "
                           "identités, signature et rejeu.",
            "type": "object", "properties": fields,
            "required": list(fields), "oneOf": variants, "unevaluatedProperties": False}


_VALIDATOR = Draft202012Validator(schema())


def _require(ok, code=ErrorCode.E_MALFORMED):
    if not ok:
        raise ProtocolError(code, "contrôle refusé")


def _encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _digest(body):
    _require(type(body) is bytes)
    _require(len(body) <= MAX_BODY, ErrorCode.E_LIMIT)
    return hashlib.sha256(body).hexdigest()


def _validate(data, body):
    _require(type(data) is dict and type(data.get("version")) is int)
    _require(data["version"] == 1, ErrorCode.E_VERSION)
    _require(type(data.get("issued_at")) is int and type(data.get("expires_at")) is int)
    _require(all(type(v) in (str, int) for v in data.values()))
    _require(_VALIDATOR.is_valid(data))
    _require(0 < data["expires_at"] - data["issued_at"] <= MAX_TTL, ErrorCode.E_LIMIT)
    _require(data["sender"] != data["recipient"], ErrorCode.E_UNTRUSTED)
    _require((data["operation"] in POST) == bool(body))


def _hex(key):
    _require(type(key) is bytes and len(key) == 32)
    return key.hex()


def sign_control(identity: Ed25519PrivateKey, network: bytes, recipient: bytes,
                 operation: str, *, body=b"", session_id=None, idempotency_key=None,
                 ttl=MAX_TTL, now=None) -> bytes:
    issued = int(time.time()) if now is None else now
    _require(type(issued) is int and type(ttl) is int)
    data = dict(version=1, operation=operation, network=_hex(network),
                sender=identity.public_key().public_bytes_raw().hex(), recipient=_hex(recipient),
                nonce=secrets.token_hex(16), issued_at=issued, expires_at=issued + ttl,
                body_sha256=_digest(body))
    if session_id is not None:
        data["session_id"] = session_id
    if idempotency_key is not None:
        data["idempotency_key"] = idempotency_key
    _validate(dict(data, signature="0"*128), body)
    data["signature"] = identity.sign(DOMAIN + _encode(data)).hex()
    return _encode(data)


class ControlVerifier:
    """Une instance par réseau et destinataire, partagée entre connexions."""

    def __init__(self, network: bytes, recipient: bytes, *, capacity=4096, database=":memory:"):
        self.network = _hex(network)
        self.recipient = _hex(recipient)
        _require(type(capacity) is int and 1 <= capacity <= 65536)
        self._capacity = capacity
        self._lock = threading.Lock()
        self._db = sqlite3.connect(database, check_same_thread=False)
        try:
            with self._db as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS control_clock "
                           "(id INTEGER PRIMARY KEY, network TEXT, recipient TEXT, high INTEGER)")
                db.execute("INSERT OR IGNORE INTO control_clock VALUES(1,?,?,0)",
                           (self.network, self.recipient))
                _require(db.execute("SELECT network, recipient FROM control_clock WHERE id=1")
                         .fetchone() == (self.network, self.recipient), ErrorCode.E_UNTRUSTED)
                db.execute("CREATE TABLE IF NOT EXISTS control_seen "
                           "(peer BLOB, nonce TEXT, expiry INTEGER, PRIMARY KEY(peer, nonce))")
                db.execute("CREATE INDEX IF NOT EXISTS control_expiry ON control_seen(expiry)")
        except Exception:
            self._db.close()
            raise

    def close(self):
        with self._lock:
            self._db.close()

    def _record(self, data, peer, now):
        with self._lock, self._db as db:
            db.execute("BEGIN IMMEDIATE")
            current = int(time.time()) if now is None else now
            high, = db.execute("SELECT high FROM control_clock WHERE id=1").fetchone()
            _require(type(current) is int and current >= 0 and current + CLOCK_SKEW >= high
                     and data["issued_at"] <= current + CLOCK_SKEW
                     and max(current, high) < data["expires_at"], ErrorCode.E_UNTRUSTED)
            current = max(high, current)
            db.execute("DELETE FROM control_seen WHERE expiry<=?", (current,))
            key = peer, data["nonce"]
            _require(not db.execute("SELECT 1 FROM control_seen WHERE peer=? AND nonce=?",
                                    key).fetchone(), ErrorCode.E_UNTRUSTED)
            total, = db.execute("SELECT count(*) FROM control_seen").fetchone()
            count, = db.execute("SELECT count(*) FROM control_seen WHERE peer=?", (peer,)).fetchone()
            limit = self._capacity
            per_peer = max(1, limit // 4)
            if data["operation"] != "cancelSession":
                limit -= limit // 8
                per_peer -= max(1, per_peer // 8) if per_peer > 1 else 0
            _require(total < limit and count < per_peer, ErrorCode.E_BACKPRESSURE)
            db.execute("INSERT INTO control_seen VALUES(?,?,?)", (*key, data["expires_at"]))
            db.execute("UPDATE control_clock SET high=? WHERE id=1", (current,))

    def verify(self, frame: bytes, peer: bytes, *, body=b"", now=None) -> dict:
        """peer provient du canal authentifié et autorisé, jamais de la trame."""
        _require(type(frame) is bytes)
        _require(len(frame) <= MAX_FRAME, ErrorCode.E_LIMIT)
        digest = _digest(body)
        try:
            data = json.loads(frame.decode("ascii"))
            _require(_encode(data) == frame)
        except (ValueError, RecursionError, OverflowError):
            raise ProtocolError(ErrorCode.E_MALFORMED) from None
        _validate(data, body)
        _require(data["network"] == self.network and data["recipient"] == self.recipient
                 and data["sender"] == _hex(peer) and data["body_sha256"] == digest,
                 ErrorCode.E_UNTRUSTED)
        signature = bytes.fromhex(data.pop("signature"))
        try:
            Ed25519PublicKey.from_public_bytes(peer).verify(signature, DOMAIN + _encode(data))
        except InvalidSignature:
            raise ProtocolError(ErrorCode.E_UNTRUSTED) from None

        try:
            self._record(data, peer, now)
        except sqlite3.Error:
            raise ProtocolError(ErrorCode.E_INTERNAL, "état de rejeu inaccessible") from None
        return data
