"""Cache privé d'un moteur CPU local et dédié. Aucune sérialisation des pages."""
from dataclasses import dataclass
import hmac
import os
from threading import Lock
from time import monotonic

import torch

from .admission import ResourceBudget
from .engine import Phase
from .errors import AdmissionError, ErrorCode


def require(ok, code=ErrorCode.E_UNTRUSTED):
    if not ok:
        raise AdmissionError(code, "rétention refusée")


@dataclass(frozen=True)
class Scope:
    network: bytes
    identity: bytes
    session: bytes
    manifest: bytes
    route: bytes

    def __post_init__(self):
        for value in (self.network, self.identity, self.manifest, self.route):
            require(type(value) is bytes and len(value) == 32)
        require(type(self.session) is bytes and len(self.session) == 16)


@dataclass
class Entry:
    scope: Scope
    handle: str
    lease_id: str
    digest: bytes = b""
    length: int = 0


class PrivateCache:
    """L'appelant dérive Scope de la route authentifiée et du manifeste vérifié."""

    def __init__(self, engine, manifest, capacity, *, clock=monotonic, ttl=600):
        self.engine = engine
        self._partition = engine._require()
        self._numeric = engine.numerical_class()
        require(self._partition.spec.has_embedding and self._partition.spec.has_head
                and not engine.telemetry_report()["sessions"], ErrorCode.E_INVALID_STATE)
        require(type(manifest) is bytes and len(manifest) == 32)
        require(type(ttl) is int and 1 <= ttl <= 3600, ErrorCode.E_LIMIT)
        self._manifest = manifest
        self._clock = clock
        self._last = 0
        self._ttl = ttl
        self._lock = Lock()
        self._key = os.urandom(32)
        self._entries = {}
        self._purges = 0
        self._budget = ResourceBudget(capacity, self._zero)

    def _zero(self, lease):
        entry = self._entries.get(lease.session_id)
        if entry is not None:
            self.engine.kv_release(entry.handle)
            del self._entries[entry.handle]
            self._purges += 1

    def _expire(self):
        now = self._clock()
        require(type(now) in (float, int) and self._last <= now < 1e15, ErrorCode.E_INVALID_STATE)
        self._last = now
        self._budget.expire(now)
        return now

    def _ids(self, values):
        cfg = self._partition.config
        require(type(values) is tuple and len(values) <= cfg.max_context and
                all(type(i) is int and 0 <= i < cfg.vocab_size for i in values),
                ErrorCode.E_MALFORMED)
        return torch.tensor(values, dtype=torch.int64, device="cpu")

    def turn(self, scope, prefix, suffix):
        """Un tour atomique, préfixe exact et suffixe inédit. Rend les logits du suffixe."""
        with self._lock:
            now = self._expire()
            require(type(scope) is Scope and scope.manifest == self._manifest)
            require(self.engine.partition is self._partition and
                    self.engine.numerical_class() == self._numeric, ErrorCode.E_NUMERIC_CLASS)
            old, data = self._ids(prefix), self._ids(suffix)
            maximum = self._partition.config.max_context
            require(0 < len(suffix) and len(prefix)+len(suffix) <= maximum, ErrorCode.E_LIMIT)
            handle = hmac.digest(self._key, scope.network+scope.identity+scope.session, "sha256").hex()
            entry = self._entries.get(handle)
            digest = hmac.new(self._key, old.numpy().tobytes(), "sha256")
            if entry is None:
                require(not prefix, ErrorCode.E_INVALID_STATE)
                size = self.engine._kv_bytes(self._partition, maximum)
                lease = self._budget.reserve(handle, size, self._ttl, now)
                try:
                    self.engine.kv_reserve(handle, maximum)
                    entry = Entry(scope, handle, lease.lease_id)
                    self._entries[handle] = entry
                    self._budget.confirm(entry.lease_id, now)
                except BaseException:
                    if lease.active:
                        self._budget.release(lease.lease_id)
                    raise
            else:
                require(scope == entry.scope and entry.length == len(prefix)
                        and hmac.compare_digest(entry.digest, digest.digest()))
                self._budget.resume(entry.lease_id, now)
            try:
                out = self.engine.forward(handle, {"token_ids": data}, entry.length, Phase.PREFILL)
                digest.update(data.numpy().tobytes())
                entry.digest = digest.digest()
                entry.length += len(suffix)
                self._budget.retain(entry.lease_id, self._expire(), self._ttl)
                return out["logits"]
            except BaseException:
                self._budget.release(entry.lease_id)
                raise

    def stats(self):
        """Appeler aussi depuis le minuteur de l'agent lorsque les clients sont inactifs."""
        with self._lock:
            self._expire()
            return dict(retained_bytes=self._budget.retained_bytes(), sessions=len(self._entries),
                        purges=self._purges)

    def purge(self, scope=None):
        """Sans portée, réservé à l'arrêt local de l'agent."""
        with self._lock:
            require(scope is None or type(scope) is Scope)
            for entry in list(self._entries.values()):
                if scope is None or scope == entry.scope:
                    self._budget.release(entry.lease_id)
