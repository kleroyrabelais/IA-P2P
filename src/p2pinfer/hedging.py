"""Arbitrage local du Decode (§11.2). Aucun transport ni contenu de réponse stocké."""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from threading import Lock

from p2pinfer.errors import ErrorCode, SessionError
from p2pinfer.session import MAX_TOKEN_ID, Session, SessionState, TokenClaim

MAX_STAGES = 256
MAX_RETRIES = 4096


def _require(ok: bool, code: ErrorCode = ErrorCode.E_MALFORMED) -> None:
    if not ok:
        raise SessionError(code, "duplication Decode refusée")


def _number(value: int, low: int = 0, high: int = 2**63 - 1) -> None:
    _require(type(value) is int and low <= value <= high)


def _identifier(value: str) -> None:
    _require(type(value) is str and bool(re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value)))


@dataclass(frozen=True, slots=True)
class StageIdentity:
    session_id: str
    start: int
    end: int
    weights_hash: str
    numeric_class: str
    kv_position: int
    kv_hash: str

    def __post_init__(self):
        _identifier(self.session_id)
        _number(self.start, 0, 65535)
        _number(self.end, self.start + 1, 65536)
        _number(self.kv_position)
        for digest in (self.weights_hash, self.kv_hash):
            _require(type(digest) is str and bool(re.fullmatch("[0-9a-f]{64}", digest)))
        _require(type(self.numeric_class) is str
                 and bool(re.fullmatch("[!-~]{1,1024}", self.numeric_class)))

    @property
    def stage(self) -> tuple[int, int]:
        return self.start, self.end


@dataclass(frozen=True, slots=True)
class DecodeStep:
    operation_id: str
    token_index: int
    primary: str
    identity: StageIdentity
    work: int
    final: bool

    def __post_init__(self):
        _identifier(self.operation_id)
        _identifier(self.primary)
        _number(self.token_index)
        _number(self.work, 1)
        _require(type(self.identity) is StageIdentity and type(self.final) is bool)


@dataclass(frozen=True, slots=True)
class Winner:
    peer: str
    cancel: str | None


class HedgeController:
    """Un seul token en vol, étapes successives sous le même claim logique."""

    def __init__(self, session: Session, *, budget_percent: int = 5,
                 window: int = 128, min_samples: int = 20):
        _number(budget_percent, 5, 10)
        _number(window, 1, 4096)
        _number(min_samples, 1, window)
        self._session = session
        self._percent = budget_percent
        self._window = window
        self._minimum = min_samples
        self._history: dict[tuple[int, int], deque[int]] = {}
        self._completed = self._duplicated = 0
        self._used: set[str] = set()
        self._claim: TokenClaim | None = None
        self._current: DecodeStep | None = None
        self._mirror: str | None = None
        self._last_end = 0
        self._position: int | None = None
        self._lock = Lock()

    @property
    def work(self) -> tuple[int, int]:
        """Travail nominal validé et travail supplémentaire engagé."""
        with self._lock:
            return self._completed, self._duplicated

    def _threshold(self, identity: StageIdentity) -> int | None:
        samples = self._history.get(identity.stage)
        if not samples or len(samples) < self._minimum:
            return None
        return sorted(samples)[(95 * len(samples) - 1) // 100]

    def p95_ms(self, identity: StageIdentity) -> int | None:
        _require(type(identity) is StageIdentity and identity.session_id == self._session.session_id)
        with self._lock:
            return self._threshold(identity)

    def _check_claim(self) -> None:
        claim = self._claim
        _require(self._session.state is SessionState.DECODE and claim is not None
                 and self._session.ledger.active_claim(claim.token_index) is claim,
                 ErrorCode.E_INVALID_STATE)

    def begin(self, step: DecodeStep) -> bool:
        """True autorise un envoi primaire. Un retry ne relance jamais le calcul."""
        _require(type(step) is DecodeStep and step.identity.session_id == self._session.session_id)
        with self._lock:
            session = self._session
            _require(session.state is SessionState.DECODE, ErrorCode.E_INVALID_STATE)
            if self._claim is not None:
                self._check_claim()
            if step.operation_id in self._used:
                if self._claim is None or step.operation_id != self._claim.operation_id:
                    return False
                _require(step.token_index == self._claim.token_index, ErrorCode.E_INVALID_STATE)
                _require(step.identity.kv_position == self._position, ErrorCode.E_INVALID_STATE)
                if step.identity.start < self._last_end:
                    return False
                if self._current == step:
                    return False
                _require(step.identity.start == self._last_end, ErrorCode.E_INVALID_STATE)
            else:
                _require(self._claim is None and step.token_index == session.ledger.next_index,
                         ErrorCode.E_INVALID_STATE)
                _require(len(self._used) < session.ledger.max_tokens + MAX_RETRIES, ErrorCode.E_LIMIT)
            _require(self._current is None, ErrorCode.E_INVALID_STATE)
            key = step.identity.stage
            _require(key in self._history or len(self._history) < MAX_STAGES, ErrorCode.E_LIMIT)
            if self._claim is None:
                _require(session.claim_token(step.token_index, step.primary, step.operation_id),
                         ErrorCode.E_INVALID_STATE)
                self._claim = session.ledger.active_claim(step.token_index)
                self._position = step.identity.kv_position
                self._used.add(step.operation_id)
            self._history.setdefault(key, deque(maxlen=self._window))
            self._current = step
            self._mirror = None
            return True

    def try_hedge(self, step: DecodeStep, peer: str, identity: StageIdentity, *,
                  replica: str, elapsed_ms: int) -> bool:
        """Réserver une seule copie. False interdit l'envoi."""
        _identifier(peer)
        _number(elapsed_ms)
        _require(type(step) is DecodeStep and type(identity) is StageIdentity)
        _require(type(replica) is str and replica in ("mirror", "journal", "cold"))
        with self._lock:
            if step != self._current or self._mirror is not None:
                return False
            self._check_claim()
            if replica != "mirror" or peer == step.primary or identity != step.identity:
                return False
            threshold = self._threshold(identity)
            if threshold is None or elapsed_ms <= threshold:
                return False
            if 100 * (self._duplicated + step.work) > self._percent * self._completed:
                return False
            self._duplicated += step.work
            self._mirror = peer
            return True

    def accept(self, step: DecodeStep, peer: str, *, valid: bool, elapsed_ms: int,
               token_id: int | None = None) -> Winner | None:
        """Arbitrer une réponse déjà contrôlée par l'appelant, puis signaler le perdant."""
        _identifier(peer)
        _number(elapsed_ms)
        _require(type(step) is DecodeStep and type(valid) is bool)
        with self._lock:
            if step != self._current or not valid:
                return None
            self._check_claim()
            _require(peer in (step.primary, self._mirror), ErrorCode.E_UNTRUSTED)
            if step.final:
                _number(token_id, 0, MAX_TOKEN_ID)
                _require(self._session.confirm_token(step.token_index, token_id, step.operation_id),
                         ErrorCode.E_INVALID_STATE)
                self._claim = None
            else:
                _require(token_id is None)
            self._last_end = 0 if step.final else step.identity.end
            loser = self._mirror if peer == step.primary else step.primary
            if peer == step.primary:
                self._history[step.identity.stage].append(elapsed_ms)
            self._completed += step.work
            self._current = None
            return Winner(peer, loser)

    def abort(self, operation_id: str) -> tuple[str, ...]:
        """Libérer uniquement notre claim et rendre les destinataires à annuler."""
        _identifier(operation_id)
        with self._lock:
            claim = self._claim
            if claim is None or claim.operation_id != operation_id:
                return ()
            ledger = self._session.ledger
            if ledger.active_claim(claim.token_index) is claim:
                ledger.release(claim.token_index, operation_id)
            peers = () if self._current is None else (self._current.primary,)
            if peers and self._mirror:
                peers += (self._mirror,)
            self._claim = self._current = self._mirror = None
            self._last_end = 0
            return peers
