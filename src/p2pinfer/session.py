"""Machine à états de session et invariants (CDC §8.7, §8.9, §2.6 pts 6-7, §20.1, §20.6).

Interprétation retenue (documentée ici, testée dans ``tests/test_session.py``) :

* ``Session.transition`` n'accepte QUE les arêtes du tableau §8.7 (``ALLOWED_TRANSITIONS``).
  CLOSED, REJECTED et FAILED sont terminaux (aucune sortie).
* Annulation (§20.1, client ou hôte) : ``Session.cancel`` fait passer tout état actif
  (non terminal, hors DRAINING) vers DRAINING, qui libère KV et buffers puis mène à CLOSED.
  Annuler une session déjà en DRAINING est idempotent ; une session terminale lève.
* Erreur fatale (§20.1, compatibilité, timeout) : ``Session.fail`` fait passer tout état
  non terminal (DRAINING compris) vers FAILED. Le tableau §8.7 ne liste que RECOVERING → FAILED
  comme chemin nominal ; ``fail`` est la sortie d'urgence explicite, journalisée avec
  ``kind="fatal"``. L'invariant « toute sortie en FAILED rend un état exploitable » est tenu :
  ``export_state`` reste disponible dans tous les états.
* Timeouts (« chaque état a un timeout ») : chaque état non terminal a un délai configurable,
  mesuré depuis l'entrée dans l'état (DECODE → DECODE réarme le délai à chaque token).
  ``check_timeouts`` : RETAINED expiré → DRAINING (TTL de rétention §8.9, défaut 600 s) ;
  tout autre état expiré → FAILED. Les états terminaux n'ont pas de timeout.
* Entrer en DEGRADED exige une ``DegradedDeclaration`` (§20.6) ; une déclaration qui augmente
  l'exposition des données sans consentement explicite est refusée.
* Journal append-only : de/vers/raison/horodatage/type. La raison est un identifiant court
  (``[a-z0-9_.:-]{1,64}``) pour empêcher toute fuite de prompt ou de token dans le journal.
* Registre de tokens : un seul propriétaire actif par indice (§2.6 pt 7) ; un re-claim avec le
  même ``operation_id`` (retry, hedged request) est dédupliqué ; l'historique confirmé est
  contigu et immuable (§2.6 pt 6). Les claims actifs sont révoqués en entrant en RECOVERING,
  RETAINED, DRAINING ou dans un état terminal (l'ancien propriétaire ne peut plus confirmer).
* Horloge injectable : chaque opération datée reçoit ``now`` (secondes, monotone).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping

from p2pinfer.errors import ErrorCode, SessionError


class SessionState(str, Enum):
    CREATED = "CREATED"
    ADMITTING = "ADMITTING"
    LOADING = "LOADING"
    READY = "READY"
    PREFILL = "PREFILL"
    DECODE = "DECODE"
    RETAINED = "RETAINED"
    DEGRADED = "DEGRADED"
    RECOVERING = "RECOVERING"
    DRAINING = "DRAINING"
    CLOSED = "CLOSED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


S = SessionState

# Tableau §8.7, exact.
ALLOWED_TRANSITIONS: dict[SessionState, frozenset[SessionState]] = {
    S.CREATED: frozenset({S.ADMITTING}),
    S.ADMITTING: frozenset({S.LOADING, S.REJECTED}),
    S.LOADING: frozenset({S.READY, S.REJECTED}),
    S.READY: frozenset({S.PREFILL}),
    S.PREFILL: frozenset({S.DECODE, S.RECOVERING, S.DRAINING}),
    S.DECODE: frozenset({S.DECODE, S.DEGRADED, S.RECOVERING, S.DRAINING, S.RETAINED}),
    S.RETAINED: frozenset({S.PREFILL, S.DRAINING}),
    S.DEGRADED: frozenset({S.DECODE, S.RECOVERING}),
    S.RECOVERING: frozenset({S.PREFILL, S.DECODE, S.FAILED}),
    S.DRAINING: frozenset({S.CLOSED}),
    S.CLOSED: frozenset(),
    S.REJECTED: frozenset(),
    S.FAILED: frozenset(),
}

TERMINAL_STATES = frozenset({S.CLOSED, S.REJECTED, S.FAILED})
CANCELLABLE_STATES = frozenset(set(S) - TERMINAL_STATES - {S.DRAINING})

DEFAULT_RETENTION_TTL_S = 600.0
MAX_TIMEOUT_S = 7 * 24 * 3600.0
DEFAULT_TIMEOUTS_S: dict[SessionState, float] = {
    S.CREATED: 30.0,
    S.ADMITTING: 30.0,
    S.LOADING: 900.0,
    S.READY: 60.0,
    S.PREFILL: 300.0,
    S.DECODE: 60.0,
    S.DEGRADED: 300.0,
    S.RECOVERING: 300.0,
    S.DRAINING: 60.0,
}

# États où l'on peut réclamer / confirmer un token.
CLAIM_STATES = frozenset({S.PREFILL, S.DECODE, S.DEGRADED, S.RECOVERING})
CONFIRM_STATES = frozenset({S.PREFILL, S.DECODE, S.DEGRADED})
# États dont l'entrée révoque les claims actifs.
REVOKE_ON_ENTER = frozenset({S.RECOVERING, S.RETAINED, S.DRAINING}) | TERMINAL_STATES

_REASON_RE = re.compile(r"[a-z0-9_.:\-]{1,64}")
_ID_RE = re.compile(r"[A-Za-z0-9_.:\-]{1,128}")
_TEXT_MAX = 256
MAX_TOKEN_ID = 2**31 - 1
MAX_SEED = 2**64 - 1
MAX_PARAMS = 64


def _err(code: ErrorCode, msg: str) -> SessionError:
    return SessionError(code, msg)


def _is_finite_number(value: Any) -> bool:
    """Nombre réel fini (bool exclu) ; un entier trop grand pour un float est refusé."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _check_time(now: Any) -> float:
    if not _is_finite_number(now):
        raise _err(ErrorCode.E_MALFORMED, "now doit être un nombre fini")
    return float(now)


def _check_int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _err(ErrorCode.E_MALFORMED, f"{name} doit être un entier")
    if not lo <= value <= hi:
        raise _err(ErrorCode.E_LIMIT, f"{name} hors bornes [{lo}, {hi}]")
    return value


def _check_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise _err(ErrorCode.E_MALFORMED, f"{name} invalide")
    return value


def _check_reason(reason: Any) -> str:
    if not isinstance(reason, str) or not _REASON_RE.fullmatch(reason):
        raise _err(ErrorCode.E_MALFORMED, "raison invalide (identifiant court attendu)")
    return reason


def _check_duration(value: Any, name: str) -> float:
    if not _is_finite_number(value):
        raise _err(ErrorCode.E_MALFORMED, f"{name} doit être un nombre fini")
    if not 0 < value <= MAX_TIMEOUT_S:
        raise _err(ErrorCode.E_LIMIT, f"{name} hors bornes ]0, {MAX_TIMEOUT_S}]")
    return float(value)


def _check_text(value: Any, name: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or len(value) > _TEXT_MAX or (not allow_empty and not value):
        raise _err(ErrorCode.E_MALFORMED, f"{name} invalide")
    return value


# --------------------------------------------------------------------------- mode dégradé


@dataclass(frozen=True)
class DegradedDeclaration:
    """Déclaration au client d'un mode dégradé (§20.6)."""

    cause: str
    estimated_duration_s: float
    performance_change: str
    privacy_change: str
    quality_change: str = "none"
    increases_exposure: bool = False
    explicit_consent: bool = False

    def __post_init__(self) -> None:
        _check_text(self.cause, "cause")
        _check_duration(self.estimated_duration_s, "estimated_duration_s")
        _check_text(self.performance_change, "performance_change")
        _check_text(self.privacy_change, "privacy_change")
        _check_text(self.quality_change, "quality_change")
        if not isinstance(self.increases_exposure, bool) or not isinstance(self.explicit_consent, bool):
            raise _err(ErrorCode.E_MALFORMED, "drapeaux d'exposition/consentement booléens attendus")
        if self.increases_exposure and not self.explicit_consent:
            raise _err(ErrorCode.E_UNTRUSTED, "exposition accrue sans consentement explicite (§20.6)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cause": self.cause,
            "estimated_duration_s": self.estimated_duration_s,
            "performance_change": self.performance_change,
            "privacy_change": self.privacy_change,
            "quality_change": self.quality_change,
            "increases_exposure": self.increases_exposure,
            "explicit_consent": self.explicit_consent,
        }


# --------------------------------------------------------------------------- journal


@dataclass(frozen=True)
class SessionEvent:
    """Entrée du journal : jamais de contenu de prompt ni de token."""

    seq: int
    from_state: SessionState
    to_state: SessionState
    reason: str
    time: float
    kind: str  # "transition" | "cancel" | "fatal" | "timeout"


# --------------------------------------------------------------------------- registre de tokens


@dataclass(frozen=True)
class TokenClaim:
    token_index: int
    owner: str
    operation_id: str


class TokenLedger:
    """Un seul propriétaire actif par indice ; historique confirmé contigu et immuable."""

    def __init__(self, max_tokens: int = 1 << 20, max_pending: int = 64) -> None:
        self.max_tokens = _check_int(max_tokens, "max_tokens", 1, 1 << 24)
        self.max_pending = _check_int(max_pending, "max_pending", 1, 4096)
        self._confirmed: list[int] = []
        self._confirmed_by: list[tuple[str, str]] = []  # (owner, operation_id) par indice
        self._claims: dict[int, TokenClaim] = {}

    @property
    def next_index(self) -> int:
        return len(self._confirmed)

    @property
    def confirmed(self) -> tuple[int, ...]:
        return tuple(self._confirmed)

    def active_claim(self, token_index: int) -> TokenClaim | None:
        return self._claims.get(token_index)

    def claim(self, token_index: int, owner: str, operation_id: str) -> bool:
        """Réserve un indice. ``True`` si nouveau, ``False`` si doublon dédupliqué."""
        _check_int(token_index, "token_index", 0, self.max_tokens - 1)
        _check_id(owner, "owner")
        _check_id(operation_id, "operation_id")
        if token_index < self.next_index:
            if self._confirmed_by[token_index] == (owner, operation_id):
                return False  # retry d'une opération déjà confirmée
            raise _err(ErrorCode.E_INVALID_STATE, f"indice {token_index} déjà confirmé")
        existing = self._claims.get(token_index)
        if existing is not None:
            if existing.operation_id == operation_id and existing.owner == owner:
                return False
            raise _err(ErrorCode.E_INVALID_STATE, f"indice {token_index} déjà possédé")
        if token_index >= self.next_index + self.max_pending:
            raise _err(ErrorCode.E_LIMIT, "claim trop en avance sur l'historique confirmé")
        self._claims[token_index] = TokenClaim(token_index, owner, operation_id)
        return True

    def release(self, token_index: int, operation_id: str) -> None:
        """Libère un claim actif détenu par ``operation_id``."""
        _check_int(token_index, "token_index", 0, self.max_tokens - 1)
        _check_id(operation_id, "operation_id")
        existing = self._claims.get(token_index)
        if existing is None or existing.operation_id != operation_id:
            raise _err(ErrorCode.E_INVALID_STATE, "aucun claim correspondant")
        del self._claims[token_index]

    def revoke_all(self) -> int:
        """Révoque tous les claims actifs (reprise, fin) ; renvoie leur nombre."""
        n = len(self._claims)
        self._claims.clear()
        return n

    def confirm(self, token_index: int, token_id: int, operation_id: str | None = None) -> bool:
        """Confirme le token suivant. ``True`` si ajouté, ``False`` si re-confirmation identique."""
        _check_int(token_index, "token_index", 0, self.max_tokens - 1)
        _check_int(token_id, "token_id", 0, MAX_TOKEN_ID)
        if operation_id is not None:
            _check_id(operation_id, "operation_id")
        if token_index < self.next_index:
            if self._confirmed[token_index] == token_id:
                return False
            raise _err(ErrorCode.E_INVALID_STATE, "un token confirmé ne change jamais")
        if token_index != self.next_index:
            raise _err(ErrorCode.E_INVALID_STATE, "confirmation non contiguë")
        claim = self._claims.get(token_index)
        if claim is None:
            raise _err(ErrorCode.E_INVALID_STATE, "confirmation sans propriétaire actif")
        if operation_id is not None and claim.operation_id != operation_id:
            raise _err(ErrorCode.E_INVALID_STATE, "operation_id ne possède pas cet indice")
        del self._claims[token_index]
        self._confirmed.append(token_id)
        self._confirmed_by.append((claim.owner, claim.operation_id))
        return True


# --------------------------------------------------------------------------- session


def _check_params(params: Any) -> dict[str, Any]:
    if not isinstance(params, Mapping) or len(params) > MAX_PARAMS:
        raise _err(ErrorCode.E_MALFORMED, "params doit être un mapping borné")
    out: dict[str, Any] = {}
    for key, value in params.items():
        _check_id(key, "clé de paramètre")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and not _is_finite_number(value):
            raise _err(ErrorCode.E_MALFORMED, f"paramètre {key} non fini ou hors bornes")
        if value is not None and not isinstance(value, (bool, int, float)):
            if not isinstance(value, str) or len(value) > _TEXT_MAX:
                raise _err(ErrorCode.E_MALFORMED, f"paramètre {key} de type non supporté")
        out[key] = value
    return out


class Session:
    """Session d'inférence : états §8.7, journal, timeouts, registre de tokens."""

    def __init__(
        self,
        session_id: str,
        now: float,
        params: Mapping[str, Any],
        seed: int,
        *,
        timeouts: Mapping[SessionState, float] | None = None,
        retention_ttl_s: float = DEFAULT_RETENTION_TTL_S,
        max_tokens: int = 1 << 20,
        max_pending: int = 64,
    ) -> None:
        self.session_id = _check_id(session_id, "session_id")
        t = _check_time(now)
        self.params = _check_params(params)
        self.seed = _check_int(seed, "seed", 0, MAX_SEED)
        resolved = dict(DEFAULT_TIMEOUTS_S)
        if timeouts is not None:
            if not isinstance(timeouts, Mapping):
                raise _err(ErrorCode.E_MALFORMED, "timeouts doit être un mapping")
            for state, value in timeouts.items():
                if not isinstance(state, SessionState) or state in TERMINAL_STATES:
                    raise _err(ErrorCode.E_MALFORMED, f"état de timeout invalide : {state!r}")
                if state is S.RETAINED:
                    raise _err(ErrorCode.E_MALFORMED, "utiliser retention_ttl_s pour RETAINED")
                resolved[state] = _check_duration(value, f"timeout {state.value}")
        resolved[S.RETAINED] = _check_duration(retention_ttl_s, "retention_ttl_s")
        # Lecture seule : un timeout validé ne peut pas être remplacé par NaN après coup.
        self.timeouts: Mapping[SessionState, float] = MappingProxyType(resolved)
        self.ledger = TokenLedger(max_tokens=max_tokens, max_pending=max_pending)
        self._state = S.CREATED
        self._entered_at = t
        self._last_time = t
        self._journal: list[SessionEvent] = []
        self._degraded: DegradedDeclaration | None = None

    # -- lecture
    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def entered_at(self) -> float:
        return self._entered_at

    @property
    def journal(self) -> tuple[SessionEvent, ...]:
        return tuple(self._journal)

    @property
    def degraded_declaration(self) -> DegradedDeclaration | None:
        return self._degraded

    @property
    def is_terminal(self) -> bool:
        return self._state in TERMINAL_STATES

    def deadline(self) -> float | None:
        """Instant d'expiration de l'état courant (None si terminal)."""
        if self.is_terminal:
            return None
        return self._entered_at + self.timeouts[self._state]

    # -- transitions
    def _advance(self, now: Any) -> float:
        t = _check_time(now)
        if t < self._last_time:
            raise _err(ErrorCode.E_MALFORMED, "horloge non monotone")
        self._last_time = t  # tout instant observé borne les suivants
        return t

    def _apply(self, to: SessionState, reason: str, t: float, kind: str,
               degraded: DegradedDeclaration | None) -> SessionEvent:
        event = SessionEvent(len(self._journal), self._state, to, reason, t, kind)
        self._journal.append(event)
        self._state = to
        self._entered_at = t
        self._last_time = t
        self._degraded = degraded if to is S.DEGRADED else None
        if to in REVOKE_ON_ENTER:
            self.ledger.revoke_all()
        return event

    def transition(self, to: SessionState, reason: str, now: float,
                   degraded: DegradedDeclaration | None = None) -> SessionEvent:
        """Transition nominale du tableau §8.7 ; toute autre lève E_INVALID_STATE."""
        if not isinstance(to, SessionState):
            raise _err(ErrorCode.E_MALFORMED, "état cible invalide")
        _check_reason(reason)
        t = self._advance(now)
        if to not in ALLOWED_TRANSITIONS[self._state]:
            raise _err(ErrorCode.E_INVALID_STATE, f"{self._state.value} -> {to.value} interdit")
        if to is S.DEGRADED:
            if not isinstance(degraded, DegradedDeclaration):
                raise _err(ErrorCode.E_INVALID_STATE, "DEGRADED exige une déclaration (§20.6)")
        elif degraded is not None:
            raise _err(ErrorCode.E_MALFORMED, "déclaration de dégradation hors DEGRADED")
        return self._apply(to, reason, t, "transition", degraded)

    def cancel(self, reason: str, now: float) -> SessionEvent | None:
        """Annulation client/hôte (§20.1) : état actif → DRAINING ; idempotent en DRAINING."""
        _check_reason(reason)
        t = self._advance(now)
        if self._state is S.DRAINING:
            return None
        if self._state not in CANCELLABLE_STATES:
            raise _err(ErrorCode.E_INVALID_STATE, f"annulation impossible depuis {self._state.value}")
        return self._apply(S.DRAINING, reason, t, "cancel", None)

    def fail(self, reason: str, now: float) -> SessionEvent:
        """Erreur fatale (§20.1) : tout état non terminal → FAILED, historique conservé."""
        _check_reason(reason)
        t = self._advance(now)
        if self.is_terminal:
            raise _err(ErrorCode.E_INVALID_STATE, f"session déjà terminale ({self._state.value})")
        return self._apply(S.FAILED, reason, t, "fatal", None)

    def check_timeouts(self, now: float) -> SessionEvent | None:
        """RETAINED expiré → DRAINING ; autre état expiré → FAILED ; sinon None."""
        t = self._advance(now)
        if self.is_terminal or t - self._entered_at < self.timeouts[self._state]:
            return None
        if self._state is S.RETAINED:
            return self._apply(S.DRAINING, "retention_ttl_expired", t, "timeout", None)
        return self._apply(S.FAILED, f"timeout:{self._state.value.lower()}", t, "timeout", None)

    # -- tokens
    def claim_token(self, token_index: int, owner: str, operation_id: str) -> bool:
        if self._state not in CLAIM_STATES:
            raise _err(ErrorCode.E_INVALID_STATE, f"claim interdit en {self._state.value}")
        return self.ledger.claim(token_index, owner, operation_id)

    def confirm_token(self, token_index: int, token_id: int, operation_id: str | None = None) -> bool:
        if self._state not in CONFIRM_STATES:
            raise _err(ErrorCode.E_INVALID_STATE, f"confirmation interdite en {self._state.value}")
        return self.ledger.confirm(token_index, token_id, operation_id)

    # -- export
    def export_state(self) -> dict[str, Any]:
        """État exploitable par le client dans tous les états, y compris FAILED (§8.7)."""
        return {
            "session_id": self.session_id,
            "state": self._state.value,
            "confirmed_tokens": list(self.ledger.confirmed),
            "next_token_index": self.ledger.next_index,
            "params": dict(self.params),
            "seed": self.seed,
            "degraded": self._degraded.to_dict() if self._degraded else None,
        }
