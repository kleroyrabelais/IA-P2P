"""Admission mémoire atomique par baux (CDC §10.1, §20.2, §8.9).

Un ``ResourceBudget`` représente le budget VRAM d'un nœud. ``reserve`` crée un bail à durée
limitée, ``confirm`` le valide au démarrage effectif de la session, ``release`` le libère.
Un bail non confirmé expire. Les sessions retenues (``RETAINED``) peuvent être évincées, les
plus anciennes d'abord, pour admettre une nouvelle session avant de refuser.

L'horloge est injectée (``now`` en secondes) : aucune lecture d'horloge dans la logique.
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.memory import MAX_BYTES, MIN_MARGIN, VramBreakdown

MAX_TTL_S = 3600.0
DEFAULT_RETENTION_TTL_S = 600.0   # 10 minutes (§8.9)
MAX_LEASES = 65536
MAX_TIME_S = 1e12                 # horloge injectée : borne absurde au-delà
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9._:-]{1,128}")


class LeaseState(str, Enum):
    RESERVED = "RESERVED"     # bail en attente de confirmation
    CONFIRMED = "CONFIRMED"   # session démarrée
    RETAINED = "RETAINED"     # session retenue entre deux tours (§8.9)
    RELEASED = "RELEASED"
    EXPIRED = "EXPIRED"
    EVICTED = "EVICTED"


_ACTIVE = (LeaseState.RESERVED, LeaseState.CONFIRMED, LeaseState.RETAINED)


@dataclass
class Lease:
    """Bail de réservation mémoire (mutable uniquement sous le verrou du budget)."""

    lease_id: str
    session_id: str
    nbytes: int
    breakdown: VramBreakdown | None
    created_at: float
    expires_at: float
    state: LeaseState = LeaseState.RESERVED
    retained_since: float | None = None
    retention_expires_at: float | None = None
    evicted: tuple[str, ...] = ()   # baux évincés pour admettre celui-ci

    @property
    def active(self) -> bool:
        return self.state in _ACTIVE


def _finite(name: str, value: object) -> float:
    """Nombre fini ; un entier géant (OverflowError en float) est refusé explicitement."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdmissionError(ErrorCode.E_MALFORMED, f"{name} doit être un nombre fini")
    if isinstance(value, int) and abs(value) > MAX_TIME_S:
        raise AdmissionError(ErrorCode.E_LIMIT, f"{name} hors plafond")
    if not math.isfinite(value):
        raise AdmissionError(ErrorCode.E_MALFORMED, f"{name} doit être un nombre fini")
    return float(value)


def _now(value: object) -> float:
    t = _finite("now", value)
    if abs(t) > MAX_TIME_S:
        raise AdmissionError(ErrorCode.E_LIMIT, "now hors plafond")
    return t


def _ttl(name: str, value: object) -> float:
    value = _finite(name, value)
    if not 0 < value <= MAX_TTL_S:
        raise AdmissionError(ErrorCode.E_LIMIT, f"{name} hors de ]0, {MAX_TTL_S}]")
    return float(value)


def _breakdown_total(bd: VramBreakdown) -> int:
    """Revalide une décomposition (objet construible à la main) : champs entiers ≥ 0, marge ≥ 10 %."""
    fields = (bd.weights, bd.kv, bd.activations, bd.buffers, bd.fragmentation, bd.margin)
    for v in fields:
        _size(v)
    sub = bd.subtotal
    if sub > MAX_BYTES:
        raise AdmissionError(ErrorCode.E_LIMIT, "taille hors plafond")
    if bd.margin * MIN_MARGIN.denominator < sub * MIN_MARGIN.numerator:
        raise AdmissionError(ErrorCode.E_LIMIT, "marge < 10 % du sous-total (§10.1)")
    return _size(bd.total)


def _size(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AdmissionError(ErrorCode.E_MALFORMED, "taille doit être un entier")
    if not 0 <= value <= MAX_BYTES:
        raise AdmissionError(ErrorCode.E_LIMIT, "taille hors plafond")
    return value


class ResourceBudget:
    """Budget VRAM d'un nœud, thread-safe ; la somme des baux actifs ne dépasse jamais ``capacity``.

    ``zeroizer`` (optionnel) est appelé sous le verrou pour chaque bail libéré, expiré ou évincé
    **avant** que sa mémoire redevienne disponible (effacement des pages, §10.3). Il doit être
    rapide et ne pas rappeler le budget.
    """

    def __init__(self, capacity: int, zeroizer: Callable[[Lease], None] | None = None) -> None:
        self._capacity = _size(capacity)
        self._zeroizer = zeroizer
        self._lock = threading.Lock()
        self._leases: dict[str, Lease] = {}
        self._sizes: dict[str, int] = {}   # taille comptée, indépendante de l'objet Lease exposé
        self._used = 0
        self._seq = 0

    # --- lecture ---
    @property
    def capacity(self) -> int:
        return self._capacity

    def used(self) -> int:
        with self._lock:
            return self._used

    def available(self) -> int:
        with self._lock:
            return self._capacity - self._used

    def retained_bytes(self) -> int:
        """Coût mémoire de rétention, à afficher (§8.9)."""
        with self._lock:
            return sum(self._sizes[l.lease_id] for l in self._leases.values()
                       if l.state is LeaseState.RETAINED)

    def get(self, lease_id: str) -> Lease:
        with self._lock:
            return self._lookup(lease_id)

    def active_leases(self) -> list[Lease]:
        with self._lock:
            return [l for l in self._leases.values() if l.active]

    # --- interne (verrou tenu) ---
    def _lookup(self, lease_id: object) -> Lease:
        lease = self._leases.get(lease_id) if isinstance(lease_id, str) else None
        if lease is None:
            raise AdmissionError(ErrorCode.E_INVALID_STATE, "bail inconnu")
        return lease

    def _free(self, lease: Lease, state: LeaseState) -> None:
        if self._zeroizer is not None:
            self._zeroizer(lease)
        self._used -= self._sizes.pop(lease.lease_id)
        lease.state = state
        # Les baux terminés ne sont pas conservés indéfiniment : seul l'état final reste lisible
        # via l'objet renvoyé ; l'index ne garde que les baux actifs.
        self._leases.pop(lease.lease_id, None)

    def _expire_locked(self, now: float) -> list[str]:
        out: list[str] = []
        for lease in list(self._leases.values()):
            if lease.state is LeaseState.RESERVED and now >= lease.expires_at:
                self._free(lease, LeaseState.EXPIRED)
                out.append(lease.lease_id)
            elif (lease.state is LeaseState.RETAINED and lease.retention_expires_at is not None
                  and now >= lease.retention_expires_at):
                self._free(lease, LeaseState.EXPIRED)
                out.append(lease.lease_id)
        return out

    def _retained_oldest_first(self) -> list[Lease]:
        ret = [l for l in self._leases.values() if l.state is LeaseState.RETAINED]
        ret.sort(key=lambda l: (l.retained_since, l.created_at, l.lease_id))
        return ret

    def _evict_for_locked(self, nbytes: int) -> list[str]:
        need = nbytes - (self._capacity - self._used)
        if need <= 0:
            return []
        victims: list[Lease] = []
        freed = 0
        for lease in self._retained_oldest_first():
            if freed >= need:
                break
            victims.append(lease)
            freed += self._sizes[lease.lease_id]
        if freed < need:
            return []  # éviction inutile : on n'évince rien
        for lease in victims:
            self._free(lease, LeaseState.EVICTED)
        return [l.lease_id for l in victims]

    # --- opérations ---
    def reserve(self, session_id: str, breakdown: VramBreakdown | int, ttl_s: float, now: float,
                evict_retained: bool = True) -> Lease:
        """Réserve atomiquement ``breakdown.total`` octets ou lève ``E_NO_CAPACITY``.

        Purge d'abord les baux expirés ; si ``evict_retained``, évince les sessions retenues les
        plus anciennes seulement si cela suffit à admettre la demande.
        """
        if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
            raise AdmissionError(ErrorCode.E_MALFORMED, "session_id invalide")
        if isinstance(breakdown, VramBreakdown):
            nbytes, bd = _breakdown_total(breakdown), breakdown
        else:
            nbytes, bd = _size(breakdown), None
        ttl = _ttl("ttl_s", ttl_s)
        t = _now(now)
        with self._lock:
            self._expire_locked(t)
            if any(l.session_id == session_id for l in self._leases.values()):
                raise AdmissionError(ErrorCode.E_INVALID_STATE, "session déjà admise sur ce budget")
            if len(self._leases) >= MAX_LEASES:
                raise AdmissionError(ErrorCode.E_NO_CAPACITY, "trop de baux actifs")
            if nbytes > self._capacity:
                raise AdmissionError(ErrorCode.E_NO_CAPACITY, "demande supérieure au budget total")
            evicted: list[str] = []
            if nbytes > self._capacity - self._used and evict_retained:
                evicted = self._evict_for_locked(nbytes)
            if nbytes > self._capacity - self._used:
                raise AdmissionError(ErrorCode.E_NO_CAPACITY,
                                     f"demande {nbytes} o > disponible {self._capacity - self._used} o")
            self._seq += 1
            lease = Lease(f"lease-{self._seq}", session_id, nbytes, bd, t, t + ttl,
                          evicted=tuple(evicted))
            self._leases[lease.lease_id] = lease
            self._sizes[lease.lease_id] = nbytes
            self._used += nbytes
            return lease

    def confirm(self, lease_id: str, now: float) -> Lease:
        """Confirme un bail au démarrage effectif de la session ; un bail expiré est refusé."""
        t = _now(now)
        with self._lock:
            lease = self._lookup(lease_id)
            if lease.state is not LeaseState.RESERVED:
                raise AdmissionError(ErrorCode.E_INVALID_STATE, f"bail {lease.state.value}")
            if t >= lease.expires_at:
                self._free(lease, LeaseState.EXPIRED)
                raise AdmissionError(ErrorCode.E_INVALID_STATE, "bail expiré")
            lease.state = LeaseState.CONFIRMED
            return lease

    def retain(self, lease_id: str, now: float,
               retention_ttl_s: float = DEFAULT_RETENTION_TTL_S) -> Lease:
        """Passe une session confirmée en rétention entre deux tours (§8.9)."""
        t = _now(now)
        ttl = _ttl("retention_ttl_s", retention_ttl_s)
        with self._lock:
            lease = self._lookup(lease_id)
            if lease.state is not LeaseState.CONFIRMED:
                raise AdmissionError(ErrorCode.E_INVALID_STATE, f"bail {lease.state.value}")
            lease.state = LeaseState.RETAINED
            lease.retained_since = t
            lease.retention_expires_at = t + ttl
            return lease

    def resume(self, lease_id: str, now: float) -> Lease:
        """Reprend une session retenue (nouveau tour) si elle n'a pas expiré."""
        t = _now(now)
        with self._lock:
            lease = self._lookup(lease_id)
            if lease.state is not LeaseState.RETAINED:
                raise AdmissionError(ErrorCode.E_INVALID_STATE, f"bail {lease.state.value}")
            if lease.retention_expires_at is not None and t >= lease.retention_expires_at:
                self._free(lease, LeaseState.EXPIRED)
                raise AdmissionError(ErrorCode.E_INVALID_STATE, "rétention expirée")
            lease.state = LeaseState.CONFIRMED
            lease.retained_since = lease.retention_expires_at = None
            return lease

    def release(self, lease_id: str) -> Lease:
        """Libère un bail actif (le zeroizer efface les pages avant réutilisation, §10.3).

        Une double libération est refusée explicitement (``E_INVALID_STATE``).
        """
        with self._lock:
            lease = self._lookup(lease_id)
            self._free(lease, LeaseState.RELEASED)
            return lease

    def expire(self, now: float) -> list[str]:
        """Libère les baux non confirmés échus et les rétentions échues ; renvoie leurs ids."""
        t = _now(now)
        with self._lock:
            return self._expire_locked(t)

    def evict_retained_for(self, nbytes: int) -> list[str]:
        """Évince les sessions retenues les plus anciennes jusqu'à libérer de quoi loger ``nbytes``.

        N'évince rien (liste vide) si la place suffit déjà ou si toutes les rétentions réunies
        ne suffiraient pas.
        """
        n = _size(nbytes)
        with self._lock:
            return self._evict_for_locked(n)
