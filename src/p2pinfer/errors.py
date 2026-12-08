"""Codes d'erreur structurés (CDC §7.6, §20.1).

Toute fonction réseau ou moteur lève une sous-classe de ``P2PError`` portant un code, un caractère
fatal ou récupérable et une action de reprise suggérée. Aucune erreur n'est avalée en silence.
"""

from __future__ import annotations

from enum import Enum


class ErrorCode(str, Enum):
    E_VERSION = "E_VERSION"
    E_MANIFEST_MISMATCH = "E_MANIFEST_MISMATCH"
    E_NUMERIC_CLASS = "E_NUMERIC_CLASS"
    E_UNTRUSTED = "E_UNTRUSTED"
    E_NO_CAPACITY = "E_NO_CAPACITY"
    E_BACKPRESSURE = "E_BACKPRESSURE"
    E_CANCELLED = "E_CANCELLED"
    E_INTERNAL = "E_INTERNAL"
    # Extensions du cœur de référence (non listées au §7.6, refus explicites)
    E_MALFORMED = "E_MALFORMED"          # trame / manifeste / tenseur invalide
    E_LIMIT = "E_LIMIT"                  # taille ou dimension hors plafond
    E_UNSUPPORTED = "E_UNSUPPORTED"      # paramètre ou option non supporté (§14.2)
    E_INVALID_STATE = "E_INVALID_STATE"  # transition de session interdite (§8.7)
    E_PEER_LOST = "E_PEER_LOST"          # saut perdu (lien fermé, délai) : nouvelle sélection


FATAL = {
    ErrorCode.E_VERSION: True,
    ErrorCode.E_MANIFEST_MISMATCH: True,
    ErrorCode.E_NUMERIC_CLASS: True,
    ErrorCode.E_UNTRUSTED: True,
    ErrorCode.E_NO_CAPACITY: False,
    ErrorCode.E_BACKPRESSURE: False,
    ErrorCode.E_CANCELLED: False,
    ErrorCode.E_INTERNAL: True,
    ErrorCode.E_MALFORMED: True,
    ErrorCode.E_LIMIT: True,
    ErrorCode.E_UNSUPPORTED: True,
    ErrorCode.E_INVALID_STATE: True,
    ErrorCode.E_PEER_LOST: False,
}

RECOVERY = {
    ErrorCode.E_NO_CAPACITY: "select_other_node",
    ErrorCode.E_PEER_LOST: "select_other_node",
    ErrorCode.E_BACKPRESSURE: "wait_for_credit",
    ErrorCode.E_CANCELLED: "none",
}


class P2PError(Exception):
    """Erreur structurée : ``code``, ``fatal``, ``recovery``."""

    def __init__(self, code: ErrorCode, message: str = "") -> None:
        self.code = ErrorCode(code)
        self.fatal = FATAL[self.code]
        self.recovery = RECOVERY.get(self.code, "abort_session")
        super().__init__(f"{self.code.value}: {message}" if message else self.code.value)


class ProtocolError(P2PError):
    """Erreur de trame ou de négociation (§7.5, §7.6)."""


class ManifestError(P2PError):
    """Manifeste invalide, falsifié ou incompatible (§6.3, §6.4)."""


class AdmissionError(P2PError):
    """Admission mémoire refusée ou bail invalide (§10.1, §20.2)."""


class EngineError(P2PError):
    """Erreur du moteur d'inférence (§9.1)."""


class SessionError(P2PError):
    """Transition de session invalide (§8.7)."""
