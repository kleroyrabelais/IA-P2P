"""Estimation du temps de mise en service ``T_ready`` (CDC v8 §6.5, §3.2 ; v9 §3.2, SLO, §16.2).

``T_ready = T_download + T_verify + T_disk_to_device + T_engine_init + T_warmup``, chaque
composante prise sur le chemin critique. Les débits réseau sont en bit/s décimaux (8 bits par
octet), les débits disque, hachage et copie vers l'appareil en octets/s.

États d'une partition sur un nœud (§6.5.4) :

* ``ABSENT``   : téléchargement + vérification + disque→appareil + init + warm-up ;
* ``EN_CACHE`` : (revérification si demandée) + disque→appareil + init + warm-up ;
* ``CHARGE``   : déjà en VRAM ; 0 s, plus le warm-up si le moteur n'a pas encore tourné ;
* ``ACTIF``    : déjà dans une session ; 0 s.

Modèle disque→appareil, choisi **avant** la mesure :

* ``serial``  : ``octets / disque + octets / H2D`` (lecture puis copie, comme un chargeur
  séquentiel qui lit chaque tenseur puis le copie) ;
* ``overlap`` : ``octets / min(disque, H2D)`` (lecture et copie en flux recouvrants).

Toute entrée est non fiable (§0.4) : NaN, valeur nulle ou négative, booléen ou taille hors
plafond sont refusés par ``AdmissionError`` (``E_MALFORMED`` ou ``E_LIMIT``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.memory import _bytes, _positive_rate

MAX_SECONDS = 30 * 24 * 3600.0   # un mois : au-delà, valeur absurde
DISK_MODELS = ("serial", "overlap")
DEFAULT_TOLERANCE = 0.25         # v9 §16.2 : T_ready conforme à l'estimation affichée à ± 25 %


class PartitionState(str, Enum):
    ABSENT = "ABSENT"
    EN_CACHE = "EN_CACHE"
    CHARGE = "CHARGE"
    ACTIF = "ACTIF"


def _seconds(name: str, value: object) -> float:
    """Durée finie, ≥ 0 et bornée ; refuse bool et non-numériques."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdmissionError(ErrorCode.E_MALFORMED, f"{name} doit être numérique")
    if not math.isfinite(value) or value < 0 or value > MAX_SECONDS:
        raise AdmissionError(ErrorCode.E_LIMIT, f"{name} doit être fini, ≥ 0 et ≤ {MAX_SECONDS:g} s")
    return float(value)


@dataclass(frozen=True)
class ReadyRates:
    """Débits et durées fixes mesurés ou annoncés pour un candidat.

    ``net_bps`` : débit utile de téléchargement (bit/s), requis pour ``ABSENT`` ;
    ``verify_Bps`` : débit de hachage effectif (o/s) ; ``disk_Bps`` : lecture disque (o/s) ;
    ``h2d_Bps`` : copie hôte→appareil (o/s) ; ``init_s`` : initialisation moteur ;
    ``warmup_s`` : premier forward ; ``model`` : ``serial`` ou ``overlap``.
    """

    verify_Bps: float
    disk_Bps: float
    h2d_Bps: float
    init_s: float
    warmup_s: float
    net_bps: float | None = None
    model: str = "serial"

    def __post_init__(self) -> None:
        _positive_rate("verify_Bps", self.verify_Bps)
        _positive_rate("disk_Bps", self.disk_Bps)
        _positive_rate("h2d_Bps", self.h2d_Bps)
        _seconds("init_s", self.init_s)
        _seconds("warmup_s", self.warmup_s)
        if self.net_bps is not None:
            _positive_rate("net_bps", self.net_bps)
        if not isinstance(self.model, str) or self.model not in DISK_MODELS:
            raise AdmissionError(ErrorCode.E_UNSUPPORTED, f"modèle disque→appareil inconnu : {self.model!r}")


@dataclass(frozen=True)
class ReadyEstimate:
    state: PartitionState
    size_bytes: int
    download_s: float
    verify_s: float
    disk_to_device_s: float
    init_s: float
    warmup_s: float

    @property
    def total_s(self) -> float:
        return self.download_s + self.verify_s + self.disk_to_device_s + self.init_s + self.warmup_s

    def as_dict(self) -> dict:
        return {"state": self.state.value, "size_bytes": self.size_bytes, "download_s": self.download_s,
                "verify_s": self.verify_s, "disk_to_device_s": self.disk_to_device_s,
                "init_s": self.init_s, "warmup_s": self.warmup_s, "total_s": self.total_s}


def disk_to_device_s(size_bytes: int, rates: ReadyRates) -> float:
    n = _bytes("size_bytes", size_bytes)
    if rates.model == "serial":
        return _seconds("disk_to_device_s", n / rates.disk_Bps + n / rates.h2d_Bps)
    return _seconds("disk_to_device_s", n / min(rates.disk_Bps, rates.h2d_Bps))


def estimate_t_ready(size_bytes: int, state: PartitionState, rates: ReadyRates, *, reverify: bool = False,
                     warmup_loaded: bool = False, verify_bytes: int | None = None) -> ReadyEstimate:
    """Estime ``T_ready`` d'une partition de ``size_bytes`` octets sur un candidat (§6.5.1).

    ``verify_bytes`` : octets hachés si différents de la partition (fichiers entiers, par ex.).
    ``reverify`` : revérifie une partition ``EN_CACHE`` avant chargement.
    ``warmup_loaded`` : compte le warm-up d'une partition ``CHARGE`` jamais exécutée.
    """
    n = _bytes("size_bytes", size_bytes)
    if not isinstance(state, PartitionState):
        raise AdmissionError(ErrorCode.E_MALFORMED, "état de partition inconnu")
    if not isinstance(rates, ReadyRates):
        raise AdmissionError(ErrorCode.E_MALFORMED, "débits attendus en ReadyRates")
    if not isinstance(reverify, bool) or not isinstance(warmup_loaded, bool):
        raise AdmissionError(ErrorCode.E_MALFORMED, "reverify et warmup_loaded sont booléens")
    nv = n if verify_bytes is None else _bytes("verify_bytes", verify_bytes)
    zero = ReadyEstimate(state, n, 0.0, 0.0, 0.0, 0.0, 0.0)
    if state is PartitionState.ACTIF:
        return zero
    if state is PartitionState.CHARGE:
        return ReadyEstimate(state, n, 0.0, 0.0, 0.0, 0.0, rates.warmup_s if warmup_loaded else 0.0)
    download = 0.0
    verify = nv / rates.verify_Bps if (reverify or state is PartitionState.ABSENT) else 0.0
    if state is PartitionState.ABSENT:
        if rates.net_bps is None:
            raise AdmissionError(ErrorCode.E_MALFORMED, "net_bps requis pour une partition ABSENT")
        download = _seconds("download_s", n * 8 / rates.net_bps)
    est = ReadyEstimate(state, n, download, _seconds("verify_s", verify), disk_to_device_s(n, rates),
                        rates.init_s, rates.warmup_s)
    _seconds("total_s", est.total_s)  # composantes calculées bornées : jamais inf ni absurde (§0.4)
    return est


def relative_error(estimated_s: float, measured_s: float) -> float:
    """(estimé − mesuré) / mesuré ; le mesuré doit être > 0."""
    est = _seconds("estimated_s", estimated_s)
    mes = _positive_rate("measured_s", measured_s)
    return (est - mes) / mes


def within_tolerance(estimated_s: float, measured_s: float, tol: float = DEFAULT_TOLERANCE) -> bool:
    """Vrai si ``|estimé − mesuré| ≤ tol × mesuré`` (v9 §16.2, ± 25 % par défaut)."""
    t = _positive_rate("tol", tol)
    if t > 1:
        raise AdmissionError(ErrorCode.E_LIMIT, "tolérance > 100 %")
    est = _seconds("estimated_s", estimated_s)
    mes = _positive_rate("measured_s", measured_s)
    return abs(est - mes) <= t * mes
