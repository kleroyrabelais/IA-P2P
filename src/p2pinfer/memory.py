"""Dimensionnement mémoire : KV, VRAM utile, admission par partition, règle M2 (CDC §1.6, §3.5, §10).

Toutes les tailles sont des entiers en octets. Les fractions (marges) sont converties en
``Fraction`` exactes puis arrondies vers le haut : on surestime toujours, jamais l'inverse.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction

from p2pinfer.errors import AdmissionError, ErrorCode

KIB = 1024
MIB = 1024 * KIB
GIB = 1024 * MIB

# Plafonds de validation (entrées potentiellement issues d'un manifeste non fiable).
MAX_BYTES = 1 << 50          # 1 Pio : au-delà, valeur absurde
MAX_LAYERS = 4096
MAX_HEADS = 4096
MAX_HEAD_DIM = 65536
MAX_HIDDEN = 1 << 20
MAX_VOCAB = 1 << 24
MAX_CONTEXT = 1 << 24
MAX_CONCURRENCY = 4096
MAX_PARAMS = 1 << 44
MAX_HOSTS = 1024
MAX_TOPK = 1 << 16
ALLOWED_BYTES_PER_VALUE = (1, 2, 4)  # Q8/FP8, FP16/BF16, F32
# Décimal simple, sans exposant : Fraction("1e999999999") calculerait 10**exposant (DoS).
_DECIMAL_RE = re.compile(r"[0-9]{1,6}(?:\.[0-9]{1,12})?")

MIN_MARGIN = Fraction(1, 10)  # marge ≥ 10 % (§1.6, §10.1)
MAX_MARGIN = Fraction(1)
TOKEN_ID_BYTES = 4            # identifiant de token (§10.5)
DISPLAY_RESERVE_MIN = GIB     # marge OS / bureau (§5.5 « Affichage »)


# --- validation -------------------------------------------------------------------------------

def _int(name: str, value: object, lo: int, hi: int) -> int:
    """Entier borné ; refuse bool, float et hors plage."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise AdmissionError(ErrorCode.E_MALFORMED, f"{name} doit être un entier")
    if value < lo or value > hi:
        raise AdmissionError(ErrorCode.E_LIMIT, f"{name}={value} hors de [{lo}, {hi}]")
    return value


def _bpv(value: object) -> int:
    v = _int("bytes_per_value", value, 1, 4)
    if v not in ALLOWED_BYTES_PER_VALUE:
        raise AdmissionError(ErrorCode.E_UNSUPPORTED, f"bytes_per_value={v} non supporté")
    return v


def _frac(name: str, value: object, lo: Fraction, hi: Fraction) -> Fraction:
    """Fraction exacte (int, float fini, Fraction ou str décimal) dans [lo, hi]."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction, str)):
        raise AdmissionError(ErrorCode.E_MALFORMED, f"{name} doit être numérique")
    if isinstance(value, float) and not math.isfinite(value):
        raise AdmissionError(ErrorCode.E_MALFORMED, f"{name} non fini")
    if isinstance(value, str) and not _DECIMAL_RE.fullmatch(value):
        raise AdmissionError(ErrorCode.E_MALFORMED, f"{name} : décimal simple attendu")
    try:
        # float : conversion exacte puis limitation du dénominateur (évite les exposants géants)
        f = (Fraction(value).limit_denominator(10 ** 12) if isinstance(value, float)
             else Fraction(value))
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise AdmissionError(ErrorCode.E_MALFORMED, f"{name} invalide") from exc
    if f < lo or f > hi:
        raise AdmissionError(ErrorCode.E_LIMIT, f"{name}={float(f)} hors de [{float(lo)}, {float(hi)}]")
    return f


def _positive_rate(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdmissionError(ErrorCode.E_MALFORMED, f"{name} doit être numérique")
    if isinstance(value, int) and value > MAX_BYTES * 8:
        raise AdmissionError(ErrorCode.E_LIMIT, f"{name} hors plafond")
    if not math.isfinite(value) or value <= 0:
        raise AdmissionError(ErrorCode.E_LIMIT, f"{name} doit être fini et > 0")
    return float(value)


def _ceil_mul(n: int, f: Fraction) -> int:
    """ceil(n × f) exact."""
    return -((-n * f.numerator) // f.denominator)


def _bytes(name: str, value: object) -> int:
    return _int(name, value, 0, MAX_BYTES)


# --- KV et activations (§10.2, §3.2, §10.5) -------------------------------------------------

def kv_bytes_per_token(attn_layers: int, kv_heads: int, head_dim: int, bytes_per_value: int) -> int:
    """KV par token = 2 × couches_attention × têtes_KV × dim_tête × octets (§10.2, GQA global)."""
    layers = _int("attn_layers", attn_layers, 0, MAX_LAYERS)
    heads = _int("kv_heads", kv_heads, 1, MAX_HEADS)
    hd = _int("head_dim", head_dim, 1, MAX_HEAD_DIM)
    return 2 * layers * heads * hd * _bpv(bytes_per_value)


def kv_bytes(kv_per_token: int, context: int, concurrency: int = 1) -> int:
    """KV réservé pour ``concurrency`` sessions au contexte maximal (réservé à l'admission)."""
    per_tok = _bytes("kv_per_token", kv_per_token)
    ctx = _int("context", context, 0, MAX_CONTEXT)
    conc = _int("concurrency", concurrency, 1, MAX_CONCURRENCY)
    total = per_tok * ctx * conc
    if total > MAX_BYTES:
        raise AdmissionError(ErrorCode.E_LIMIT, "KV total hors plafond")
    return total


def activation_bytes_per_token(hidden_size: int, bytes_per_value: int) -> int:
    """Activation de frontière par token : d × b (§3.2)."""
    return _int("hidden_size", hidden_size, 1, MAX_HIDDEN) * _bpv(bytes_per_value)


def boundary_journal_bytes(tokens: int, hidden_size: int, bytes_per_value: int,
                           first_boundary: bool = False) -> int:
    """Taille du journal de frontière (§10.5) : d × b par token, 4 octets/token pour la 1re frontière."""
    n = _int("tokens", tokens, 0, MAX_CONTEXT)
    if first_boundary:
        _int("hidden_size", hidden_size, 1, MAX_HIDDEN)
        _bpv(bytes_per_value)
        return n * TOKEN_ID_BYTES
    return n * activation_bytes_per_token(hidden_size, bytes_per_value)


# --- VRAM utile et admission par partition (§5.5, §10.1) -------------------------------------

def display_reserve(total_vram: int) -> int:
    """Marge OS / bureau : max(1 Gio, 10 % de la VRAM totale) (§5.5)."""
    total = _bytes("total_vram", total_vram)
    return max(DISPLAY_RESERVE_MIN, -(-total // 10))


def usable_vram(total_vram: int) -> int:
    """VRAM utile = totale − max(1 Gio, 10 %), bornée à 0 (§1.6)."""
    total = _bytes("total_vram", total_vram)
    return max(0, total - display_reserve(total))


@dataclass(frozen=True)
class VramBreakdown:
    """Décomposition de ``VRAM_requise`` pour une partition (§10.1)."""

    weights: int
    kv: int
    activations: int
    buffers: int
    fragmentation: int
    margin: int
    margin_frac: Fraction = field(default=MIN_MARGIN)

    @property
    def subtotal(self) -> int:
        return self.weights + self.kv + self.activations + self.buffers + self.fragmentation

    @property
    def total(self) -> int:
        return self.subtotal + self.margin


def partition_vram_required(weights: int, kv_per_token: int, context: int, concurrency: int = 1,
                            activations: int = 0, buffers: int = 0, fragmentation: int = 0,
                            margin_frac: float | Fraction | str = MIN_MARGIN) -> VramBreakdown:
    """VRAM_requise = poids + KV(contexte_max, concurrence) + activations + buffers + fragmentation + marge.

    La marge (≥ 10 %) s'applique au sous-total et est arrondie vers le haut.
    """
    m = _frac("margin_frac", margin_frac, MIN_MARGIN, MAX_MARGIN)
    w = _bytes("weights", weights)
    kv = kv_bytes(kv_per_token, context, concurrency)
    act = _bytes("activations", activations)
    buf = _bytes("buffers", buffers)
    frag = _bytes("fragmentation", fragmentation)
    subtotal = w + kv + act + buf + frag
    if subtotal > MAX_BYTES:
        raise AdmissionError(ErrorCode.E_LIMIT, "VRAM requise hors plafond")
    return VramBreakdown(w, kv, act, buf, frag, _ceil_mul(subtotal, m), m)


# --- Règle de choix de M2 (§1.6) --------------------------------------------------------------

@dataclass(frozen=True)
class M2Verdict:
    """Verdict structuré de la règle M2."""

    valid: bool
    required: int            # poids + KV + workspace + marge
    margin: int
    usable_per_host: tuple[int, ...]
    usable_sum: int
    fits_single_host: bool   # doit être False
    fits_sum: bool           # doit être True
    reasons: tuple[str, ...]


def m2_is_valid(weights: int, kv_at_ctx: int, workspace: int, hosts_total_vram: list[int],
                margin: float | Fraction | str = MIN_MARGIN) -> M2Verdict:
    """Règle M2 (§1.6) : ``requis > VRAM_utile(chaque hôte)`` et ``requis ≤ Σ VRAM_utile``.

    ``requis = (poids + KV + workspace) × (1 + marge)`` ; répartir ``requis`` sur les hôtes
    équivaut à laisser au moins ``marge`` de la charge de chaque hôte en réserve.
    """
    m = _frac("margin", margin, MIN_MARGIN, MAX_MARGIN)
    if not isinstance(hosts_total_vram, (list, tuple)):
        raise AdmissionError(ErrorCode.E_MALFORMED, "hosts_total_vram doit être une liste")
    if not 1 <= len(hosts_total_vram) <= MAX_HOSTS:
        raise AdmissionError(ErrorCode.E_LIMIT, f"nombre d'hôtes hors de [1, {MAX_HOSTS}]")
    base = _bytes("weights", weights) + _bytes("kv_at_ctx", kv_at_ctx) + _bytes("workspace", workspace)
    margin_b = _ceil_mul(base, m)
    required = base + margin_b
    usable = tuple(usable_vram(h) for h in hosts_total_vram)
    usable_sum = sum(usable)
    fits_single = any(required <= u for u in usable)
    fits_sum = required <= usable_sum
    reasons: list[str] = []
    if fits_single:
        reasons.append("le modèle tient sur un seul hôte : la distribution n'est pas démontrée")
    if not fits_sum:
        reasons.append(f"requis {required} o > Σ VRAM utile {usable_sum} o")
    if len(usable) < 2:
        reasons.append("au moins deux hôtes sont nécessaires")
    return M2Verdict(not reasons, required, margin_b, usable, usable_sum, fits_single, fits_sum,
                     tuple(reasons))


def estimate_4bit_weights(params: int) -> int:
    """Poids quantifiés 4 bits ≈ 0,6 octet/paramètre (indicatif, à mesurer, §1.6)."""
    p = _int("params", params, 0, MAX_PARAMS)
    return -(-p * 6 // 10)


# --- Tête de sortie (§3.5) --------------------------------------------------------------------

def output_head_bytes(vocab_size: int, hidden_size: int, bytes_per_value: int) -> int:
    """Poids de la tête : vocab × d × b (relus à chaque token en Decode)."""
    v = _int("vocab_size", vocab_size, 1, MAX_VOCAB)
    d = _int("hidden_size", hidden_size, 1, MAX_HIDDEN)
    return v * d * _bpv(bytes_per_value)


def output_head_compute_s(head_bytes: int, mem_bandwidth_bps: float) -> float:
    """Durée de calcul de tête ≈ octets lus / bande passante mémoire (octets/s)."""
    return _bytes("head_bytes", head_bytes) / _positive_rate("mem_bandwidth_bps", mem_bandwidth_bps)


HEAD_OPTIONS = ("A", "B", "C", "D")


def head_return_bytes(option: str, vocab_size: int, hidden_size: int, bytes_per_value: int,
                      k: int = 64) -> int:
    """Octets renvoyés au client par token selon l'option de sortie (§3.5).

    A : identifiant de token ; B : top-k (index 4 o + valeur b) ; C : logits complets vocab × b ;
    D : activation finale d × b (tête locale).
    """
    if option not in HEAD_OPTIONS:
        raise AdmissionError(ErrorCode.E_UNSUPPORTED, f"option de sortie inconnue : {option!r}")
    v = _int("vocab_size", vocab_size, 1, MAX_VOCAB)
    d = _int("hidden_size", hidden_size, 1, MAX_HIDDEN)
    b = _bpv(bytes_per_value)
    if option == "A":
        return TOKEN_ID_BYTES
    if option == "B":
        kk = _int("k", k, 1, min(MAX_TOPK, v))
        return kk * (TOKEN_ID_BYTES + b)
    if option == "C":
        return v * b
    return d * b


def transfer_time_s(nbytes: int, bitrate_bps: float) -> float:
    """Durée de transfert d'un volume à un débit en bit/s."""
    return _bytes("nbytes", nbytes) * 8 / _positive_rate("bitrate_bps", bitrate_bps)
