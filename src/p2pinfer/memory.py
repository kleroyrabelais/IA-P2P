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
    """Premier filtre M2 (§1.6) : ``requis > VRAM_utile(chaque hôte)`` et ``requis ≤ Σ VRAM_utile``.

    ``requis = (poids + KV + workspace) × (1 + marge)`` ; répartir ``requis`` sur les hôtes
    équivaut à laisser au moins ``marge`` de la charge de chaque hôte en réserve.

    Ce filtre ne prouve pas l'exécutabilité (v9 §1.6) : la preuve exige une coupure contiguë
    dont chaque plage tient dans le budget de son hôte, voir :func:`m2_plan_verdict`.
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


# --- Coupure contiguë vérifiée hôte par hôte (v9 §1.6, §10.1) ----------------------------------

MAX_GROUPS = MAX_LAYERS + 2  # couches + embedding + tête


def host_budget(total_vram: int, quota: int | None = None, committed: int = 0) -> int:
    """Budget local d'un appareil (§10.1) : ``min(VRAM utile, quota) − engagements``, borné à 0.

    ``committed`` ne doit contenir que les budgets engagés qui ne sont pas déjà déduits de
    ``total_vram`` : une même réservation n'est jamais retranchée deux fois.
    """
    avail = usable_vram(total_vram)
    if quota is not None:
        avail = min(avail, _bytes("quota", quota))
    return max(0, avail - _bytes("committed", committed))


@dataclass(frozen=True)
class HostSlice:
    """Plage ``[start, end)`` de groupes indivisibles portée par un hôte de la chaîne."""

    host: int       # indice dans ``host_budgets`` (ordre de la chaîne)
    start: int
    end: int
    subtotal: int   # groupes + frais fixes de l'hôte + copie éventuelle de poids liés
    margin: int     # ceil(subtotal × marge)
    budget: int

    @property
    def total(self) -> int:
        return self.subtotal + self.margin


@dataclass(frozen=True)
class ContiguousPlan:
    """Résultat de :func:`contiguous_plan` ; ``slices`` est vide si ``feasible`` est faux."""

    feasible: bool
    slices: tuple[HostSlice, ...]
    reasons: tuple[str, ...]


def _seq(name: str, value: object, hi: int) -> list[int]:
    if not isinstance(value, (list, tuple)):
        raise AdmissionError(ErrorCode.E_MALFORMED, f"{name} doit être une liste")
    if not 1 <= len(value) <= hi:
        raise AdmissionError(ErrorCode.E_LIMIT, f"taille de {name} hors de [1, {hi}]")
    out = [_bytes(f"{name}[{i}]", v) for i, v in enumerate(value)]
    if sum(out) > MAX_BYTES:
        raise AdmissionError(ErrorCode.E_LIMIT, f"somme de {name} hors plafond")
    return out


class _Cost:
    """Charge exacte d'une plage sur un hôte, à partir des sommes préfixes des groupes."""

    def __init__(self, group_bytes: object, host_budgets: object, host_overhead: object,
                 tied_copy_bytes: object, margin: object) -> None:
        self.m = _frac("margin", margin, MIN_MARGIN, MAX_MARGIN)
        groups = _seq("group_bytes", group_bytes, MAX_GROUPS)
        self.budgets = _seq("host_budgets", host_budgets, MAX_HOSTS)
        if isinstance(host_overhead, (list, tuple)):
            self.overhead = _seq("host_overhead", host_overhead, MAX_HOSTS)
            if len(self.overhead) != len(self.budgets):
                raise AdmissionError(ErrorCode.E_MALFORMED,
                                     "host_overhead et host_budgets de tailles différentes")
        else:
            self.overhead = [_bytes("host_overhead", host_overhead)] * len(self.budgets)
        self.tied = _bytes("tied_copy_bytes", tied_copy_bytes)
        self.n = len(groups)
        self.prefix = [0]
        for g in groups:
            self.prefix.append(self.prefix[-1] + g)

    def slice(self, host: int, start: int, end: int, tied: bool = False) -> HostSlice:
        sub = (self.prefix[end] - self.prefix[start] + self.overhead[host]
               + (self.tied if tied else 0))
        return HostSlice(host, start, end, sub, _ceil_mul(sub, self.m), self.budgets[host])

    def fits(self, host: int, start: int, end: int, tied: bool = False) -> bool:
        s = self.slice(host, start, end, tied)
        return s.total <= s.budget


def contiguous_plan(group_bytes: list[int], host_budgets: list[int], *,
                    host_overhead: int | list[int] = 0, tied_copy_bytes: int = 0,
                    margin: float | Fraction | str = MIN_MARGIN) -> ContiguousPlan:
    """Cherche une coupure contiguë dont chaque plage tient dans le budget de son hôte (§10.1).

    ``group_bytes`` liste, dans l'ordre du modèle, des groupes indivisibles (embedding, couches,
    tête…) avec leurs poids résidents et leur KV au contexte et à la concurrence de recette.
    ``host_budgets`` donne le budget local de chaque hôte (:func:`host_budget`) dans l'ordre de
    la chaîne. ``host_overhead`` (pic d'activations, buffers moteur, fragmentation) est imputé à
    chaque hôte utilisé. ``tied_copy_bytes`` est la copie des poids liés (embedding = tête)
    imputée à l'hôte portant le dernier groupe s'il diffère de celui qui porte le premier.
    La marge (≥ 10 %) s'ajoute au sous-total de chaque hôte, arrondie à l'octet supérieur.

    Un hôte peut rester sans plage. Pour l'ordre de chaîne donné, le résultat est exact : un plan
    est trouvé si et seulement s'il en existe un. L'optimisation du coût relève du §8.2.
    """
    c = _Cost(group_bytes, host_budgets, host_overhead, tied_copy_bytes, margin)
    hosts = len(c.budgets)
    # reach[h] : plus long préfixe de groupes couvrable par les hôtes 0..h-1 (remplissage glouton,
    # optimal car la charge d'une plage croît avec la plage).
    reach, greedy = [0], []
    for h in range(hosts):
        start = end = reach[-1]
        while end < c.n and c.fits(h, start, end + 1):
            end += 1
        greedy.append((start, end))
        reach.append(end)
    for last in range(hosts):
        # Tout préfixe ≤ reach[last] est atteignable en tronquant les plages gloutonnes
        # (sous-plages d'une plage admissible). Le dernier hôte porte soit tout le modèle
        # (cut = 0, sans copie liée), soit la plus courte queue possible (copie imputée).
        for cut in dict.fromkeys((0, min(reach[last], c.n - 1))):
            if not c.fits(last, cut, c.n, tied=cut > 0):
                continue
            slices = [c.slice(h, s, min(e, cut)) for h, (s, e) in enumerate(greedy[:last])
                      if s < min(e, cut)]
            slices.append(c.slice(last, cut, c.n, tied=cut > 0))
            return ContiguousPlan(True, tuple(slices), ())
    return ContiguousPlan(False, (), (
        f"aucune coupure contiguë de {c.n} groupe(s) ne respecte le budget de chacun des "
        f"{hosts} hôte(s) dans l'ordre de la chaîne",))


@dataclass(frozen=True)
class M2PlanVerdict:
    """Verdict M2 v9 (§1.6) : plan contigu à au moins deux hôtes, aucun hôte seul suffisant."""

    valid: bool
    plan: ContiguousPlan
    single_hosts: tuple[int, ...]   # hôtes capables de porter seuls tout le modèle (doit être vide)
    reasons: tuple[str, ...]


def m2_plan_verdict(group_bytes: list[int], host_budgets: list[int], *,
                    host_overhead: int | list[int] = 0, tied_copy_bytes: int = 0,
                    margin: float | Fraction | str = MIN_MARGIN) -> M2PlanVerdict:
    """Règle M2 v9 (§1.6) : la somme des budgets n'est qu'un premier filtre.

    Valide si et seulement si aucun hôte ne peut exécuter seul le modèle et qu'une coupure
    contiguë ``[start, end)`` répartie sur au moins deux hôtes respecte le budget de chacun.
    """
    c = _Cost(group_bytes, host_budgets, host_overhead, tied_copy_bytes, margin)
    plan = contiguous_plan(group_bytes, host_budgets, host_overhead=host_overhead,
                           tied_copy_bytes=tied_copy_bytes, margin=margin)
    single = tuple(h for h in range(len(c.budgets)) if c.fits(h, 0, c.n))
    reasons: list[str] = []
    if len(c.budgets) < 2:
        reasons.append("au moins deux hôtes sont nécessaires")
    if single:
        reasons.append(f"hôte(s) {list(single)} capable(s) de porter seul(s) le modèle : "
                       "la distribution n'est pas démontrée")
    reasons.extend(plan.reasons)
    if plan.feasible and len(plan.slices) < 2 and not single:
        reasons.append("le plan n'utilise qu'un hôte")
    return M2PlanVerdict(not reasons, plan, single, tuple(reasons))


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
