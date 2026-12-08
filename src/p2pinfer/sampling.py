"""Échantillonneur de l'option de sortie A (CDC §9.5, §9.6, §9.7, §9.9).

Pipeline normatif de ``sample_option_a`` (``SAMPLER_VERSION = 1``, indices ``[0, V)``) :

1. ``z = float64(logits) + logit_bias`` (biais envoyé à l'ouverture, ajoutés par id croissant) ;
2. pénalité de répétition (style HF) sur tout token présent dans l'historique :
   ``z = z / r`` si ``z > 0`` sinon ``z * r`` ;
3. ``z -= presence_penalty * (count > 0) + frequency_penalty * count`` (style OpenAI) ;
4. masque de tokens autorisés : ``z = -inf`` hors masque ;
5. ``temperature == 0`` : glouton, argmax avec égalités départagées par le plus petit id ;
6. sinon poids **entiers** ``w = W(z)`` (voir ci-dessous), puis, dans l'ordre canonique
   (``z`` décroissant, id croissant) : top-k (0 = inactif) ; top-p : on retire tout token dont
   la masse cumulée *avant* lui vérifie ``before >= ceil(top_p * total)`` (1.0 = inactif) ;
   min-p : on garde ``w >= ceil(min_p * max(w))`` (0 = inactif). ``top_p`` et ``min_p`` sont
   lus comme rationnels dyadiques exacts ; ``ceil`` est calculé en entiers ;
7. tirage par CDF inverse entière dans l'ordre canonique : ``m = prf_uint53(seed, session,
   token_index, 0)``, ``thr = floor(m * total / 2**53)``, token = premier ``i`` avec
   ``cdf_i > thr``.

Indépendance de plate-forme (normatif)
--------------------------------------
Seules des opérations IEEE-754 binary64 **exactement spécifiées** (``+ - * /``, comparaisons,
``floor``, mise à l'échelle par puissance de 2 ; arrondi au plus proche pair, sans contraction
FMA ni précision étendue) et de l'arithmétique entière interviennent. ``exp``/``log`` de la libm
ne sont jamais utilisés : la décision ne dépend donc que des octets des logits, des paramètres
et du tirage PRF, identique sur toute plate-forme IEEE-754.
Le dépassement progressif (sous-normaux) est obligatoire : un mode FTZ/DAZ actif (ex.
``torch.set_flush_denormal(True)``) est détecté et refusé (``E_NUMERIC_CLASS``), jamais
toléré en silence. Conversion des logits en float64 exacte, faite par numpy dans le fil appelant.

Poids ``W(z)`` en virgule fixe, avec ``zmax = max(z)`` et ``WB = 62 - bit_length(V)`` :

* ``t = ((z - zmax) / T) * LOG2E`` en binary64 (``LOG2E = 0x1.71547652b82fep+0``) ;
  si ``t <= -96`` (ou ``-inf``) le poids est 0 ;
* ``q = floor(t * 2**32)`` (entier ≤ 0), ``n = q >> 32`` (≤ 0), ``f = q & 0xFFFFFFFF`` ;
* mantisse ``M`` = 2**(f / 2**32) en virgule fixe 2**30, par 4 tables de 256 entrées
  (octets de ``f`` du poids fort au poids faible) : ``M = T0[f0]`` puis
  ``M = (M * Tj[fj]) >> 30`` pour j = 1..3 ; ``Tj[a] = floor(2**(30 + a / 2**(8(j+1))))``
  calculées en entiers par ``exp2_tables`` (série entière à 160 bits, publiée dans
  ``conformance/sampling/vectors.json``) ;
* ``w = M * 2**(n + WB - 30)`` tronqué (décalages entiers) ; ``w(zmax) = 2**WB`` et
  ``sum(w) < 2**62`` : cumuls exacts en int64.

Écart à la loi softmax exacte : par poids, erreur ≤ ~1e-8 en relatif plus une unité
(``2**-WB`` du max) ; écart en variation totale ≤ ~1e-8 + V * 2**-WB (< 2**-40 de troncature) :
indétectable statistiquement. Les décisions (top-p, min-p, CDF) portent sur ces entiers exacts.

Indices de tirage (``draw_index``) réservés : 0 = tirage principal ; 1 = test d'acceptation
spéculatif ; 2 = tirage résiduel après rejet spéculatif.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from typing import Sequence

import numpy as np
import torch

from .errors import EngineError, ErrorCode
from .prf import prf_uint53, prf_uniform

MAX_VOCAB = 1 << 20
MAX_HISTORY = 1 << 22
MAX_LOGIT_BIAS_ENTRIES = 1 << 16
MAX_TEMPERATURE = 100.0
LOGIT_BIAS_RANGE = 100.0
PENALTY_RANGE = 2.0
PROB_SUM_TOLERANCE = 1e-6

SAMPLER_VERSION = 1
LOG2E = float.fromhex("0x1.71547652b82fep+0")  # binary64 le plus proche de log2(e)
EXP_FLOOR = -96.0       # exposant base 2 sous lequel le poids est nul
EXP_FRAC_BITS = 32      # bits fractionnaires de l'exposant quantifié
TABLE_BITS = 30         # virgule fixe des tables de 2**x
_SERIES_BITS = 160      # précision interne de la génération des tables

DRAW_MAIN = 0
DRAW_SPEC_ACCEPT = 1
DRAW_SPEC_RESIDUAL = 2

EXACT = "exact"
APPROX = "approximate"
REFUSED = "refused"

# Matrice de support §9.6 (et §14.2) par option de sortie.
SUPPORT_MATRIX: dict[str, dict[str, str]] = {
    "A": {"sampling": EXACT, "penalties": EXACT, "logit_bias": EXACT, "mask": EXACT,
          "logprobs": REFUSED, "n": REFUSED},
    "B": {"sampling": APPROX, "penalties": EXACT, "logit_bias": EXACT, "mask": EXACT,
          "logprobs": EXACT, "n": REFUSED},
    "C": {"sampling": EXACT, "penalties": EXACT, "logit_bias": EXACT, "mask": EXACT,
          "logprobs": EXACT, "n": EXACT},
    "D": {"sampling": EXACT, "penalties": EXACT, "logit_bias": EXACT, "mask": EXACT,
          "logprobs": EXACT, "n": EXACT},
}


def _err(code: ErrorCode, msg: str) -> EngineError:
    return EngineError(code, msg)


@dataclass
class SamplingParams:
    """Paramètres d'échantillonnage transmis par le client (§2.6 point 1)."""

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    logit_bias: dict[int, float] = field(default_factory=dict)
    seed: int = 0
    # Masque : tenseur bool 1-D de taille V, ou bitmap bytes LSB d'abord (bit i = octet i//8, bit i%8)
    allowed_mask: torch.Tensor | bytes | None = None
    logprobs: bool = False
    top_logprobs: int = 0
    n: int = 1


def _is_num(v: object) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _is_int(v: object) -> bool:
    return not isinstance(v, bool) and isinstance(v, int)


def _check_values(p: SamplingParams) -> None:
    """Validation des types et plages (E_MALFORMED / E_LIMIT)."""
    if not isinstance(p, SamplingParams):
        raise _err(ErrorCode.E_MALFORMED, "params doit être un SamplingParams")
    if not _is_num(p.temperature) or not 0.0 <= p.temperature <= MAX_TEMPERATURE:
        raise _err(ErrorCode.E_MALFORMED, "temperature hors [0, 100]")
    if not _is_int(p.top_k) or not 0 <= p.top_k <= MAX_VOCAB:
        raise _err(ErrorCode.E_MALFORMED, "top_k invalide")
    if not _is_num(p.top_p) or not 0.0 < p.top_p <= 1.0:
        raise _err(ErrorCode.E_MALFORMED, "top_p hors ]0, 1]")
    if not _is_num(p.min_p) or not 0.0 <= p.min_p <= 1.0:
        raise _err(ErrorCode.E_MALFORMED, "min_p hors [0, 1]")
    if not _is_num(p.repetition_penalty) or not 0.0 < p.repetition_penalty <= 100.0:
        raise _err(ErrorCode.E_MALFORMED, "repetition_penalty hors ]0, 100]")
    for name in ("presence_penalty", "frequency_penalty"):
        v = getattr(p, name)
        if not _is_num(v) or abs(v) > PENALTY_RANGE:
            raise _err(ErrorCode.E_MALFORMED, f"{name} hors [-2, 2]")
    if not isinstance(p.logit_bias, dict):
        raise _err(ErrorCode.E_MALFORMED, "logit_bias doit être un dict")
    if len(p.logit_bias) > MAX_LOGIT_BIAS_ENTRIES:
        raise _err(ErrorCode.E_LIMIT, "logit_bias trop grand")
    for k, v in p.logit_bias.items():
        if not _is_int(k) or not 0 <= k < MAX_VOCAB:
            raise _err(ErrorCode.E_MALFORMED, "clé de logit_bias invalide")
        if not _is_num(v) or abs(v) > LOGIT_BIAS_RANGE:
            raise _err(ErrorCode.E_MALFORMED, "valeur de logit_bias hors [-100, 100]")
    if not _is_int(p.seed) or not 0 <= p.seed < (1 << 64):
        raise _err(ErrorCode.E_MALFORMED, "seed hors u64")
    m = p.allowed_mask
    if m is not None:
        if isinstance(m, torch.Tensor):
            if m.dtype != torch.bool or m.dim() != 1:
                raise _err(ErrorCode.E_MALFORMED, "allowed_mask: tenseur bool 1-D attendu")
            if m.numel() > MAX_VOCAB:
                raise _err(ErrorCode.E_LIMIT, "allowed_mask trop grand")
        elif isinstance(m, (bytes, bytearray)):
            if len(m) > (MAX_VOCAB + 7) // 8:
                raise _err(ErrorCode.E_LIMIT, "allowed_mask trop grand")
        else:
            raise _err(ErrorCode.E_MALFORMED, "allowed_mask: tenseur bool ou bytes attendu")
    if not isinstance(p.logprobs, bool):
        raise _err(ErrorCode.E_MALFORMED, "logprobs doit être un bool")
    if not _is_int(p.top_logprobs) or p.top_logprobs < 0:
        raise _err(ErrorCode.E_MALFORMED, "top_logprobs invalide")
    if not _is_int(p.n) or p.n < 1:
        raise _err(ErrorCode.E_MALFORMED, "n doit être ≥ 1")


def validate_params(params: SamplingParams, option: str, *, allow_approximate: bool = False) -> None:
    """Refuse explicitement tout paramètre non supporté par l'option (§9.6, §14.2).

    Un paramètre « approximatif » est refusé sauf ``allow_approximate=True`` (accord du client).
    """
    if option not in SUPPORT_MATRIX:
        raise _err(ErrorCode.E_UNSUPPORTED, f"option de sortie inconnue: {option!r}")
    _check_values(params)
    matrix = SUPPORT_MATRIX[option]
    used = {
        # Tout échantillonnage stochastique (T > 0) ; le glouton est exact pour toutes les options
        "sampling": params.temperature > 0,
        "penalties": params.repetition_penalty != 1.0 or params.presence_penalty != 0.0
        or params.frequency_penalty != 0.0,
        "logit_bias": bool(params.logit_bias),
        "mask": params.allowed_mask is not None,
        "logprobs": params.logprobs or params.top_logprobs > 0,
        "n": params.n > 1,
    }
    for feature, active in used.items():
        if not active:
            continue
        level = matrix[feature]
        if level == REFUSED:
            raise _err(ErrorCode.E_UNSUPPORTED, f"{feature} non supporté par l'option {option}")
        if level == APPROX and not allow_approximate:
            raise _err(ErrorCode.E_UNSUPPORTED,
                       f"{feature} seulement approximatif avec l'option {option}")


_MIN_NORMAL = 2.2250738585072014e-308  # 2**-1022
_PROBE = np.array([_MIN_NORMAL, 5e-324], dtype=np.float64)


def check_fp_environment() -> None:
    """Refuse un environnement non IEEE (FTZ/DAZ, ex. ``torch.set_flush_denormal(True)``).

    Les sous-normaux changeraient silencieusement poids, argmax et acceptation spéculative.
    """
    r = _PROBE * 0.5  # FTZ : 2**-1023 → 0 ; DAZ : entrée sous-normale lue comme 0
    if not (r[0] > 0.0 and _PROBE[1] * 2.0 > 0.0):
        raise _err(ErrorCode.E_NUMERIC_CLASS, "mode flottant FTZ/DAZ actif : échantillonnage refusé")


def _to_float64(t: torch.Tensor) -> np.ndarray:
    """Conversion exacte en float64 par numpy dans le fil appelant (pas de pool torch)."""
    t = t.detach().to(device="cpu").contiguous()
    if t.dtype == torch.bfloat16:
        bits = t.view(torch.int16).numpy().view(np.uint16).astype(np.uint32) << 16
        return bits.view(np.float32).astype(np.float64)
    if t.dtype in (torch.float16, torch.float32, torch.float64):
        return t.numpy().astype(np.float64)  # copie
    return t.to(torch.float64).numpy().copy()


def _check_logits(logits: object) -> np.ndarray:
    if not isinstance(logits, torch.Tensor):
        raise _err(ErrorCode.E_MALFORMED, "logits: torch.Tensor attendu")
    if logits.dim() != 1 or not logits.dtype.is_floating_point:
        raise _err(ErrorCode.E_MALFORMED, "logits: tenseur flottant 1-D attendu")
    if not 1 <= logits.numel() <= MAX_VOCAB:
        raise _err(ErrorCode.E_LIMIT, "taille de vocabulaire hors plafond")
    check_fp_environment()
    z = _to_float64(logits)
    if np.isnan(z).any() or np.isposinf(z).any():
        raise _err(ErrorCode.E_MALFORMED, "logits: NaN ou +inf")
    return z


def _check_history(history: Sequence[int] | torch.Tensor, vocab: int) -> np.ndarray:
    if isinstance(history, torch.Tensor):
        if (history.dim() != 1 or history.dtype.is_floating_point or history.dtype == torch.bool
                or torch.is_complex(history)):
            raise _err(ErrorCode.E_MALFORMED, "historique: tenseur entier 1-D attendu")
        n = history.numel()
    elif isinstance(history, (list, tuple)):
        n = len(history)
    else:
        raise _err(ErrorCode.E_MALFORMED, "historique: liste ou tenseur d'entiers attendu")
    if n > MAX_HISTORY:
        raise _err(ErrorCode.E_LIMIT, "historique trop long")
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if isinstance(history, torch.Tensor):
        h = history.detach().cpu().to(torch.int64).numpy()
    else:
        if not all(_is_int(t) for t in history):
            raise _err(ErrorCode.E_MALFORMED, "historique: entiers attendus")
        if min(history) < 0 or max(history) >= vocab:  # avant conversion (évite tout débordement)
            raise _err(ErrorCode.E_MALFORMED, "historique: id hors vocabulaire")
        h = np.asarray(history, dtype=np.int64)
    if h.min() < 0 or h.max() >= vocab:
        raise _err(ErrorCode.E_MALFORMED, "historique: id hors vocabulaire")
    return h


def _mask_array(mask: torch.Tensor | bytes, vocab: int) -> np.ndarray:
    if isinstance(mask, torch.Tensor):
        if mask.numel() != vocab:
            raise _err(ErrorCode.E_MALFORMED, "allowed_mask: taille ≠ vocabulaire")
        return mask.detach().cpu().numpy().astype(bool)
    if len(mask) != (vocab + 7) // 8:
        raise _err(ErrorCode.E_MALFORMED, "allowed_mask: bitmap de taille incorrecte")
    bits = np.unpackbits(np.frombuffer(bytes(mask), dtype=np.uint8), bitorder="little")
    if bits[vocab:].any():
        raise _err(ErrorCode.E_MALFORMED, "allowed_mask: bits de bourrage non nuls")
    return bits[:vocab].astype(bool)


def _adjusted_logits(logits: torch.Tensor, params: SamplingParams,
                     history: Sequence[int] | torch.Tensor) -> np.ndarray:
    """Étapes 1 à 4 du pipeline (biais, pénalités, masque)."""
    z = _check_logits(logits)
    vocab = z.shape[0]
    h = _check_history(history, vocab)
    if params.logit_bias:
        if max(params.logit_bias) >= vocab:
            raise _err(ErrorCode.E_MALFORMED, "logit_bias: id hors vocabulaire")
        for k in sorted(params.logit_bias):
            z[k] += float(params.logit_bias[k])
    if h.size:
        counts = np.bincount(h, minlength=vocab).astype(np.float64)
        seen = counts > 0
        r = float(params.repetition_penalty)
        if r != 1.0:
            with np.errstate(over="ignore"):  # +inf détecté et refusé plus bas
                z[seen] = np.where(z[seen] > 0, z[seen] / r, z[seen] * r)
        z -= float(params.presence_penalty) * seen + float(params.frequency_penalty) * counts
    if params.allowed_mask is not None:
        z[~_mask_array(params.allowed_mask, vocab)] = -np.inf
    if np.isnan(z).any() or np.isposinf(z).any():
        # Débordement (ex. pénalité < 1 sur un logit énorme) : refus explicite, pas de NaN silencieux
        raise _err(ErrorCode.E_MALFORMED, "logits ajustés: débordement numérique")
    if np.isneginf(z).all():
        raise _err(ErrorCode.E_MALFORMED, "aucun token autorisé")
    return z


def _order(values: np.ndarray) -> np.ndarray:
    """Ordre canonique : valeur décroissante, id croissant en cas d'égalité."""
    return np.lexsort((np.arange(values.shape[0]), -values))


def _greedy(z: np.ndarray) -> int:
    return int(np.flatnonzero(z == z.max())[0])


@lru_cache(maxsize=1)
def exp2_tables() -> tuple[tuple[int, ...], ...]:
    """Tables normatives ``Tj[a] = floor(2**(30 + a / 2**(8(j+1))))``, j = 0..3, a = 0..255.

    Calcul purement entier : ln 2 = somme 1/(k 2^k), puis série de Taylor de exp, à 160 bits.
    """
    P = _SERIES_BITS
    one = 1 << P
    ln2 = sum(one // (k << k) for k in range(1, P + 16))
    tables = []
    for j in range(4):
        shift = 8 * (j + 1)
        row = []
        for a in range(256):
            x = (a * ln2) >> shift
            term, acc, k = one, 0, 0
            while term:
                acc += term
                k += 1
                term = ((term * x) >> P) // k
            row.append(acc >> (P - TABLE_BITS))
        tables.append(tuple(row))
    return tuple(tables)


@lru_cache(maxsize=1)
def _np_tables() -> tuple[np.ndarray, ...]:
    return tuple(np.asarray(t, dtype=np.int64) for t in exp2_tables())


def weight_bits(vocab: int) -> int:
    """``WB = 62 - bit_length(V)`` : poids max ``2**WB``, somme < ``2**62``."""
    return 62 - int(vocab).bit_length()


def fixed_point_weights(z: np.ndarray, temperature: float) -> np.ndarray:
    """Poids entiers int64 ∝ exp(z / T), procédure normative indépendante de la plate-forme."""
    check_fp_environment()
    vocab = z.shape[0]
    wb = weight_bits(vocab)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        t = ((z - z.max()) / float(temperature)) * LOG2E
    alive = t > EXP_FLOOR  # False pour -inf
    q = np.floor(np.where(alive, t, 0.0) * float(1 << EXP_FRAC_BITS)).astype(np.int64)
    n = q >> EXP_FRAC_BITS
    f = q & ((1 << EXP_FRAC_BITS) - 1)
    t0, t1, t2, t3 = _np_tables()
    m = t0[f >> 24]
    m = (m * t1[(f >> 16) & 255]) >> TABLE_BITS
    m = (m * t2[(f >> 8) & 255]) >> TABLE_BITS
    m = (m * t3[f & 255]) >> TABLE_BITS
    rs = TABLE_BITS - wb - n  # décalage à droite (négatif = à gauche)
    w = (m << np.clip(-rs, 0, 62)) >> np.clip(rs, 0, 63)
    w[~alive] = 0
    return w


def _ceil_mul(x: float, n: int) -> int:
    """``ceil(x * n)`` exact (x binary64 vu comme rationnel dyadique)."""
    fr = Fraction(x) * n
    return -((-fr.numerator) // fr.denominator)


def _int_weights(z: np.ndarray, params: SamplingParams) -> tuple[np.ndarray, np.ndarray]:
    """Étapes 5 et 6 : poids entiers finaux et ordre canonique."""
    vocab = z.shape[0]
    order = _order(z)
    if params.temperature == 0:
        w = np.zeros(vocab, dtype=np.int64)
        w[_greedy(z)] = 1
        return w, order
    w = fixed_point_weights(z, params.temperature)
    if 0 < params.top_k < vocab:
        w[order[params.top_k:]] = 0
    if params.top_p < 1.0:
        sw = w[order]
        before = np.cumsum(sw) - sw  # masse cumulée avant chaque token
        drop = before >= _ceil_mul(params.top_p, int(sw.sum()))
        drop[0] = False
        w[order[drop]] = 0
    if params.min_p > 0.0:
        w[w < _ceil_mul(params.min_p, int(w.max()))] = 0
    return w, order


def _inverse_cdf_int(w: np.ndarray, order: np.ndarray, m53: int) -> int:
    """CDF inverse entière : premier token (ordre donné) avec ``cdf > floor(m * total / 2**53)``."""
    cdf = np.cumsum(w[order])
    thr = (m53 * int(cdf[-1])) >> 53
    return int(order[int(np.searchsorted(cdf, np.int64(thr), side="right"))])


def final_distribution(logits: torch.Tensor, params: SamplingParams,
                       history_token_ids: Sequence[int] | torch.Tensor = ()) -> torch.Tensor:
    """Distribution cible p (float64, ``w / sum(w)``) ; one-hot si temperature == 0."""
    validate_params(params, "A")
    w, _ = _int_weights(_adjusted_logits(logits, params, history_token_ids), params)
    return torch.from_numpy(w.astype(np.float64) / float(int(w.sum())))


def sample_option_a(logits: torch.Tensor, params: SamplingParams, session_id: bytes,
                    token_index: int, history_token_ids: Sequence[int] | torch.Tensor = ()) -> int:
    """Choisit le token de l'index ``token_index`` (déterministe, tirage PRF d'indice 0)."""
    validate_params(params, "A")
    z = _adjusted_logits(logits, params, history_token_ids)
    m = prf_uint53(params.seed, session_id, token_index, DRAW_MAIN)  # valide aussi session/index
    if params.temperature == 0:
        return _greedy(z)
    w, order = _int_weights(z, params)
    return _inverse_cdf_int(w, order, m)


def _check_probs(p_probs: object) -> np.ndarray:
    if not isinstance(p_probs, torch.Tensor):
        raise _err(ErrorCode.E_MALFORMED, "p_probs: torch.Tensor attendu")
    if p_probs.dim() != 1 or not p_probs.dtype.is_floating_point:
        raise _err(ErrorCode.E_MALFORMED, "p_probs: tenseur flottant 1-D attendu")
    if not 1 <= p_probs.numel() <= MAX_VOCAB:
        raise _err(ErrorCode.E_LIMIT, "taille de vocabulaire hors plafond")
    check_fp_environment()
    p = _to_float64(p_probs)
    if not np.isfinite(p).all() or (p < 0).any():
        raise _err(ErrorCode.E_MALFORMED, "p_probs: valeurs négatives ou non finies")
    total = math.fsum(p.tolist())  # somme correctement arrondie : indépendante de la plate-forme
    if abs(total - 1.0) > PROB_SUM_TOLERANCE:
        raise _err(ErrorCode.E_MALFORMED, "p_probs: somme ≠ 1")
    return p / total


def speculative_accept_point_draft(p_probs: torch.Tensor, draft_token: int, seed: int,
                                   session_id: bytes, token_index: int) -> tuple[bool, int]:
    """Vérification exacte d'un brouillon ponctuel (§9.9, brouillon sans modèle).

    Accepte ``x`` si ``u1 < p(x)`` (tirage d'indice 1, ``p`` normalisée par ``fsum``) ; sinon
    tire dans p privée de x (tirage d'indice 2) : poids entiers ``floor(p * 2**WB)``, ordre
    (poids décroissant, id croissant), CDF inverse entière. Retourne ``(accepté, token)``.
    """
    p = _check_probs(p_probs)
    if not _is_int(draft_token) or not 0 <= draft_token < p.shape[0]:
        raise _err(ErrorCode.E_MALFORMED, "draft_token hors vocabulaire")
    u1 = prf_uniform(seed, session_id, token_index, DRAW_SPEC_ACCEPT)
    if u1 < p[draft_token]:
        return True, draft_token
    w = np.floor(p * float(1 << weight_bits(p.shape[0]))).astype(np.int64)
    w[draft_token] = 0
    if not w.any():
        # Cas de mesure nulle (arrondi) : seul x a une masse
        return False, draft_token
    m2 = prf_uint53(seed, session_id, token_index, DRAW_SPEC_RESIDUAL)
    return False, _inverse_cdf_int(w, _order(w), m2)
