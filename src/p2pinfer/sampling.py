"""Échantillonneur de l'option de sortie A (CDC §9.5, §9.6, §9.9).

Pipeline normatif de ``sample_option_a`` (tout en float64, indices de vocabulaire ``[0, V)``) :

1. ``z = logits + logit_bias`` (biais envoyé à l'ouverture de session) ;
2. pénalité de répétition (style HF) sur tout token présent dans l'historique :
   ``z = z / r`` si ``z > 0`` sinon ``z * r`` ;
3. ``z -= presence_penalty * (count > 0) + frequency_penalty * count`` (style OpenAI) ;
4. masque de tokens autorisés : ``z = -inf`` hors masque ;
5. ``temperature == 0`` : glouton, argmax avec égalités départagées par le plus petit id ;
6. sinon ``p = softmax(z / T)``, calculé comme ``exp((z - max(z)) / T)`` normalisé, puis, dans l'ordre (prob décroissante, id croissant) :
   top-k (0 = inactif), renormalisation, top-p (plus petit préfixe de masse cumulée ≥ top_p,
   1.0 = inactif), min-p (garde ``p >= min_p * p_max``, 0 = inactif), renormalisation ;
7. tirage par CDF inverse dans ce même ordre avec ``u = prf_uniform(seed, session, token_index, 0)``.

Indices de tirage (``draw_index``) réservés : 0 = tirage principal ; 1 = test d'acceptation
spéculatif ; 2 = tirage résiduel après rejet spéculatif.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from .errors import EngineError, ErrorCode
from .prf import prf_uniform

MAX_VOCAB = 1 << 20
MAX_HISTORY = 1 << 22
MAX_LOGIT_BIAS_ENTRIES = 1 << 16
MAX_TEMPERATURE = 100.0
LOGIT_BIAS_RANGE = 100.0
PENALTY_RANGE = 2.0
PROB_SUM_TOLERANCE = 1e-6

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


def _check_logits(logits: object) -> np.ndarray:
    if not isinstance(logits, torch.Tensor):
        raise _err(ErrorCode.E_MALFORMED, "logits: torch.Tensor attendu")
    if logits.dim() != 1 or not logits.dtype.is_floating_point:
        raise _err(ErrorCode.E_MALFORMED, "logits: tenseur flottant 1-D attendu")
    if not 1 <= logits.numel() <= MAX_VOCAB:
        raise _err(ErrorCode.E_LIMIT, "taille de vocabulaire hors plafond")
    z = logits.detach().to(device="cpu", dtype=torch.float64).numpy().copy()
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


def _distribution(z: np.ndarray, params: SamplingParams) -> np.ndarray:
    """Étapes 5 et 6 : distribution finale (float64, somme 1) sur le vocabulaire."""
    vocab = z.shape[0]
    if params.temperature == 0:
        p = np.zeros(vocab, dtype=np.float64)
        p[_greedy(z)] = 1.0
        return p
    # Décalage avant division : s <= 0 et max(s) == 0, aucun débordement même pour T minuscule
    with np.errstate(over="ignore"):  # débordement vers -inf voulu (probabilité nulle)
        s = (z - z.max()) / float(params.temperature)
    p = np.exp(s)
    order = _order(z)
    if 0 < params.top_k < vocab:
        p[order[params.top_k:]] = 0.0
    p /= p.sum()
    if params.top_p < 1.0:
        sorted_p = p[order]
        before = np.cumsum(sorted_p) - sorted_p  # masse cumulée avant chaque token
        drop = before >= params.top_p
        drop[0] = False
        p[order[drop]] = 0.0
    if params.min_p > 0.0:
        p[p < params.min_p * p.max()] = 0.0
    return p / p.sum()


def _inverse_cdf(p: np.ndarray, u: float) -> int:
    """Tirage par CDF inverse dans l'ordre canonique (prob décroissante, id croissant)."""
    order = _order(p)
    sorted_p = p[order]
    cdf = np.cumsum(sorted_p)
    idx = int(np.searchsorted(cdf, u * cdf[-1], side="right"))
    last = int(np.flatnonzero(sorted_p > 0)[-1])
    return int(order[min(idx, last)])


def final_distribution(logits: torch.Tensor, params: SamplingParams,
                       history_token_ids: Sequence[int] | torch.Tensor = ()) -> torch.Tensor:
    """Distribution cible p (float64) après tout le pipeline ; one-hot si temperature == 0."""
    validate_params(params, "A")
    return torch.from_numpy(_distribution(_adjusted_logits(logits, params, history_token_ids), params))


def sample_option_a(logits: torch.Tensor, params: SamplingParams, session_id: bytes,
                    token_index: int, history_token_ids: Sequence[int] | torch.Tensor = ()) -> int:
    """Choisit le token de l'index ``token_index`` (déterministe, tirage PRF d'indice 0)."""
    validate_params(params, "A")
    z = _adjusted_logits(logits, params, history_token_ids)
    u = prf_uniform(params.seed, session_id, token_index, DRAW_MAIN)  # valide aussi session/index
    if params.temperature == 0:
        return _greedy(z)
    return _inverse_cdf(_distribution(z, params), u)


def _check_probs(p_probs: object) -> np.ndarray:
    if not isinstance(p_probs, torch.Tensor):
        raise _err(ErrorCode.E_MALFORMED, "p_probs: torch.Tensor attendu")
    if p_probs.dim() != 1 or not p_probs.dtype.is_floating_point:
        raise _err(ErrorCode.E_MALFORMED, "p_probs: tenseur flottant 1-D attendu")
    if not 1 <= p_probs.numel() <= MAX_VOCAB:
        raise _err(ErrorCode.E_LIMIT, "taille de vocabulaire hors plafond")
    p = p_probs.detach().to(device="cpu", dtype=torch.float64).numpy().copy()
    if not np.isfinite(p).all() or (p < 0).any():
        raise _err(ErrorCode.E_MALFORMED, "p_probs: valeurs négatives ou non finies")
    if abs(p.sum() - 1.0) > PROB_SUM_TOLERANCE:
        raise _err(ErrorCode.E_MALFORMED, "p_probs: somme ≠ 1")
    return p / p.sum()


def speculative_accept_point_draft(p_probs: torch.Tensor, draft_token: int, seed: int,
                                   session_id: bytes, token_index: int) -> tuple[bool, int]:
    """Vérification exacte d'un brouillon ponctuel (§9.9, brouillon sans modèle).

    Accepte ``x`` si ``u1 < p(x)`` (tirage d'indice 1) ; sinon tire dans p privé de x,
    renormalisée (tirage d'indice 2). Retourne ``(accepté, token)``. La loi du token est p.
    """
    p = _check_probs(p_probs)
    if not _is_int(draft_token) or not 0 <= draft_token < p.shape[0]:
        raise _err(ErrorCode.E_MALFORMED, "draft_token hors vocabulaire")
    u1 = prf_uniform(seed, session_id, token_index, DRAW_SPEC_ACCEPT)
    if u1 < p[draft_token]:
        return True, draft_token
    residual = p.copy()
    residual[draft_token] = 0.0
    if residual.sum() <= 0.0:
        # Cas de mesure nulle (arrondi) : seul x a une masse
        return False, draft_token
    u2 = prf_uniform(seed, session_id, token_index, DRAW_SPEC_RESIDUAL)
    return False, _inverse_cdf(residual / residual.sum(), u2)
