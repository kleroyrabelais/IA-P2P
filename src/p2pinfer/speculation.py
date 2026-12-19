"""T-079/T-091 — vérification locale de brouillons ponctuels, CDC §9.9."""

from dataclasses import dataclass

import torch

from .engine import Phase, TorchReferenceEngine
from .errors import EngineError, ErrorCode
from .sampling import (SamplingParams, final_distribution, sample_option_a,
                       speculative_accept_point_draft, validate_params)

MAX_DEPTH = 16
MAX_BRANCHES = 8


@dataclass(frozen=True)
class Step:
    tokens: tuple[int, ...]
    passes: int
    rejected_work: int
    peak_length: int
    switches: int

    @property
    def accepted(self) -> int:
        return len(self.tokens) - 1


def choose(logits, params, session, index, history, proposal=None):
    """Un tirage cible. En arbre, tirer une seule fois puis chercher parmi les enfants."""
    if proposal is None:
        return sample_option_a(logits, params, session, index, history)
    p = final_distribution(logits, params, history)
    return speculative_accept_point_draft(p, proposal, params.seed, session, index)[1]


def _truncate(stages, sid, position):
    failures = []
    for stage in stages:
        try:
            stage.kv_truncate(sid, position)
        except Exception as exc:
            failures.append(exc)
    if failures:
        raise EngineError(ErrorCode.E_INVALID_STATE, "troncature KV incomplète") from failures[0]


def verify(stages: tuple[TorchReferenceEngine, ...], session: bytes, history: tuple[int, ...],
           index: int, params: SamplingParams, draft: tuple[int, ...] = (), *,
           tree: tuple[tuple[int, ...], ...] = ()) -> Step:
    """KV = history[:-1], session moteur = session.hex(), index de génération suivant.

    Un arbre non vide remplace le brouillon linéaire. La dernière sortie reste en attente.
    L'appelant possède exclusivement les étages de cette session pendant le tour.
    """
    validate_params(params, "A")
    if (type(session) is not bytes or len(session) != 16 or type(index) is not int
            or not 0 <= index < 2**64 or type(history) is not tuple or not history
            or type(tree) is not tuple or type(draft) is not tuple or not stages
            or len(set(stages)) != len(stages)):
        raise EngineError(ErrorCode.E_MALFORMED, "session, historique ou plan invalide")
    if len(tree) > MAX_BRANCHES:
        raise EngineError(ErrorCode.E_LIMIT, "trop de branches")
    if any(type(path) is not tuple or not path for path in tree):
        raise EngineError(ErrorCode.E_MALFORMED, "branche invalide")
    paths = tree or (draft,)
    depth = max(map(len, paths))
    if max(depth, len(draft)) > MAX_DEPTH or index + depth >= 2**64:
        raise EngineError(ErrorCode.E_LIMIT, "profondeur ou compteur hors limite")
    if any(not isinstance(s, TorchReferenceEngine) or s.partition is None for s in stages):
        raise EngineError(ErrorCode.E_INVALID_STATE, "étage indisponible")
    config = stages[0].partition.config
    cursor = 0
    for i, stage in enumerate(stages):
        part = stage.partition
        spec = part.spec
        if (part.config != config or spec.start != cursor or spec.has_embedding != (i == 0)
                or spec.has_head != (i == len(stages) - 1)):
            raise EngineError(ErrorCode.E_MANIFEST_MISMATCH, "chaîne de partitions incompatible")
        cursor = spec.end
    if len(history) + depth > config.max_context:
        raise EngineError(ErrorCode.E_NO_CAPACITY, "contexte insuffisant")
    for path in (history, draft, *tree):
        if any(type(x) is not int or not 0 <= x < config.vocab_size for x in path):
            raise EngineError(ErrorCode.E_MALFORMED, "identifiant hors vocabulaire")
    if len(set(paths)) != len(paths):
        raise EngineError(ErrorCode.E_MALFORMED, "branche dupliquée")

    sid = session.hex()
    start = len(history) - 1
    emitted = []
    passes = rejected = switches = touched = 0
    peak = start
    try:
        while True:
            # Explorer le chemin le plus long du sous-arbre encore compatible.
            path = max(paths, key=len)
            offset = len(emitted)
            pos = start + offset
            pending = emitted[-1] if offset else history[-1]
            block = (pending,) + path[offset:]
            phase = Phase.SPECULATIVE if len(block) > 1 else Phase.DECODE
            packet = {"token_ids": torch.tensor(block, dtype=torch.int64, device="cpu")}
            for i, stage in enumerate(stages):
                packet = stage.forward(sid, packet, pos, phase)
                touched = max(touched, i + 1)
            passes += 1
            peak = max(peak, pos + len(block))
            for j, row in enumerate(packet["logits"], offset):
                candidate = path[j] if j < len(path) else None
                token = choose(row, params, session, index + j, history + tuple(emitted),
                               None if tree else candidate)
                emitted.append(token)
                if token == candidate:
                    continue
                # La ligne j prédit la sortie j. Son entrée reste acquise.
                if candidate is not None:
                    rejected += len(path) - j
                    _truncate(stages, sid, start + len(emitted))
                paths = tuple(p for p in paths if p[:j + 1] == tuple(emitted))
                if not paths:
                    return Step(tuple(emitted), passes, rejected, peak, switches)
                switches += 1
                break
    except BaseException:
        # Ne pas raccourcir un étage qui a refusé la position initiale.
        _truncate(stages[:touched], sid, start)
        raise


@dataclass(frozen=True)
class Trial:
    depth: int
    alpha: float
    draft_ms: float
    verify_ms: float
    rtt_ms: float
    distribution_ok: bool

    def speedup(self, base_ms: float) -> float:
        expected = sum(self.alpha ** i for i in range(self.depth + 1))
        return expected * base_ms / (self.draft_ms + self.verify_ms + self.rtt_ms)


def select_depth(trials: list[Trial], base_ms: float) -> int:
    """Profil linéaire. base_ms inclut le réseau, verify_ms inclut le contrôle."""
    import math

    best, depth = 1.1, 0
    for t in trials:
        if (type(t.depth) is not int or not 1 <= t.depth <= MAX_DEPTH
                or not 0 <= t.alpha <= 1 or type(t.distribution_ok) is not bool
                or not all(math.isfinite(x) and x >= 0 for x in
                           (base_ms, t.draft_ms, t.verify_ms, t.rtt_ms))
                or min(base_ms, t.verify_ms) <= 0):
            raise EngineError(ErrorCode.E_MALFORMED, "mesure invalide")
        gain = t.speedup(base_ms)
        if t.distribution_ok and gain >= best:
            best, depth = gain, t.depth
    return depth
