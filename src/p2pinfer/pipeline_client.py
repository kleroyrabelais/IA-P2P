"""Client du pipeline local (CDC §16.5 critères 1, 3, 4, 7, 8 ; profil 0 ; option A du §9.5).

Le client possède l'historique de tokens et la machine à états de session (§8.7) : chaque token
est réclamé puis confirmé dans le ``TokenLedger`` ; après une panne, la session passe en FAILED
mais ``export_state`` rend l'historique confirmé (contigu, sans doublon).

Le client envoie SESSION_OPEN et le PREFILL du prompt successivement, puis attend
SESSION_ACK de toute la chaîne avant de confirmer le premier token. Viennent ensuite
``N - 1`` pas DECODE. Le client reçoit directement les ids du prompt.
Convention d'aléa : le token généré d'indice ``i`` (0 = premier) utilise
``prf_uniform(seed, session_id, i, 0)`` ; les pénalités portent sur prompt + tokens générés.

Métriques (§16.5 critère 7) : TTFT, ITL p50/p95, tokens/s, octets émis par saut et surcoût par saut
(aller-retour mesuré moins le temps passé en aval, d'après ``HOP_STATS``).
"""

from __future__ import annotations

import os
import time
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from p2pinfer.engine import Phase as EnginePhase
from p2pinfer.engine import TorchReferenceEngine
from p2pinfer.errors import ErrorCode, P2PError, ProtocolError
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict
from p2pinfer.protocol import (
    Frame, MessageType, Negotiated, Phase, PrivacyProfile, SamplingState, TokenMask, CreditWindow,
    tensor_from_array, tensor_to_numpy,
)
from p2pinfer.sampling import SamplingParams, sample_option_a, validate_params
from p2pinfer.session import Session, SessionState
from p2pinfer.worker import (
    HOP_STATS, HOP_STATS_COLS, LOOPBACK, MAX_HOPS, PROMPT_HISTORY, SAMPLED_TOKEN, TOKEN_IDS, Link,
    handshake_initiator, local_fingerprint, make_hello, mask_bytes, numeric_class, penalties_active,
    session_open_from_params,
)

LAST_STAGE_OWNER = "last-stage"
MAX_NEW_TOKENS = 1 << 16
DEFAULT_TIMEOUT_S = 30.0


def _err(code: ErrorCode, msg: str) -> ProtocolError:
    return ProtocolError(code, msg)


@dataclass(frozen=True)
class PipelineConfig:
    """Paramètres du lien client -> premier étage."""

    model: ModelConfig
    manifest_sha256: str
    numeric_class: str
    port: int
    host: str = LOOPBACK
    timeout_s: float = DEFAULT_TIMEOUT_S
    initial_credit: int = 4
    privacy: PrivacyProfile = PrivacyProfile.LOCAL  # profil 0 : tout reste sur la machine

    @classmethod
    def for_local_model(cls, cfg: ModelConfig, seed: int, port: int, threads: int = 1,
                        **kw: Any) -> "PipelineConfig":
        """Empreinte et classe numérique attendues d'après la graine des poids."""
        return cls(cfg, local_fingerprint(cfg, seed), numeric_class(cfg, threads), port, **kw)


def _percentile(xs: Sequence[float], q: float) -> Optional[float]:
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q)) if xs else None


@dataclass
class GenerationMetrics:
    """Mesures d'une génération (aucun contenu de token)."""

    prompt_tokens: int = 0
    generated_tokens: int = 0
    ttft_s: Optional[float] = None
    itl_s: list[float] = field(default_factory=list)
    total_s: float = 0.0
    bytes_sent_per_hop: list[int] = field(default_factory=list)
    bytes_received: int = 0
    overhead_s_per_hop: list[list[float]] = field(default_factory=list)
    compute_s_per_stage: list[list[float]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        decode_time = sum(self.itl_s)
        return {
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "ttft_s": self.ttft_s,
            "itl_p50_s": _percentile(self.itl_s, 50),
            "itl_p95_s": _percentile(self.itl_s, 95),
            "decode_tokens_per_s": (len(self.itl_s) / decode_time) if decode_time > 0 else None,
            "total_s": self.total_s,
            "bytes_sent_per_hop": list(self.bytes_sent_per_hop),
            "bytes_received": self.bytes_received,
            "overhead_p50_s_per_hop": [_percentile(h, 50) for h in self.overhead_s_per_hop],
            "overhead_p95_s_per_hop": [_percentile(h, 95) for h in self.overhead_s_per_hop],
            "compute_p50_s_per_stage": [_percentile(c, 50) for c in self.compute_s_per_stage],
        }


@dataclass
class GenerationResult:
    tokens: list[int]
    cancelled: bool
    metrics: GenerationMetrics
    state: dict[str, Any]


class PipelineClient:
    """Client synchrone : un lien vers l'étage 0, un pas en vol, fenêtre de crédits respectée."""

    def __init__(self, config: PipelineConfig) -> None:
        if not isinstance(config, PipelineConfig):
            raise _err(ErrorCode.E_MALFORMED, "PipelineConfig attendu")
        config.model.validate()
        if not (isinstance(config.timeout_s, (int, float)) and 0 < config.timeout_s <= 3600):
            raise _err(ErrorCode.E_MALFORMED, "timeout_s hors ]0, 3600]")
        self.config = config
        self.hello = make_hello(config.model, config.manifest_sha256, config.numeric_class,
                                config.initial_credit)
        self.link: Optional[Link] = None
        self.negotiated: Optional[Negotiated] = None
        self._credit: Optional[CreditWindow] = None
        self._op = 0
        self._previous_session_op = 0
        self._done_ops: set[int] = set()
        self._session: Optional[Session] = None
        self._cancel_requested = False

    # -- lien --------------------------------------------------------------------------------

    def connect(self) -> Negotiated:
        """Ouvre le lien et vérifie HELLO (manifeste, classe numérique, version, §7.6)."""
        if self.link is not None:
            raise _err(ErrorCode.E_INVALID_STATE, "déjà connecté")
        link = Link.connect(self.config.host, self.config.port, self.config.timeout_s)
        link.settimeout(self.config.timeout_s)
        try:
            neg = handshake_initiator(link, self.hello)
        except P2PError:
            link.close()
            raise
        self.link, self.negotiated = link, neg
        self._credit = CreditWindow(neg.send_credit)
        self._op = 0
        return neg

    def close(self) -> None:
        if self.link is not None:
            self.link.close()
            self.link = None

    def __enter__(self) -> "PipelineClient":
        self.connect()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @property
    def session(self) -> Optional[Session]:
        return self._session

    def export_state(self) -> dict[str, Any]:
        """Historique confirmé et état de la dernière session (disponible même en FAILED)."""
        if self._session is None:
            raise _err(ErrorCode.E_INVALID_STATE, "aucune session")
        return self._session.export_state()

    def request_cancel(self) -> None:
        """Demande l'arrêt après le token en cours (utilisable depuis ``on_token``)."""
        self._cancel_requested = True

    # -- réception ---------------------------------------------------------------------------

    def _next_op(self) -> int:
        self._op += 1
        return self._op

    def _recv_control(self) -> Optional[Frame]:
        """Traite les crédits du lien et écarte les réponses tardives des sessions précédentes."""
        assert self.link is not None and self._credit is not None
        f = self.link.recv()
        if f.message_type is MessageType.CREDIT:
            self._credit.grant(f.control.credits)
            return None
        if f.message_type is MessageType.ERROR:
            if 0 < f.control.ref_operation_id <= self._previous_session_op:
                return None
            raise f.control.to_exception()
        if (f.message_type in (MessageType.SESSION_ACK, MessageType.ACTIVATION)
                and 0 < f.operation_id <= self._previous_session_op):
            return None
        return f

    def _send_open(self, sid: bytes, op: int, params: SamplingParams, max_context: int) -> None:
        assert self.link is not None
        body = session_open_from_params(params, max_context, self.config.numeric_class,
                                        self.config.manifest_sha256, privacy=self.config.privacy)
        self.link.send(Frame(MessageType.SESSION_OPEN, sid, op, control=body))

    def _await_session_ack(self, sid: bytes, op: int, max_context: int) -> None:
        """Attend le SESSION_ACK de toute la chaîne avant de traiter le premier token."""
        while True:
            f = self._recv_control()
            if f is None:
                continue
            if f.message_type is not MessageType.SESSION_ACK or f.operation_id != op or f.session_id != sid:
                raise _err(ErrorCode.E_MALFORMED, "SESSION_ACK attendu")
            if f.control.max_context != max_context:
                raise _err(ErrorCode.E_MALFORMED, "SESSION_ACK : contexte différent de la demande")
            return

    def _pump(self, sid: bytes, expect_op: Optional[int], token_index: int) -> Optional[tuple[int, np.ndarray]]:
        """Traite une trame entrante ; renvoie (token, stats) si c'est la réponse attendue."""
        f = self._recv_control()
        if f is None:
            return None
        mt = f.message_type
        if mt is not MessageType.ACTIVATION:
            raise _err(ErrorCode.E_MALFORMED, f"{mt.name} inattendu")
        if f.operation_id in self._done_ops:
            return None  # réponse dupliquée : déjà confirmée, ignorée
        if f.operation_id != expect_op or f.session_id != sid or f.index != token_index:
            raise _err(ErrorCode.E_MALFORMED, "réponse hors séquence")
        tm = {t.name_id: t for t in f.tensors}
        if set(tm) != {SAMPLED_TOKEN, HOP_STATS}:
            raise _err(ErrorCode.E_MALFORMED, "réponse : tenseurs inattendus")
        tok = tensor_to_numpy(tm[SAMPLED_TOKEN])
        stats = tensor_to_numpy(tm[HOP_STATS])
        if tok.dtype.kind != "i" or tok.shape != (1,) or not 0 <= int(tok[0]) < self.config.model.vocab_size:
            raise _err(ErrorCode.E_MALFORMED, "token renvoyé invalide")
        if (stats.dtype.kind != "i" or stats.ndim != 2 or stats.shape[1] != HOP_STATS_COLS
                or not 1 <= stats.shape[0] <= MAX_HOPS or (stats < 0).any()):
            raise _err(ErrorCode.E_MALFORMED, "HOP_STATS invalide")
        return int(tok[0]), stats[::-1].copy()  # ordre des étages : premier -> dernier

    def _acquire_credit(self, sid: bytes, token_index: int) -> None:
        assert self._credit is not None
        while not self._credit.try_consume(1):
            self._pump(sid, None, token_index)

    def _send_cancel(self, sid: bytes) -> None:
        if self.link is None or self.link.closed:
            return
        try:
            self.link.send(Frame(MessageType.CANCEL, session_id=sid, operation_id=self._next_op()))
        except P2PError:
            pass

    # -- génération --------------------------------------------------------------------------

    def _validate_request(self, prompt: Any, n: Any, params: Any, sid: Any) -> list[int]:
        cfg = self.config.model
        if not isinstance(prompt, (list, tuple)) or not 1 <= len(prompt) <= cfg.max_context:
            raise _err(ErrorCode.E_MALFORMED, "prompt : liste d'ids non vide attendue")
        if not all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < cfg.vocab_size for t in prompt):
            raise _err(ErrorCode.E_MALFORMED, "prompt : id hors vocabulaire")
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_NEW_TOKENS:
            raise _err(ErrorCode.E_MALFORMED, "max_new_tokens invalide")
        if len(prompt) + n - 1 > cfg.max_context:
            raise _err(ErrorCode.E_LIMIT, "prompt + génération au-delà du contexte du modèle")
        validate_params(params, "A")
        if not isinstance(sid, bytes) or len(sid) != 16:
            raise _err(ErrorCode.E_MALFORMED, "session_id : 16 octets attendus")
        return list(prompt)

    def generate(self, prompt_ids: Sequence[int], max_new_tokens: int, params: SamplingParams, *,
                 session_id: Optional[bytes] = None,
                 on_token: Optional[Callable[[int, int], None]] = None) -> GenerationResult:
        """PREFILL puis DECODE jusqu'à ``max_new_tokens`` ; lève ``P2PError`` en cas de panne."""
        with closing(self.iter_tokens(prompt_ids, max_new_tokens, params, session_id=session_id)) as stream:
            index = 0
            while True:
                try:
                    token = next(stream)
                except StopIteration as end:
                    return end.value
                if on_token is not None:
                    on_token(index, token)
                index += 1

    def iter_tokens(self, prompt_ids, max_new_tokens, params, *, session_id=None):
        """Produit chaque token confirmé. Fermer l'itérateur annule la session active."""
        if self.link is None:
            raise _err(ErrorCode.E_INVALID_STATE, "non connecté")
        sid = os.urandom(16) if session_id is None else session_id
        prompt = self._validate_request(prompt_ids, max_new_tokens, params, sid)
        cfg = self.config.model
        P, N = len(prompt), max_new_tokens
        now = time.monotonic
        summary = {"option": "A", "temperature": float(params.temperature), "top_k": params.top_k,
                   "top_p": float(params.top_p), "min_p": float(params.min_p),
                   "repetition_penalty": float(params.repetition_penalty),
                   "presence_penalty": float(params.presence_penalty),
                   "frequency_penalty": float(params.frequency_penalty),
                   "prompt_tokens": P, "max_new_tokens": N}
        s = Session(sid.hex(), now(), summary, params.seed, max_tokens=max(N, 1))
        self._session = s
        self._cancel_requested = False
        self._previous_session_op = self._op
        self._done_ops.clear()
        s.transition(SessionState.ADMITTING, "admit", now())
        max_context = P + N - 1
        open_op = self._next_op()
        open_sent = False
        n_hops = 0
        m = GenerationMetrics(prompt_tokens=P)
        recv0 = self.link.bytes_received
        t_start = time.perf_counter()
        t_prev: Optional[float] = None
        tokens: list[int] = []
        try:
            mask = None
            if params.allowed_mask is not None:
                mask = TokenMask(cfg.vocab_size, mask_bytes(params.allowed_mask, cfg.vocab_size))
            for i in range(N):
                if i == 0:
                    inputs, pos, phase = prompt, 0, Phase.PREFILL
                else:
                    inputs, pos, phase = [tokens[-1]], P + i - 1, Phase.DECODE
                op = self._next_op()
                tensors = [tensor_from_array(TOKEN_IDS, torch.tensor(inputs, dtype=torch.int64))]
                if i == 0 and penalties_active(params):
                    tensors.append(tensor_from_array(PROMPT_HISTORY, torch.tensor(prompt, dtype=torch.int64)))
                frame = Frame(MessageType.ACTIVATION, sid, op, i, pos, phase, tuple(tensors),
                              SamplingState(params.seed, i, 0), mask)
                self._acquire_credit(sid, i)
                try:
                    if i == 0:
                        self._send_open(sid, open_op, params, max_context)
                        open_sent = True
                    t_send = time.perf_counter()
                    sent = self.link.send(frame)
                except P2PError:
                    # Après un échec d'encodage, le pair dispose encore du crédit.
                    if not self.link.closed:
                        assert self._credit is not None
                        self._credit.grant(1)
                    raise
                if i == 0:
                    self._await_session_ack(sid, open_op, max_context)
                    s.transition(SessionState.LOADING, "session_ack", now())
                    s.transition(SessionState.READY, "link_ready", now())
                    s.transition(SessionState.PREFILL, "prefill", now())
                s.claim_token(i, LAST_STAGE_OWNER, str(op))
                reply = None
                while reply is None:
                    reply = self._pump(sid, op, i)
                t_recv = time.perf_counter()
                tok, stats = reply
                s.confirm_token(i, tok, str(op))
                self._done_ops.add(op)
                tokens.append(tok)
                self._record(m, i, sent, stats, t_send, t_recv, t_start, t_prev)
                n_hops = stats.shape[0]
                t_prev = t_recv
                s.transition(SessionState.DECODE, "first_token" if i == 0 else "token", now())
                yield tok
                if self._cancel_requested:
                    break
        except GeneratorExit:
            self._send_cancel(sid)
            s.cancel("client_cancel", now())
            s.transition(SessionState.CLOSED, "released", now())
            raise
        except P2PError as e:
            m.total_s = time.perf_counter() - t_start
            if s.state is SessionState.ADMITTING:
                s.transition(SessionState.REJECTED, e.code.value.lower(), now())
            elif not s.is_terminal:
                s.fail(e.code.value.lower(), now())
            if open_sent:
                self._send_cancel(sid)  # libère le KV des étages encore joignables
            raise
        cancelled = self._cancel_requested and len(tokens) < N
        self._send_cancel(sid)
        if cancelled:
            s.cancel("client_cancel", now())
        else:
            s.transition(SessionState.DRAINING, "completed", now())
        s.transition(SessionState.CLOSED, "released", now())
        m.generated_tokens = len(tokens)
        m.total_s = time.perf_counter() - t_start
        m.bytes_received = self.link.bytes_received - recv0
        assert n_hops >= 1
        return GenerationResult(tokens, cancelled, m, s.export_state())

    @staticmethod
    def _record(m: GenerationMetrics, i: int, sent: int, stats: np.ndarray, t_send: float,
                t_recv: float, t_start: float, t_prev: Optional[float]) -> None:
        k = stats.shape[0]
        if not m.bytes_sent_per_hop:
            m.bytes_sent_per_hop = [0] * k
            m.overhead_s_per_hop = [[] for _ in range(k)]
            m.compute_s_per_stage = [[] for _ in range(k)]
        elif len(m.bytes_sent_per_hop) != k:
            raise _err(ErrorCode.E_MALFORMED, "nombre d'étages variable en cours de session")
        if i == 0:
            m.ttft_s = t_recv - t_start
        elif t_prev is not None:
            m.itl_s.append(t_recv - t_prev)
        compute, down_rtt, bytes_out = (stats[:, c].astype(np.int64) for c in range(3))
        rtt_ns = (t_recv - t_send) * 1e9
        for h in range(k):
            m.bytes_sent_per_hop[h] += sent if h == 0 else int(bytes_out[h - 1])
            upstream_rtt = rtt_ns if h == 0 else float(down_rtt[h - 1])
            m.overhead_s_per_hop[h].append(max(0.0, upstream_rtt - float(compute[h] + down_rtt[h])) / 1e9)
            m.compute_s_per_stage[h].append(float(compute[h]) / 1e9)


# ---------------------------------------------------------------------------
# Référence monolithique (même graine, mêmes conventions)
# ---------------------------------------------------------------------------


def reference_generate(cfg: ModelConfig, seed: int, prompt_ids: Sequence[int], max_new_tokens: int,
                       params: SamplingParams, session_id: bytes, threads: int = 1) -> list[int]:
    """Génération en processus sur une partition unique ``[0, L)`` (test de coupure, §9.7)."""
    prev_threads = torch.get_num_threads()
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    try:
        eng = TorchReferenceEngine()
        eng.load_partition(cfg, PartitionSpec(0, cfg.n_layers, True, True), init_state_dict(cfg, seed))
        prompt = list(prompt_ids)
        P, N = len(prompt), max_new_tokens
        eng.kv_reserve("ref", P + N - 1)
        p = params
        if p.allowed_mask is not None:
            p = SamplingParams(**{**p.__dict__, "allowed_mask": mask_bytes(p.allowed_mask, cfg.vocab_size)})
        out: list[int] = []
        for i in range(N):
            if i == 0:
                x, pos, ph = prompt, 0, EnginePhase.PREFILL
            else:
                x, pos, ph = [out[-1]], P + i - 1, EnginePhase.DECODE
            logits = eng.forward("ref", {"token_ids": torch.tensor(x, dtype=torch.int64)}, pos, ph)["logits"][-1]
            hist = prompt + out if penalties_active(p) else ()
            out.append(sample_option_a(logits, p, session_id, i, hist))
        eng.kv_release("ref")
        return out
    finally:
        torch.set_num_threads(prev_threads)
        torch.use_deterministic_algorithms(prev_det)


__all__ = ["PipelineConfig", "PipelineClient", "GenerationMetrics", "GenerationResult",
           "reference_generate"]
