"""Worker d'étage du pipeline local (CDC §16.5, profil 0 du §1.6, option de sortie A du §9.5).

Un worker porte une partition ``[start, end)`` du petit modèle de référence, écoute en TCP sur
127.0.0.1 uniquement, ouvre un lien vers l'étage suivant et relaie les réponses vers l'amont.

Vocabulaire filaire (au-dessus de ``p2pinfer.protocol``) :

* lien : l'initiateur envoie HELLO ; le répondeur vérifie (``negotiate``), ouvre son aval puis
  répond HELLO, ou ERROR (ex. ``E_MANIFEST_MISMATCH``) et ferme ;
* ACTIVATION aller (``phase`` PREFILL ou DECODE, ``index`` = position KV de départ,
  ``sequence_id`` = rang du pas dans la session, ``sampling`` obligatoire) ; tenseurs :
  ``TOKEN_IDS`` (étage 0) ou ``RESIDUAL`` ; au pas 0 seulement ``SESSION_PARAMS`` (obligatoire),
  ``LOGIT_BIAS`` et ``PROMPT_HISTORY`` (envoyé seulement si des pénalités sont actives) ;
* ACTIVATION retour (dernier étage) : ``SAMPLED_TOKEN`` I64[1] + ``HOP_STATS`` I64[k, 3]
  (une ligne par étage, du dernier au premier : calcul ns, aller-retour aval ns, octets aval) ;
* CREDIT : rendu à l'amont après traitement de chaque ACTIVATION (fenêtre par saut, §7.5) ;
* CANCEL : annule le pas en cours, libère le KV de la session et se propage vers l'aval ;
* ERROR : code structuré, ``ref_operation_id`` = opération fautive (0 = lien).

Les ``operation_id`` déjà vus sur un lien sont ignorés (idempotence) : un doublon n'avance
jamais le KV. Aucun token ni activation n'est journalisé.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch

from p2pinfer.engine import BATCH_POLICY, ENGINE_NAME, ENGINE_VERSION, Phase as EnginePhase
from p2pinfer.engine import TorchReferenceEngine, tensor_sha256
from p2pinfer.errors import ErrorCode, P2PError, ProtocolError
from p2pinfer.manifest import manifest_fingerprint
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict
from p2pinfer.protocol import (
    DEFAULT_LIMITS, NONE_ONLY, PROTOCOL_VERSION, Compression, Credit, DType, ErrorMessage, Frame,
    Hello, Limits, MessageType, Negotiated, OperationDeduper, Phase, SamplingState, TokenMask,
    CreditWindow, negotiate, read_frame, encode_frame, tensor_from_array, tensor_to_numpy,
    tensor_to_torch,
)
from p2pinfer.sampling import MAX_LOGIT_BIAS_ENTRIES, SamplingParams, sample_option_a, validate_params

LOOPBACK = "127.0.0.1"

# Identifiants de tenseurs du paquet de frontière.
TOKEN_IDS = 1
RESIDUAL = 2
SAMPLED_TOKEN = 3
PROMPT_HISTORY = 4
SESSION_PARAMS = 5
LOGIT_BIAS = 6
HOP_STATS = 7

SESSION_PARAMS_LEN = 8
HOP_STATS_COLS = 3
MAX_HOPS = 16
HANDSHAKE_TIMEOUT_S = 10.0
DEFAULT_CREDIT = 4
_ERR_MSG_MAX = 200

_BOUNDARY_DTYPE = {"float32": DType.F32, "bfloat16": DType.BF16}


# ---------------------------------------------------------------------------
# Manifeste local, classe numérique, HELLO
# ---------------------------------------------------------------------------


def local_manifest(cfg: ModelConfig, seed: int) -> dict:
    """Manifeste de développement du modèle minuscule : configuration + empreinte des poids."""
    cfg.validate()
    return _manifest_for(cfg, seed, init_state_dict(cfg, seed))


def _manifest_for(cfg: ModelConfig, seed: int, weights: dict[str, torch.Tensor]) -> dict:
    return {
        "kind": "p2pinfer-local-dev",
        "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "weights_seed": int(seed),
        "weights_sha256": tensor_sha256(weights),
    }


def local_fingerprint(cfg: ModelConfig, seed: int) -> str:
    return manifest_fingerprint(local_manifest(cfg, seed))


def numeric_class(cfg: ModelConfig, threads: int) -> str:
    """Classe numérique attendue d'un worker (même format que ``engine.numerical_class``)."""
    return (f"{ENGINE_NAME}-{ENGINE_VERSION}/cpu/{cfg.dtype}/torch-{torch.__version__}/"
            f"threads-{threads}/det-1/{BATCH_POLICY}")


def boundary_dtype(cfg: ModelConfig) -> DType:
    return _BOUNDARY_DTYPE[cfg.dtype]


def make_hello(cfg: ModelConfig, fingerprint: str, ncls: str, credit: int) -> Hello:
    bdt = boundary_dtype(cfg)
    dtypes = (bdt, DType.I64) if bdt is not DType.I64 else (bdt,)
    return Hello(PROTOCOL_VERSION, PROTOCOL_VERSION, dtypes, (Compression.NONE,), cfg.max_context,
                 ncls, fingerprint, bdt, credit)


# ---------------------------------------------------------------------------
# Encodage des paramètres de session
# ---------------------------------------------------------------------------


def _f2i(x: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(x)))[0]


def _i2f(i: int) -> float:
    return struct.unpack("<d", struct.pack("<q", int(i)))[0]


def penalties_active(p: SamplingParams) -> bool:
    return p.repetition_penalty != 1.0 or p.presence_penalty != 0.0 or p.frequency_penalty != 0.0


def encode_session_params(p: SamplingParams, max_context: int) -> torch.Tensor:
    """Vecteur I64 exact (bits float64) : température, top_k, top_p, min_p, pénalités, contexte."""
    return torch.tensor([_f2i(p.temperature), int(p.top_k), _f2i(p.top_p), _f2i(p.min_p),
                         _f2i(p.repetition_penalty), _f2i(p.presence_penalty),
                         _f2i(p.frequency_penalty), int(max_context)], dtype=torch.int64)


def encode_logit_bias(bias: dict[int, float]) -> torch.Tensor:
    rows = [[int(k), _f2i(bias[k])] for k in sorted(bias)]
    return torch.tensor(rows, dtype=torch.int64)


def _malformed(msg: str) -> ProtocolError:
    return ProtocolError(ErrorCode.E_MALFORMED, msg)


def decode_session_params(vec: Any, bias: Any, vocab: int) -> tuple[SamplingParams, int]:
    """Décode et valide (types, plages) ; refuse toute valeur non finie ou hors bornes."""
    if vec.dtype.kind != "i" or vec.shape != (SESSION_PARAMS_LEN,):
        raise _malformed("SESSION_PARAMS doit être I64[8]")
    v = [int(x) for x in vec]
    logit_bias: dict[int, float] = {}
    if bias is not None:
        if bias.dtype.kind != "i" or bias.ndim != 2 or bias.shape[1] != 2:
            raise _malformed("LOGIT_BIAS doit être I64[n, 2]")
        if bias.shape[0] > min(MAX_LOGIT_BIAS_ENTRIES, vocab):
            raise ProtocolError(ErrorCode.E_LIMIT, "LOGIT_BIAS trop grand")
        for tid, bits in bias.tolist():
            if not 0 <= tid < vocab or tid in logit_bias:
                raise _malformed("LOGIT_BIAS : id hors vocabulaire ou dupliqué")
            logit_bias[tid] = _i2f(bits)
    p = SamplingParams(temperature=_i2f(v[0]), top_k=v[1], top_p=_i2f(v[2]), min_p=_i2f(v[3]),
                       repetition_penalty=_i2f(v[4]), presence_penalty=_i2f(v[5]),
                       frequency_penalty=_i2f(v[6]), logit_bias=logit_bias)
    validate_params(p, "A")  # lève EngineError explicite si invalide
    return p, v[7]


def mask_bytes(mask: Any, vocab: int) -> bytes:
    """Masque de tokens (tenseur bool [V] ou bitmap LSB d'abord) -> bitmap."""
    if isinstance(mask, torch.Tensor):
        if mask.dtype != torch.bool or mask.dim() != 1 or mask.numel() != vocab:
            raise _malformed("allowed_mask : tenseur bool [V] attendu")
        return TokenMask.from_allowed(vocab, torch.nonzero(mask).flatten().tolist()).bits
    if isinstance(mask, (bytes, bytearray)) and len(mask) == (vocab + 7) // 8:
        return bytes(mask)
    raise _malformed("allowed_mask : bitmap de taille incorrecte")


# ---------------------------------------------------------------------------
# Lien encadré
# ---------------------------------------------------------------------------


def check_loopback(host: str) -> str:
    """Profil 0 : seule l'interface de bouclage est autorisée (§16.5 critère 11)."""
    if host != LOOPBACK:
        raise ProtocolError(ErrorCode.E_UNSUPPORTED, f"adresse {host!r} refusée : {LOOPBACK} seulement")
    return host


def parse_hostport(s: str) -> tuple[str, int]:
    host, sep, port = s.rpartition(":")
    if not sep or not port.isdigit() or not 1 <= int(port) <= 65535:
        raise _malformed(f"adresse invalide: {s!r}")
    return check_loopback(host), int(port)


class Link:
    """Socket TCP + trames : envoi sérialisé par verrou, lecture bornée par ``Limits``."""

    def __init__(self, sock: socket.socket, limits: Limits = DEFAULT_LIMITS) -> None:
        self.sock = sock
        self.limits = limits
        self._send_lock = threading.Lock()
        self.bytes_sent = 0
        self.bytes_received = 0
        self.closed = False

    @classmethod
    def connect(cls, host: str, port: int, timeout: float, limits: Limits = DEFAULT_LIMITS) -> "Link":
        check_loopback(host)
        try:
            sock = socket.create_connection((host, port), timeout=timeout)
        except OSError as e:
            raise ProtocolError(ErrorCode.E_INTERNAL, f"connexion impossible: {type(e).__name__}") from None
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return cls(sock, limits)

    def settimeout(self, t: Optional[float]) -> None:
        self.sock.settimeout(t)

    def send(self, frame: Frame) -> int:
        data = encode_frame(frame, self.limits, NONE_ONLY)
        self.send_raw(data)
        return len(data)

    def send_raw(self, data: bytes) -> None:
        with self._send_lock:
            try:
                self.sock.sendall(data)
            except OSError as e:
                self.closed = True
                raise ProtocolError(ErrorCode.E_INTERNAL, f"lien perdu: {type(e).__name__}") from None
            self.bytes_sent += len(data)

    def _recv_exact(self, n: int) -> bytes:
        parts, got = [], 0
        while got < n:
            try:
                chunk = self.sock.recv(min(n - got, 1 << 20))
            except socket.timeout:
                raise ProtocolError(ErrorCode.E_INTERNAL, "délai de lecture dépassé") from None
            except OSError as e:
                self.closed = True
                raise ProtocolError(ErrorCode.E_INTERNAL, f"lien perdu: {type(e).__name__}") from None
            if not chunk:
                self.closed = True
                raise ProtocolError(ErrorCode.E_INTERNAL, "lien fermé par le pair")
            parts.append(chunk)
            got += len(chunk)
        self.bytes_received += n
        return b"".join(parts)

    def recv(self) -> Frame:
        return read_frame(self._recv_exact, self.limits, NONE_ONLY)

    def send_error(self, err: P2PError, ref_op: int = 0) -> None:
        msg = str(err)[:_ERR_MSG_MAX]
        try:
            self.send(Frame(MessageType.ERROR, control=ErrorMessage(err.code, ref_op, msg)))
        except P2PError:
            pass  # lien déjà perdu : rien d'autre à faire

    def close(self, linger: float = 0.0) -> None:
        """Ferme le lien ; ``linger`` > 0 : fermeture douce (l'ERROR déjà émise n'est pas
        détruite par un RST dû à des octets entrants non lus)."""
        self.closed = True
        try:
            if linger > 0:
                self.sock.shutdown(socket.SHUT_WR)
                self.sock.settimeout(linger)
                drained, deadline = 0, time.monotonic() + linger
                while drained < (1 << 20) and time.monotonic() < deadline:
                    chunk = self.sock.recv(65536)
                    if not chunk:
                        break
                    drained += len(chunk)
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


def handshake_initiator(link: Link, local: Hello) -> Negotiated:
    """Envoie HELLO, attend HELLO (ou ERROR, levée telle quelle)."""
    link.send(Frame(MessageType.HELLO, control=local))
    reply = link.recv()
    if reply.message_type is MessageType.ERROR:
        raise reply.control.to_exception()
    if reply.message_type is not MessageType.HELLO:
        raise _malformed("HELLO attendu")
    return negotiate(local, reply.control, link.limits)


def handshake_responder(link: Link, local: Hello,
                        prepare: Optional[Callable[[], None]] = None) -> Negotiated:
    """Reçoit HELLO, vérifie, prépare l'aval, répond HELLO ; toute erreur est renvoyée en ERROR."""
    try:
        first = link.recv()
        if first.message_type is not MessageType.HELLO:
            raise _malformed("HELLO attendu en ouverture de lien")
        neg = negotiate(local, first.control, link.limits)
        if prepare is not None:
            prepare()
    except P2PError as e:
        link.send_error(e)
        raise
    link.send(Frame(MessageType.HELLO, control=local))
    return neg


# ---------------------------------------------------------------------------
# Fenêtre de crédits bloquante
# ---------------------------------------------------------------------------


class BlockingCredit:
    """``CreditWindow`` avec attente bornée (producteur côté émetteur)."""

    def __init__(self, initial: int) -> None:
        self.window = CreditWindow(initial)
        self._cond = threading.Condition()
        self.dead = False

    def acquire(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self.window.try_consume(1):
                left = deadline - time.monotonic()
                if self.dead:
                    raise ProtocolError(ErrorCode.E_INTERNAL, "saut aval perdu")
                if left <= 0:
                    raise ProtocolError(ErrorCode.E_BACKPRESSURE, "pas de crédit aval")
                self._cond.wait(left)

    def grant(self, n: int) -> None:
        with self._cond:
            self.window.grant(n)
            self._cond.notify_all()

    def kill(self) -> None:
        with self._cond:
            self.dead = True
            self._cond.notify_all()


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


@dataclass
class _StageSession:
    key: str
    params: SamplingParams
    max_context: int
    next_seq: int = 0
    history: list[int] = field(default_factory=list)


@dataclass
class _OpStat:
    compute_ns: int
    sent_at: float
    bytes_out: int


def _tensor_map(frame: Frame) -> dict[int, Any]:
    return {t.name_id: t for t in frame.tensors}


class StageWorker:
    """Serveur d'étage : une partition, un moteur, un lien aval par lien amont."""

    def __init__(self, cfg: ModelConfig, seed: int, start: int, end: int, *,
                 next_hop: Optional[tuple[str, int]] = None, credit: int = DEFAULT_CREDIT,
                 threads: int = 1, timeout_s: float = 30.0, limits: Limits = DEFAULT_LIMITS) -> None:
        cfg.validate()
        spec = PartitionSpec(start, end, has_embedding=start == 0, has_head=end == cfg.n_layers)
        spec.validate(cfg)
        if spec.has_head and next_hop is not None:
            raise ProtocolError(ErrorCode.E_MALFORMED, "le dernier étage n'a pas d'aval")
        if not spec.has_head and next_hop is None:
            raise ProtocolError(ErrorCode.E_MALFORMED, "étage intermédiaire sans aval")
        if not isinstance(credit, int) or not 1 <= credit <= 1024:
            raise ProtocolError(ErrorCode.E_LIMIT, "crédit initial hors [1, 1024]")
        if next_hop is not None:
            check_loopback(next_hop[0])
        self.cfg, self.spec, self.next_hop = cfg, spec, next_hop
        self.credit, self.timeout_s, self.limits = credit, timeout_s, limits
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        weights = init_state_dict(cfg, seed)
        self.fingerprint = manifest_fingerprint(_manifest_for(cfg, seed, weights))
        self.engine = TorchReferenceEngine()
        self.engine.load_partition(cfg, spec, weights)
        del weights
        self.numeric_class = numeric_class(cfg, threads)
        if self.engine.numerical_class() != self.numeric_class:
            raise ProtocolError(ErrorCode.E_NUMERIC_CLASS, "classe numérique inattendue")
        self.hello = make_hello(cfg, self.fingerprint, self.numeric_class, credit)
        self._server: Optional[socket.socket] = None
        self._conn_seq = 0
        self._lock = threading.Lock()

    @property
    def is_last(self) -> bool:
        return self.spec.has_head

    def bind(self, host: str = LOOPBACK, port: int = 0) -> tuple[str, int]:
        check_loopback(host)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind((host, port))
        srv.listen(16)
        self._server = srv
        return srv.getsockname()[:2]

    def serve_forever(self) -> None:
        assert self._server is not None
        while True:
            try:
                sock, _ = self._server.accept()
            except OSError:
                return
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._lock:
                self._conn_seq += 1
                cid = self._conn_seq
            threading.Thread(target=self._run_conn, args=(sock, cid), daemon=True).start()

    def _run_conn(self, sock: socket.socket, cid: int) -> None:
        _Connection(self, Link(sock, self.limits), cid).run()


class _Connection:
    """Un lien amont : lecteur, fil de calcul, lien aval et lecteur aval."""

    def __init__(self, w: StageWorker, up: Link, cid: int) -> None:
        self.w, self.up, self.cid = w, up, cid
        self.down: Optional[Link] = None
        self.down_credit: Optional[BlockingCredit] = None
        self.recv_window = CreditWindow(w.credit)
        self.dedup = OperationDeduper()
        self.sessions: dict[bytes, _StageSession] = {}
        self.cancelling: set[bytes] = set()
        self.ops: dict[int, _OpStat] = {}
        self.lock = threading.Lock()
        self.q: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self.closing = False

    # -- cycle de vie ------------------------------------------------------------------------

    def run(self) -> None:
        self.up.settimeout(HANDSHAKE_TIMEOUT_S)
        try:
            handshake_responder(self.up, self.w.hello, self._open_downstream)
        except P2PError:
            self.up.close(linger=1.0)
            return
        self.up.settimeout(None)
        compute = threading.Thread(target=self._compute_loop, daemon=True)
        compute.start()
        if self.down is not None:
            threading.Thread(target=self._downstream_loop, daemon=True).start()
        try:
            self._reader_loop()
        finally:
            self.q.put(("stop", None))
            compute.join(timeout=self.w.timeout_s)
            self._shutdown()

    def _open_downstream(self) -> None:
        if self.w.next_hop is None:
            return
        host, port = self.w.next_hop
        link = Link.connect(host, port, HANDSHAKE_TIMEOUT_S, self.w.limits)
        try:
            neg = handshake_initiator(link, self.w.hello)
        except P2PError:
            link.close()
            raise
        link.settimeout(None)
        self.down = link
        self.down_credit = BlockingCredit(neg.send_credit)

    def _shutdown(self) -> None:
        self.closing = True
        if self.down_credit is not None:
            self.down_credit.kill()
        for link in (self.down, self.up):
            if link is not None:
                link.close()
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        for s in sessions:
            self._release(s)

    # -- lecture amont -----------------------------------------------------------------------

    def _reader_loop(self) -> None:
        while not self.closing:
            try:
                f = self.up.recv()
            except P2PError as e:
                if not self.up.closed:
                    self.up.send_error(e)  # trame invalide : refus explicite puis fermeture
                    self.up.close(linger=1.0)
                return
            mt = f.message_type
            if mt is MessageType.ACTIVATION:
                if not self.recv_window.try_consume(1):
                    self.up.send_error(ProtocolError(ErrorCode.E_BACKPRESSURE, "fenêtre de crédits dépassée"),
                                       f.operation_id)
                    continue
                self.q.put(("act", f))
            elif mt is MessageType.CANCEL:
                sid = f.session_id
                with self.lock:
                    self.cancelling.add(sid)
                    s = self.sessions.get(sid)
                if s is not None:
                    try:
                        self.w.engine.cancel(s.key)  # interrompt un forward en cours
                    except P2PError:
                        pass
                self.q.put(("cancel", f))
            elif mt is MessageType.HEARTBEAT:
                continue
            else:
                self.up.send_error(_malformed(f"{mt.name} inattendu sur le lien amont"), f.operation_id)
                return

    # -- calcul ------------------------------------------------------------------------------

    def _compute_loop(self) -> None:
        while True:
            kind, f = self.q.get()
            if kind == "stop":
                return
            if kind == "cancel":
                self._do_cancel(f)
                continue
            try:
                self._process(f)
            except P2PError as e:
                if e.code is not ErrorCode.E_CANCELLED:
                    self._fail_session(f.session_id)
                    self.up.send_error(e, f.operation_id)
            finally:
                self._return_credit()

    def _return_credit(self) -> None:
        try:
            self.recv_window.grant(1)  # comptabilité avant l'envoi : pas de course avec l'amont
            self.up.send(Frame(MessageType.CREDIT, control=Credit(1)))
        except P2PError:
            pass

    def _release(self, s: _StageSession) -> None:
        try:
            self.w.engine.kv_release(s.key)
        except P2PError:
            pass

    def _fail_session(self, sid: bytes) -> None:
        with self.lock:
            s = self.sessions.pop(sid, None)
        if s is not None:
            self._release(s)

    def _do_cancel(self, f: Frame) -> None:
        self._fail_session(f.session_id)
        if self.down is not None:
            try:
                self.down.send(Frame(MessageType.CANCEL, session_id=f.session_id, operation_id=f.operation_id))
            except P2PError:
                pass
        with self.lock:
            self.cancelling.discard(f.session_id)

    def _open_session(self, f: Frame, tm: dict[int, Any]) -> _StageSession:
        if f.phase is not Phase.PREFILL or f.sequence_id != 0 or f.index != 0:
            raise ProtocolError(ErrorCode.E_INVALID_STATE, "session inconnue : PREFILL au pas 0 attendu")
        if SESSION_PARAMS not in tm:
            raise _malformed("SESSION_PARAMS manquant à l'ouverture")
        bias = tm.get(LOGIT_BIAS)
        params, max_ctx = decode_session_params(
            tensor_to_numpy(tm[SESSION_PARAMS]), None if bias is None else tensor_to_numpy(bias),
            self.w.cfg.vocab_size)
        s = _StageSession(f"c{self.cid}-{f.session_id.hex()}", params, max_ctx)
        if PROMPT_HISTORY in tm:
            h = tensor_to_numpy(tm[PROMPT_HISTORY])
            if h.dtype.kind != "i" or h.ndim != 1 or h.min() < 0 or h.max() >= self.w.cfg.vocab_size:
                raise _malformed("PROMPT_HISTORY invalide")
            s.history = [int(x) for x in h]
        self.w.engine.kv_reserve(s.key, max_ctx)  # vérifie la capacité avant d'allouer
        with self.lock:
            self.sessions[f.session_id] = s
        return s

    def _check_tensors(self, f: Frame, tm: dict[int, Any]) -> None:
        main = TOKEN_IDS if self.w.spec.has_embedding else RESIDUAL
        allowed = {main} | ({SESSION_PARAMS, LOGIT_BIAS, PROMPT_HISTORY} if f.sequence_id == 0 else set())
        if main not in tm or not set(tm) <= allowed:
            raise _malformed("tenseurs de frontière inattendus pour cet étage")
        if f.sampling is None:
            raise _malformed("sampling_state obligatoire")
        if f.phase not in (Phase.PREFILL, Phase.DECODE):
            raise ProtocolError(ErrorCode.E_UNSUPPORTED, f"phase {f.phase.name} non supportée")

    def _process(self, f: Frame) -> None:
        sid = f.session_id
        with self.lock:
            cancelled = sid in self.cancelling
            s = self.sessions.get(sid)
        if cancelled:
            return  # session en cours d'annulation : trame abandonnée
        if not self.dedup.register(f.operation_id):
            return  # doublon : jamais réappliqué au KV
        tm = _tensor_map(f)
        self._check_tensors(f, tm)
        if s is None:
            s = self._open_session(f, tm)
        elif f.sequence_id != s.next_seq:
            raise ProtocolError(ErrorCode.E_INVALID_STATE, f"sequence_id {f.sequence_id} != {s.next_seq}")
        elif f.phase is not Phase.DECODE:
            raise ProtocolError(ErrorCode.E_INVALID_STATE, "DECODE attendu après le pas 0")
        main = TOKEN_IDS if self.w.spec.has_embedding else RESIDUAL
        x = tensor_to_torch(tm[main])
        name = "token_ids" if main == TOKEN_IDS else "residual_stream"
        phase = EnginePhase.PREFILL if f.phase is Phase.PREFILL else EnginePhase.DECODE
        t0 = time.perf_counter_ns()
        out = self.w.engine.forward(s.key, {name: x}, f.index, phase)
        s.next_seq += 1
        if self.w.is_last:
            self._reply(f, s, out["logits"][-1], time.perf_counter_ns() - t0)
        else:
            self._forward(f, tm, out["residual_stream"], time.perf_counter_ns() - t0)

    def _forward(self, f: Frame, tm: dict[int, Any], residual: torch.Tensor, compute_ns: int) -> None:
        tensors = [tensor_from_array(RESIDUAL, residual, self.w.limits)]
        tensors += [tm[k] for k in (SESSION_PARAMS, LOGIT_BIAS, PROMPT_HISTORY) if k in tm]
        out = Frame(MessageType.ACTIVATION, f.session_id, f.operation_id, f.sequence_id, f.index, f.phase,
                    tuple(tensors), f.sampling, f.token_mask)
        data = encode_frame(out, self.w.limits, NONE_ONLY)
        assert self.down is not None and self.down_credit is not None
        self.down_credit.acquire(self.w.timeout_s)
        with self.lock:
            self.ops[f.operation_id] = _OpStat(compute_ns, time.perf_counter(), len(data))
        self.down.send_raw(data)

    def _reply(self, f: Frame, s: _StageSession, logits: torch.Tensor, fwd_ns: int) -> None:
        st: SamplingState = f.sampling
        if st.draw_index != 0:
            raise _malformed("draw_index doit valoir 0 (option A)")
        p = s.params
        params = SamplingParams(p.temperature, p.top_k, p.top_p, p.min_p, p.repetition_penalty,
                                p.presence_penalty, p.frequency_penalty, p.logit_bias, st.seed)
        if f.token_mask is not None:
            if f.token_mask.n_bits != self.w.cfg.vocab_size:
                raise _malformed("token_mask : taille différente du vocabulaire")
            params.allowed_mask = f.token_mask.bits
        t0 = time.perf_counter_ns()
        hist = s.history if penalties_active(params) else ()
        tok = sample_option_a(logits, params, f.session_id, st.token_index, hist)
        s.history.append(tok)
        compute_ns = fwd_ns + time.perf_counter_ns() - t0
        stats = torch.tensor([[compute_ns, 0, 0]], dtype=torch.int64)
        self.up.send(Frame(MessageType.ACTIVATION, f.session_id, f.operation_id, f.sequence_id,
                           st.token_index, f.phase,
                           (tensor_from_array(SAMPLED_TOKEN, torch.tensor([tok], dtype=torch.int64)),
                            tensor_from_array(HOP_STATS, stats))))

    # -- lecture aval ------------------------------------------------------------------------

    def _downstream_loop(self) -> None:
        assert self.down is not None and self.down_credit is not None
        while True:
            try:
                f = self.down.recv()
            except P2PError:
                if not self.closing:
                    self.down_credit.kill()
                    self.up.send_error(ProtocolError(ErrorCode.E_INTERNAL, "saut aval perdu"))
                    self.closing = True
                    self.up.close()  # débloque le lecteur amont
                return
            mt = f.message_type
            try:
                if mt is MessageType.CREDIT:
                    self.down_credit.grant(f.control.credits)
                elif mt is MessageType.ERROR:
                    with self.lock:
                        self.ops.pop(f.control.ref_operation_id, None)
                    self.up.send(f)
                elif mt is MessageType.ACTIVATION:
                    self.up.send(self._relay_reply(f))
                else:
                    raise _malformed(f"{mt.name} inattendu sur le lien aval")
            except P2PError as e:
                if self.closing:
                    return
                self.up.send_error(e, f.operation_id)

    def _relay_reply(self, f: Frame) -> Frame:
        """Ajoute la ligne de statistiques de cet étage à la réponse du dernier étage."""
        tm = _tensor_map(f)
        if set(tm) != {SAMPLED_TOKEN, HOP_STATS}:
            raise _malformed("réponse aval invalide")
        stats = tensor_to_numpy(tm[HOP_STATS])
        if stats.dtype.kind != "i" or stats.ndim != 2 or stats.shape[1] != HOP_STATS_COLS \
                or not 1 <= stats.shape[0] < MAX_HOPS:
            raise _malformed("HOP_STATS invalide")
        with self.lock:
            op = self.ops.pop(f.operation_id, None)
        if op is None:
            raise _malformed("réponse pour une opération inconnue")
        rtt = int((time.perf_counter() - op.sent_at) * 1e9)
        row = torch.tensor([[op.compute_ns, rtt, op.bytes_out]], dtype=torch.int64)
        merged = torch.cat([torch.from_numpy(stats), row])
        return Frame(MessageType.ACTIVATION, f.session_id, f.operation_id, f.sequence_id, f.index, f.phase,
                     (tm[SAMPLED_TOKEN], tensor_from_array(HOP_STATS, merged)))


# ---------------------------------------------------------------------------
# Lancement en sous-processus
# ---------------------------------------------------------------------------


@dataclass
class WorkerProcess:
    proc: subprocess.Popen
    host: str
    port: int

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for s in (self.proc.stdin, self.proc.stdout):
            if s is not None:
                s.close()


def launch_worker(seed: int, start: int, end: int, *, n_layers: Optional[int] = None,
                  next_hop: Optional[tuple[str, int]] = None, credit: int = DEFAULT_CREDIT,
                  threads: int = 1, host: str = LOOPBACK, timeout_s: float = 60.0,
                  extra_args: Sequence[str] = ()) -> WorkerProcess:
    """Démarre ``python -m p2pinfer.worker`` et attend la ligne ``ready`` (port éphémère)."""
    args = [sys.executable, "-m", "p2pinfer.worker", "--seed", str(seed), "--start", str(start),
            "--end", str(end), "--credit", str(credit), "--threads", str(threads), "--host", host,
            "--port", "0", *extra_args]
    if n_layers is not None:
        args += ["--n-layers", str(n_layers)]
    if next_hop is not None:
        args += ["--next", f"{next_hop[0]}:{next_hop[1]}"]
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    box: list[bytes] = []
    t = threading.Thread(target=lambda: box.append(proc.stdout.readline()), daemon=True)
    t.start()
    t.join(timeout_s)
    wp = WorkerProcess(proc, host, 0)
    if not box or not box[0]:
        wp.stop()
        raise ProtocolError(ErrorCode.E_INTERNAL, "worker non prêt dans le délai")
    try:
        msg = json.loads(box[0])
    except ValueError:
        wp.stop()
        raise ProtocolError(ErrorCode.E_INTERNAL, "ligne de démarrage illisible") from None
    if msg.get("event") != "ready":
        wp.stop()
        code = msg.get("code", "E_INTERNAL")
        raise P2PError(ErrorCode(code) if code in ErrorCode.__members__ else ErrorCode.E_INTERNAL,
                       f"worker refusé: {msg.get('message', '')}")
    wp.host, wp.port = msg["host"], int(msg["port"])
    return wp


def _watch_stdin() -> None:
    """Le parent ferme stdin (ou meurt) : le worker s'arrête, pas de processus orphelin."""
    try:
        while sys.stdin.buffer.read(1024):
            pass
    finally:
        os._exit(0)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Worker d'étage du pipeline local (profil 0)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--n-layers", type=int, default=ModelConfig().n_layers)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--next", default=None)
    ap.add_argument("--host", default=LOOPBACK)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--credit", type=int, default=DEFAULT_CREDIT)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--no-stdin-watch", action="store_true")
    a = ap.parse_args(argv)

    def emit(obj: dict) -> None:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

    try:
        check_loopback(a.host)
        if not 0 <= a.port <= 65535 or not 1 <= a.threads <= 256:
            raise _malformed("port ou threads hors bornes")
        cfg = ModelConfig(n_layers=a.n_layers, dtype=a.dtype)
        nxt = parse_hostport(a.next) if a.next else None
        w = StageWorker(cfg, a.seed, a.start, a.end, next_hop=nxt, credit=a.credit, threads=a.threads)
        host, port = w.bind(a.host, a.port)
    except P2PError as e:
        emit({"event": "error", "code": e.code.value, "message": str(e)[:_ERR_MSG_MAX]})
        return 2
    except OSError as e:
        emit({"event": "error", "code": "E_INTERNAL", "message": type(e).__name__})
        return 2
    if not a.no_stdin_watch:
        threading.Thread(target=_watch_stdin, daemon=True).start()
    emit({"event": "ready", "host": host, "port": port, "partition": [a.start, a.end]})
    w.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
