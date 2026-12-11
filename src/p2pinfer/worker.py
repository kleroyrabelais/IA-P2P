"""Worker d'étage du pipeline local (CDC §16.5, profil 0 du §1.6, option de sortie A du §9.5).

Un worker porte une partition ``[start, end)`` du petit modèle de référence, écoute en TCP sur
127.0.0.1 uniquement, ouvre un lien vers l'étage suivant et relaie les réponses vers l'amont.

Vocabulaire filaire (au-dessus de ``p2pinfer.protocol``) :

* démarrage : le manifeste signé est vérifié (``verify_manifest``, clés de confiance) puis la
  racine Merkle des poids chargés (§6.4) AVANT tout chargement dans le moteur ; l'empreinte
  du manifeste est celle annoncée dans HELLO ;
* lien : l'initiateur envoie HELLO ; le répondeur vérifie (``negotiate``), ouvre son aval puis
  répond HELLO, ou ERROR (ex. ``E_MANIFEST_MISMATCH``) et ferme ; ensuite seuls les dtypes
  négociés sont acceptés au décodage (E_NUMERIC_CLASS) ;
* SESSION_OPEN : paramètres exacts de la session (§2.6, §9.6), vérifiés puis KV réservé ;
  relayé vers l'aval ; le dernier étage répond SESSION_ACK, relayé vers l'amont ;
* ACTIVATION aller (``phase`` PREFILL ou DECODE, ``index`` = position KV de départ,
  ``sequence_id`` = rang du pas dans la session, ``sampling`` obligatoire) ; tenseurs :
  ``TOKEN_IDS`` (étage 0) ou ``RESIDUAL`` ; au pas 0 seulement ``PROMPT_HISTORY`` (envoyé
  seulement si des pénalités sont actives) ;
* ACTIVATION retour (dernier étage) : ``SAMPLED_TOKEN`` I64[1] + ``HOP_STATS`` I64[k, 3]
  (une ligne par étage, du dernier au premier : calcul ns, aller-retour aval ns, octets aval) ;
* CREDIT : rendu à l'amont après traitement de chaque ACTIVATION (fenêtre par saut, §7.5) ;
* CANCEL : annule le pas en cours, libère le KV de la session et se propage vers l'aval ;
* ERROR : code structuré, ``ref_operation_id`` = opération fautive (0 = lien) ; un saut perdu
  donne ``E_PEER_LOST`` (récupérable, nouvelle sélection).

Plafonds à la réception (§7.5) : par trame (``Limits``), par session et par type de message
(``SessionBudget``, vérifié sur l'en-tête avant lecture du corps ; refus ``E_LIMIT``) ;
plafonds globaux du worker : liens amont simultanés et octets de KV (refus ``E_NO_CAPACITY``).

Les ``operation_id`` déjà vus sur un lien sont ignorés (idempotence) : un doublon n'avance
jamais le KV. Aucun token ni activation n'est journalisé.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch

from p2pinfer.admission import Lease, ResourceBudget
from p2pinfer.devmodel import check_architecture, dev_fingerprint, dev_manifest, dev_trusted_keys
from p2pinfer.devmodel import verify_partition_weights
from p2pinfer.engine import BATCH_POLICY, ENGINE_NAME, ENGINE_VERSION, Phase as EnginePhase
from p2pinfer.engine import TorchReferenceEngine
from p2pinfer.errors import ErrorCode, P2PError, ProtocolError
from p2pinfer.manifest import load_manifest, verify_manifest
from p2pinfer.memory import kv_bytes, kv_bytes_per_token
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict
from p2pinfer.protocol import (
    DEFAULT_LIMITS, HEADER_SIZE, NONE_ONLY, PROTOCOL_VERSION, Compression, Credit, DType, ErrorMessage,
    Frame, FrameHeader, Hello, Limits, MessageType, Negotiated, OperationDeduper, OutputOption, Phase,
    PrivacyProfile, SamplingState, SessionAck, SessionOpen, TokenMask, CreditWindow, negotiate,
    read_frame, encode_frame, tensor_from_array, tensor_to_numpy, tensor_to_torch,
)
from p2pinfer.sampling import SamplingParams, sample_option_a, validate_params

LOOPBACK = "127.0.0.1"

# Identifiants de tenseurs du paquet de frontière.
TOKEN_IDS = 1
RESIDUAL = 2
SAMPLED_TOKEN = 3
PROMPT_HISTORY = 4
# 5 et 6 : réservés (anciens SESSION_PARAMS / LOGIT_BIAS, remplacés par SESSION_OPEN)
HOP_STATS = 7

HOP_STATS_COLS = 3
MAX_HOPS = 16
HANDSHAKE_TIMEOUT_S = 10.0
DEFAULT_CREDIT = 4
MAX_SESSIONS_PER_LINK = 64
MAX_CONNECTIONS = 64  # liens amont simultanés par worker (plafond global)
DEFAULT_KV_BUDGET_BYTES = 1 << 30  # KV global du worker, tous liens confondus
_ERR_MSG_MAX = 200
_DISCARD_CHUNK = 1 << 16

_BOUNDARY_DTYPE = {"float32": DType.F32, "bfloat16": DType.BF16}


# ---------------------------------------------------------------------------
# Manifeste local, classe numérique, HELLO
# ---------------------------------------------------------------------------


def local_manifest(cfg: ModelConfig, seed: int) -> dict:
    """Manifeste signé (clé de développement) du modèle minuscule, voir ``p2pinfer.devmodel``."""
    return dev_manifest(cfg, seed)


def local_fingerprint(cfg: ModelConfig, seed: int) -> str:
    return dev_fingerprint(cfg, seed)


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


def penalties_active(p: SamplingParams) -> bool:
    return p.repetition_penalty != 1.0 or p.presence_penalty != 0.0 or p.frequency_penalty != 0.0


def _malformed(msg: str) -> ProtocolError:
    return ProtocolError(ErrorCode.E_MALFORMED, msg)


def session_open_from_params(p: SamplingParams, max_context: int, numeric_class: str, manifest_sha256: str,
                             *, option: OutputOption = OutputOption.A,
                             privacy: PrivacyProfile = PrivacyProfile.LOCAL) -> SessionOpen:
    """Corps SESSION_OPEN depuis des paramètres client (valeurs flottantes transmises bit à bit)."""
    bias = tuple((int(k), float(p.logit_bias[k])) for k in sorted(p.logit_bias))
    return SessionOpen(int(max_context), option, float(p.temperature), int(p.top_k), float(p.top_p),
                       float(p.min_p), float(p.repetition_penalty), float(p.presence_penalty),
                       float(p.frequency_penalty), int(p.seed), privacy, numeric_class, manifest_sha256, bias)


def params_from_session_open(c: SessionOpen, vocab: int) -> SamplingParams:
    """Paramètres validés (plages, ids de biais dans le vocabulaire) ; lève une erreur explicite."""
    if any(tid >= vocab for tid, _ in c.logit_bias):
        raise _malformed("logit_bias : id hors vocabulaire")
    p = SamplingParams(temperature=c.temperature, top_k=c.top_k, top_p=c.top_p, min_p=c.min_p,
                       repetition_penalty=c.repetition_penalty, presence_penalty=c.presence_penalty,
                       frequency_penalty=c.frequency_penalty, logit_bias=dict(c.logit_bias), seed=c.seed)
    validate_params(p, OutputOption(c.output_option).name)
    return p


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


def _lost(msg: str) -> ProtocolError:
    return ProtocolError(ErrorCode.E_PEER_LOST, msg)


class FrameRefused(ProtocolError):
    """Trame refusée sur son en-tête (plafond de session) ; le corps est consommé, le flux reste aligné."""

    def __init__(self, code: ErrorCode, message: str, header: FrameHeader) -> None:
        super().__init__(code, message)
        self.header = header


class Link:
    """Socket TCP + trames : envoi sérialisé par verrou, lecture bornée par ``Limits``.

    ``allowed_dtypes`` (fixé après le handshake) : dtypes négociés, tout autre est refusé au décodage.
    """

    def __init__(self, sock: socket.socket, limits: Limits = DEFAULT_LIMITS) -> None:
        self.sock = sock
        self.limits = limits
        self._send_lock = threading.Lock()
        self.bytes_sent = 0
        self.bytes_received = 0
        self.closed = False
        self.allowed_dtypes: Optional[frozenset] = None

    @classmethod
    def connect(cls, host: str, port: int, timeout: float, limits: Limits = DEFAULT_LIMITS) -> "Link":
        check_loopback(host)
        try:
            sock = socket.create_connection((host, port), timeout=timeout)
        except OSError as e:
            raise _lost(f"connexion impossible: {type(e).__name__}") from None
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
                raise _lost(f"lien perdu: {type(e).__name__}") from None
            self.bytes_sent += len(data)

    def _recv_exact(self, n: int) -> bytes:
        parts, got = [], 0
        while got < n:
            try:
                chunk = self.sock.recv(min(n - got, 1 << 20))
            except socket.timeout:
                raise _lost("délai de lecture dépassé") from None
            except OSError as e:
                self.closed = True
                raise _lost(f"lien perdu: {type(e).__name__}") from None
            if not chunk:
                self.closed = True
                raise _lost("lien fermé par le pair")
            parts.append(chunk)
            got += len(chunk)
        self.bytes_received += n
        return b"".join(parts)

    def _discard(self, n: int) -> None:
        """Consomme ``n`` octets par blocs bornés, sans les conserver."""
        while n > 0:
            k = min(n, _DISCARD_CHUNK)
            self._recv_exact(k)
            n -= k

    def recv(self, on_header: Optional[Callable[[FrameHeader], None]] = None) -> Frame:
        """Lit une trame ; ``on_header`` peut refuser (``FrameRefused``) avant lecture du corps."""
        seen: list[FrameHeader] = []

        def hook(h: FrameHeader) -> None:
            seen.append(h)
            if on_header is not None:
                on_header(h)

        try:
            return read_frame(self._recv_exact, self.limits, NONE_ONLY, self.allowed_dtypes, hook)
        except FrameRefused:
            self._discard(seen[0].body_length)
            raise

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
    neg = negotiate(local, reply.control, link.limits)
    link.allowed_dtypes = neg.dtypes
    return neg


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
    link.allowed_dtypes = neg.dtypes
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
                    raise _lost("saut aval perdu")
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
# Plafonds par session et par type de message (§7.5)
# ---------------------------------------------------------------------------

DEFAULT_MAX_SESSION_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_TYPE_BYTES: dict[MessageType, int] = {
    MessageType.ACTIVATION: DEFAULT_MAX_SESSION_BYTES,
    MessageType.JOURNAL: 64 * 1024 * 1024,
    MessageType.SESSION_OPEN: 64 * 1024,
}
DEFAULT_MAX_TRACKED_SESSIONS = 1024
# Messages de lien : jamais imputés à une session (CANCEL doit toujours pouvoir libérer).
LINK_MESSAGE_TYPES = frozenset({MessageType.HELLO, MessageType.CREDIT, MessageType.ERROR,
                                MessageType.HEARTBEAT, MessageType.CANCEL})


class SessionBudget:
    """Octets reçus par session et par (session, type) ; refus ``E_LIMIT`` sans rien imputer."""

    def __init__(self, max_session_bytes: int = DEFAULT_MAX_SESSION_BYTES,
                 max_type_bytes: Optional[Mapping[MessageType, int]] = None,
                 max_sessions: int = DEFAULT_MAX_TRACKED_SESSIONS) -> None:
        caps = dict(DEFAULT_MAX_TYPE_BYTES if max_type_bytes is None else max_type_bytes)
        for v in (max_session_bytes, max_sessions, *caps.values()):
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ValueError("plafonds de session : entiers >= 1 attendus")
        self.max_session_bytes = max_session_bytes
        self.max_type_bytes = {MessageType(k): v for k, v in caps.items()}
        self.max_sessions = max_sessions
        self._total: dict[bytes, int] = {}
        self._by_type: dict[tuple[bytes, MessageType], int] = {}
        self._lock = threading.Lock()

    def charge(self, session_id: bytes, message_type: MessageType, nbytes: int) -> None:
        mt = MessageType(message_type)
        if mt in LINK_MESSAGE_TYPES:
            return
        sid = bytes(session_id)
        with self._lock:
            if sid not in self._total and len(self._total) >= self.max_sessions:
                raise ProtocolError(ErrorCode.E_LIMIT, "trop de sessions suivies sur le lien")
            total = self._total.get(sid, 0) + nbytes
            typed = self._by_type.get((sid, mt), 0) + nbytes
            if total > self.max_session_bytes:
                raise ProtocolError(ErrorCode.E_LIMIT, f"plafond de session {self.max_session_bytes} octets")
            cap = self.max_type_bytes.get(mt)
            if cap is not None and typed > cap:
                raise ProtocolError(ErrorCode.E_LIMIT, f"plafond {mt.name} par session {cap} octets")
            self._total[sid] = total
            self._by_type[(sid, mt)] = typed

    def charge_header(self, hdr: FrameHeader) -> None:
        """Impute la taille annoncée (en-tête + corps) avant toute lecture du corps."""
        self.charge(hdr.session_id, hdr.message_type, HEADER_SIZE + hdr.body_length)

    def release(self, session_id: bytes) -> None:
        sid = bytes(session_id)
        with self._lock:
            self._total.pop(sid, None)
            for k in [k for k in self._by_type if k[0] == sid]:
                del self._by_type[k]

    def used(self, session_id: bytes, message_type: Optional[MessageType] = None) -> int:
        sid = bytes(session_id)
        with self._lock:
            if message_type is None:
                return self._total.get(sid, 0)
            return self._by_type.get((sid, MessageType(message_type)), 0)

    def __len__(self) -> int:
        return len(self._total)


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
    lease: Optional[Lease] = None
    open_op: Optional[int] = None
    deadline: Optional[threading.Timer] = None
    last_activity: float = 0.0


@dataclass
class _OpStat:
    session_id: bytes
    sequence: int
    compute_ns: int
    sent_at: float
    bytes_out: int


def _tensor_map(frame: Frame) -> dict[int, Any]:
    return {t.name_id: t for t in frame.tensors}


def decode_token_reply(frame: Frame, sequence: int, vocab_size: int, max_hops: int):
    """Valide la réponse option A avant son relais ou sa confirmation côté client."""
    phase = Phase.PREFILL if sequence == 0 else Phase.DECODE
    if (frame.message_type is not MessageType.ACTIVATION or frame.sequence_id != sequence
            or frame.index != sequence or frame.phase is not phase):
        raise _malformed("réponse hors phase ou hors séquence")
    if frame.sampling is not None or frame.token_mask is not None:
        raise _malformed("paramètres de tirage inattendus en réponse")
    tm = _tensor_map(frame)
    if set(tm) != {SAMPLED_TOKEN, HOP_STATS}:
        raise _malformed("réponse : tenseurs inattendus")
    token = tensor_to_numpy(tm[SAMPLED_TOKEN])
    stats = tensor_to_numpy(tm[HOP_STATS])
    if token.dtype.kind != "i" or token.shape != (1,) or not 0 <= int(token[0]) < vocab_size:
        raise _malformed("token renvoyé invalide")
    if (stats.dtype.kind != "i" or stats.ndim != 2 or stats.shape[1] != HOP_STATS_COLS
            or not 1 <= stats.shape[0] <= max_hops or (stats < 0).any()):
        raise _malformed("HOP_STATS invalide")
    return int(token[0]), stats


class StageWorker:
    """Serveur d'étage : une partition, un moteur, un lien aval par lien amont.

    ``manifest`` / ``trusted_keys`` : manifeste signé et clés de confiance (défaut : manifeste
    et clé de développement, ``p2pinfer.devmodel``) ; ``weights`` : poids à charger (défaut :
    poids déterministes de ``seed``). Tout est vérifié avant chargement dans le moteur.
    """

    def __init__(self, cfg: ModelConfig, seed: int, start: int, end: int, *,
                 next_hop: Optional[tuple[str, int]] = None, credit: int = DEFAULT_CREDIT,
                 threads: int = 1, timeout_s: float = 30.0, limits: Limits = DEFAULT_LIMITS,
                 manifest: Optional[Mapping[str, Any]] = None,
                 trusted_keys: Optional[Mapping[str, Any]] = None,
                 weights: Optional[Mapping[str, torch.Tensor]] = None,
                 revoked_ids: Sequence[str] = (),
                 budget_factory: Optional[Callable[[], SessionBudget]] = None,
                 kv_budget_bytes: Optional[int] = DEFAULT_KV_BUDGET_BYTES,
                 plan_context: Optional[int] = None, plan_concurrency: int = 1,
                 max_connections: int = MAX_CONNECTIONS,
                 qwen_folder: Optional[Path] = None) -> None:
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
        if not isinstance(max_connections, int) or isinstance(max_connections, bool) or max_connections < 1:
            raise ProtocolError(ErrorCode.E_LIMIT, "max_connections doit être >= 1")
        self.max_connections = max_connections
        self._active = 0
        self.cfg, self.spec, self.next_hop = cfg, spec, next_hop
        self.credit, self.timeout_s, self.limits = credit, timeout_s, limits
        self.budget_factory = budget_factory or SessionBudget
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        if qwen_folder is not None:
            from p2pinfer.qwen_m1 import FINGERPRINT, PROFILE, QwenM1Config, QwenM1Engine
            if cfg != QwenM1Config() or any(x is not None for x in (manifest, trusted_keys, weights)) or revoked_ids:
                raise ProtocolError(ErrorCode.E_UNSUPPORTED, "M1 exige son profil local épinglé, sans surcharge")
            self.engine = QwenM1Engine(qwen_folder, start, end, kv_budget_bytes)
            self.fingerprint, self.manifest = FINGERPRINT, PROFILE
            self.numeric_class = self.engine.numerical_class()
        else:
            # Manifeste signé et chunks vérifiés avant tout calcul du modèle de dev.
            if manifest is None:
                manifest = dev_manifest(cfg, seed)
            self.fingerprint = verify_manifest(manifest, dev_trusted_keys() if trusted_keys is None else trusted_keys,
                                               revoked_ids)
            check_architecture(manifest, cfg)
            self.manifest = manifest
            if weights is None:
                weights = init_state_dict(cfg, seed)
            verified = verify_partition_weights(manifest, cfg, spec, weights)
            del weights
            self.engine = TorchReferenceEngine(kv_budget_bytes)
            self.engine.load_partition(cfg, spec, verified)
            self.numeric_class = numeric_class(cfg, threads)
        self.plan_context = plan_context
        self.plan_budget = None
        self.admission_lock = threading.Lock()
        if plan_context is not None:
            if not 1 <= plan_context <= cfg.max_context or not 0 < timeout_s <= 3600:
                raise _malformed("contexte du plan ou durée de préparation invalide")
            per_token = kv_bytes_per_token(end - start, cfg.n_kv_heads, cfg.head_dim,
                                           torch.empty((), dtype=cfg.torch_dtype).element_size())
            self.slot_bytes = kv_bytes(per_token, plan_context)
            self.plan_budget = ResourceBudget(kv_bytes(per_token, plan_context, plan_concurrency),
                                              zeroizer=self._release_planned_kv)
        if self.engine.numerical_class() != self.numeric_class:
            raise ProtocolError(ErrorCode.E_NUMERIC_CLASS, "classe numérique inattendue")
        self.hello = make_hello(cfg, self.fingerprint, self.numeric_class, credit)
        self._server: Optional[socket.socket] = None
        self._conn_seq = 0
        self._lock = threading.Lock()

    @property
    def is_last(self) -> bool:
        return self.spec.has_head

    def _release_planned_kv(self, lease: Lease) -> None:
        try:
            self.engine.kv_release(lease.session_id)
        except P2PError as exc:
            if exc.code is not ErrorCode.E_INVALID_STATE:
                raise  # une allocation refusée peut n'avoir créé aucune page

    def reserve_session(self, session: _StageSession) -> None:
        if self.plan_budget is None:
            self.engine.kv_reserve(session.key, session.max_context)
            return
        if session.max_context > self.plan_context:
            raise ProtocolError(ErrorCode.E_NO_CAPACITY, "contexte supérieur au plan admis")
        # Sérialise réservation et allocation face à la purge des baux échus.
        with self.admission_lock:
            lease = self.plan_budget.reserve(session.key, self.slot_bytes, self.timeout_s, time.monotonic())
            try:
                self.engine.kv_reserve(session.key, session.max_context)
            except BaseException:
                self.plan_budget.release(lease.lease_id)
                raise
            session.lease = lease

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

    def close(self) -> None:
        if self._server is not None:
            self._server.close()

    def _run_conn(self, sock: socket.socket, cid: int) -> None:
        link = Link(sock, self.limits)
        with self._lock:
            full = self._active >= self.max_connections
            if not full:
                self._active += 1
        if full:  # plafond global : refus explicite avant toute allocation
            link.settimeout(HANDSHAKE_TIMEOUT_S)
            link.send_error(ProtocolError(ErrorCode.E_NO_CAPACITY, "trop de liens amont"))
            link.close(linger=1.0)
            return
        try:
            _Connection(self, link, cid).run()
        finally:
            with self._lock:
                self._active -= 1


class _Connection:
    """Un lien amont : lecteur, fil de calcul, lien aval et lecteur aval."""

    def __init__(self, w: StageWorker, up: Link, cid: int) -> None:
        self.w, self.up, self.cid = w, up, cid
        self.down: Optional[Link] = None
        self.down_credit: Optional[BlockingCredit] = None
        self.recv_window = CreditWindow(w.credit)
        self.dedup = OperationDeduper()
        self.budget = w.budget_factory()
        self.sessions: dict[bytes, _StageSession] = {}
        self.cancelling: set[bytes] = set()
        self.ops: dict[int, _OpStat] = {}
        self.cancelled_ops = OperationDeduper()
        self.lock = threading.Lock()
        # Une fenêtre complète d'activations et une ouverture/annulation par session.
        self.q: "queue.Queue[tuple[str, Any]]" = queue.Queue(w.credit + 2 * MAX_SESSIONS_PER_LINK)
        self.closing = False

    # -- cycle de vie ------------------------------------------------------------------------

    def run(self) -> None:
        self.up.settimeout(HANDSHAKE_TIMEOUT_S)
        try:
            handshake_responder(self.up, self.w.hello, self._open_downstream)
        except P2PError:
            if self.down is not None:
                self.down.close()
            self.up.close(linger=1.0)
            return
        self.up.settimeout(None)
        compute = threading.Thread(target=self._compute_loop, daemon=True)
        compute.start()
        downstream = None
        if self.down is not None:
            downstream = threading.Thread(target=self._downstream_loop, daemon=True)
            downstream.start()
        try:
            self._reader_loop()
        except P2PError as exc:
            self.up.send_error(exc)
        finally:
            self._shutdown(compute, downstream)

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

    def _shutdown(self, compute, downstream) -> None:
        self.closing = True
        if self.down_credit is not None:
            self.down_credit.kill()
        for link in (self.down, self.up):
            if link is not None:
                link.close()
        with self.lock:
            active = list(self.sessions.values())
        for s in active:
            try:
                self.w.engine.cancel(s.key)
            except P2PError:
                pass  # session déjà libérée par le calcul
        try:
            self.q.put_nowait(("stop", None))
        except queue.Full:
            pass  # le consommateur verra closing à son prochain retrait
        compute.join()
        if downstream is not None:
            downstream.join()
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        for s in sessions:
            self._release(s)

    # -- lecture amont -----------------------------------------------------------------------

    def _enqueue(self, kind: str, frame: Any) -> None:
        try:
            self.q.put_nowait((kind, frame))
        except queue.Full:
            raise ProtocolError(ErrorCode.E_BACKPRESSURE, "file du lien saturée") from None

    def _charge(self, hdr: FrameHeader) -> None:
        try:
            self.budget.charge_header(hdr)
        except ProtocolError as e:
            raise FrameRefused(e.code, str(e), hdr) from None

    def _refuse(self, e: FrameRefused) -> None:
        """Plafond de session dépassé : refus explicite, session abandonnée, lien conservé."""
        h = e.header
        self.up.send_error(e, h.operation_id)
        if h.message_type is MessageType.ACTIVATION:
            try:  # l'amont a consommé un crédit pour cette trame : il lui est rendu
                self.up.send(Frame(MessageType.CREDIT, control=Credit(1)))
            except P2PError:
                pass
        self._enqueue("cancel", Frame(MessageType.CANCEL, session_id=h.session_id, operation_id=h.operation_id))

    def _reader_loop(self) -> None:
        while not self.closing:
            try:
                f = self.up.recv(self._charge)
            except FrameRefused as e:
                self._refuse(e)
                continue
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
                self._enqueue("act", f)
            elif mt is MessageType.SESSION_OPEN:
                self._enqueue("open", f)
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
                self._enqueue("cancel", f)
            elif mt is MessageType.HEARTBEAT:
                continue
            else:
                self.up.send_error(_malformed(f"{mt.name} inattendu sur le lien amont"), f.operation_id)
                return

    # -- calcul ------------------------------------------------------------------------------

    def _compute_loop(self) -> None:
        while True:
            kind, f = self.q.get()
            if self.closing or kind == "stop":
                return
            if kind == "idle":
                frame, session = f
                with self.lock:
                    if self.sessions.get(frame.session_id) is not session:
                        continue
                    remaining = session.last_activity + self.w.timeout_s - time.monotonic()
                    if remaining > 0:
                        self._schedule_idle(frame, session, remaining)
                        continue
                self._do_cancel(frame)
                self.up.send_error(ProtocolError(ErrorCode.E_CANCELLED, "session inactive"), frame.operation_id)
                continue
            if kind == "cancel":
                self._do_cancel(f)
                continue
            try:
                if kind == "open":
                    self._do_open(f)
                else:
                    self._process(f)
            except P2PError as e:
                if e.code is not ErrorCode.E_CANCELLED:
                    if kind != "open":
                        self._fail_session(f.session_id)
                    self.up.send_error(e, f.operation_id)
            finally:
                if kind == "act":
                    self._return_credit()

    def _return_credit(self) -> None:
        try:
            self.recv_window.grant(1)  # comptabilité avant l'envoi : pas de course avec l'amont
            self.up.send(Frame(MessageType.CREDIT, control=Credit(1)))
        except P2PError:
            pass

    def _release(self, s: _StageSession) -> None:
        if s.deadline is not None:
            s.deadline.cancel()
        if s.lease is not None:
            with self.w.admission_lock:
                if s.lease.active:
                    self.w.plan_budget.release(s.lease.lease_id)
            return
        try:
            self.w.engine.kv_release(s.key)
        except P2PError:
            pass

    def _fail_session(self, sid: bytes) -> None:
        with self.lock:
            s = self.sessions.pop(sid, None)
        self.budget.release(sid)
        if s is not None:
            self._release(s)

    def _do_cancel(self, f: Frame) -> None:
        self._fail_session(f.session_id)
        with self.lock:
            # L'aval peut abandonner le PREFILL sans réponse et ne rendre que son crédit.
            pending = [op_id for op_id, stat in self.ops.items() if stat.session_id == f.session_id]
            for op_id in pending:
                del self.ops[op_id]
                self.cancelled_ops.register(op_id)
        if self.down is not None:
            try:
                self.down.send(Frame(MessageType.CANCEL, session_id=f.session_id, operation_id=f.operation_id))
            except P2PError:
                pass
        with self.lock:
            self.cancelling.discard(f.session_id)

    def _do_open(self, f: Frame) -> None:
        """SESSION_OPEN : vérifie, réserve le KV, relaie vers l'aval (ou acquitte si dernier étage)."""
        c: SessionOpen = f.control
        sid = f.session_id
        with self.lock:
            if sid in self.cancelling:
                return
            exists, n_open = sid in self.sessions, len(self.sessions)
        if not self.dedup.register(f.operation_id):
            return  # doublon : session déjà traitée
        if exists:
            raise ProtocolError(ErrorCode.E_INVALID_STATE, "session déjà ouverte")
        if n_open >= MAX_SESSIONS_PER_LINK:
            raise ProtocolError(ErrorCode.E_NO_CAPACITY, "trop de sessions ouvertes sur le lien")
        if c.manifest_sha256 != self.w.fingerprint:
            raise ProtocolError(ErrorCode.E_MANIFEST_MISMATCH, "empreinte de manifeste de session différente")
        if c.numeric_class != self.w.numeric_class:
            raise ProtocolError(ErrorCode.E_NUMERIC_CLASS, "classe numérique de session différente")
        if c.output_option is not OutputOption.A:
            raise ProtocolError(ErrorCode.E_UNSUPPORTED, f"option de sortie {c.output_option.name} non supportée")
        # Profil 0 : toute la chaîne est sur la boucle locale de l'utilisateur, chaque niveau
        # de confidentialité (§12.4) est donc tenu ; l'énumération est validée au décodage.
        params = params_from_session_open(c, self.w.cfg.vocab_size)
        s = _StageSession(f"c{self.cid}-{sid.hex()}", params, c.max_context)
        self.w.reserve_session(s)
        with self.lock:
            self.sessions[sid] = s
            if s.lease is not None:
                s.open_op = f.operation_id
                if self.down is not None:
                    delay = max(0, s.lease.expires_at - time.monotonic())
                    s.deadline = threading.Timer(delay, self._open_timeout, args=(sid, s))
                    s.deadline.daemon = True
                    s.deadline.start()
        try:
            if self.down is not None:
                self.down.send(f)
            else:
                ack = Frame(MessageType.SESSION_ACK, sid, f.operation_id, control=SessionAck(c.max_context))
                self._confirm_open(ack)
                self.up.send(ack)
        except P2PError:
            self._fail_session(sid)
            raise

    def _open_timeout(self, sid, session):
        with self.lock:
            if self.sessions.get(sid) is not session or session.open_op is None:
                return
            self.closing = True
        self.up.close()  # réveille le lecteur et déclenche la compensation sur toute la chaîne

    def _confirm_open(self, ack):
        if self.w.plan_budget is None:
            return
        with self.lock:
            s = self.sessions.get(ack.session_id)
            if (self.closing or s is None or s.open_op != ack.operation_id
                    or s.max_context != ack.control.max_context):
                raise _malformed("SESSION_ACK différent de la réservation")
            with self.w.admission_lock:
                self.w.plan_budget.confirm(s.lease.lease_id, time.monotonic())
            s.open_op = None
            if s.deadline is not None:
                s.deadline.cancel()
            s.last_activity = time.monotonic()
            cancel = Frame(MessageType.CANCEL, ack.session_id, ack.operation_id)
            self._schedule_idle(cancel, s, self.w.timeout_s)

    def _schedule_idle(self, cancel, session, delay):
        session.deadline = threading.Timer(delay, self._idle_timeout, args=(cancel, session))
        session.deadline.daemon = True
        session.deadline.start()

    def _idle_timeout(self, cancel, session):
        with self.lock:
            if self.closing or self.sessions.get(cancel.session_id) is not session:
                return
            remaining = session.last_activity + self.w.timeout_s - time.monotonic()
            if remaining > 0:
                self._schedule_idle(cancel, session, remaining)
                return
        try:
            self._enqueue("idle", (cancel, session))
        except P2PError:
            self.up.close()  # la file saturée sera nettoyée par _shutdown

    def _check_tensors(self, f: Frame, tm: dict[int, Any]) -> None:
        main = TOKEN_IDS if self.w.spec.has_embedding else RESIDUAL
        allowed = {main} | ({PROMPT_HISTORY} if f.sequence_id == 0 else set())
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
            if s is not None and s.lease is not None:
                s.last_activity = time.monotonic()
        if cancelled:
            return  # session en cours d'annulation : trame abandonnée
        if not self.dedup.register(f.operation_id):
            return  # doublon : jamais réappliqué au KV
        if s is None:
            raise ProtocolError(ErrorCode.E_INVALID_STATE, "session inconnue : SESSION_OPEN attendu")
        tm = _tensor_map(f)
        self._check_tensors(f, tm)
        if f.sequence_id != s.next_seq:
            raise ProtocolError(ErrorCode.E_INVALID_STATE, f"sequence_id {f.sequence_id} != {s.next_seq}")
        if f.sampling.token_index != s.next_seq or f.sampling.draw_index != 0:
            raise _malformed("compteur de tirage incompatible avec la position de génération")
        if f.sampling.seed != s.params.seed:
            raise _malformed("graine différente de celle de SESSION_OPEN")
        if f.token_mask is not None and f.token_mask.n_bits != self.w.cfg.vocab_size:
            raise _malformed("token_mask : taille différente du vocabulaire")
        if s.next_seq == 0:
            if f.phase is not Phase.PREFILL or f.index != 0:
                raise ProtocolError(ErrorCode.E_INVALID_STATE, "PREFILL à la position 0 attendu au pas 0")
            if penalties_active(s.params) and PROMPT_HISTORY not in tm:
                raise _malformed("historique du prompt requis par les pénalités")
            if PROMPT_HISTORY in tm:
                h = tensor_to_numpy(tm[PROMPT_HISTORY])
                main = tm[TOKEN_IDS if self.w.spec.has_embedding else RESIDUAL]
                if (h.dtype.kind != "i" or h.ndim != 1 or not main.dims
                        or h.size != main.dims[0] or h.size > s.max_context
                        or h.min() < 0 or h.max() >= self.w.cfg.vocab_size):
                    raise _malformed("PROMPT_HISTORY invalide")
                if self.w.spec.has_embedding and not np.array_equal(h, tensor_to_numpy(main)):
                    raise _malformed("historique différent des identifiants du prompt")
                if self.w.is_last and penalties_active(s.params):
                    s.history = h.tolist()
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
        if PROMPT_HISTORY in tm:
            tensors.append(tm[PROMPT_HISTORY])
        out = Frame(MessageType.ACTIVATION, f.session_id, f.operation_id, f.sequence_id, f.index, f.phase,
                    tuple(tensors), f.sampling, f.token_mask)
        data = encode_frame(out, self.w.limits, NONE_ONLY)
        assert self.down is not None and self.down_credit is not None
        self.down_credit.acquire(self.w.timeout_s)
        with self.lock:
            self.ops[f.operation_id] = _OpStat(f.session_id, f.sequence_id, compute_ns, time.perf_counter(), len(data))
        self.down.send_raw(data)

    def _reply(self, f: Frame, s: _StageSession, logits: torch.Tensor, fwd_ns: int) -> None:
        st: SamplingState = f.sampling
        p = s.params
        params = SamplingParams(p.temperature, p.top_k, p.top_p, p.min_p, p.repetition_penalty,
                                p.presence_penalty, p.frequency_penalty, p.logit_bias, st.seed)
        if f.token_mask is not None:
            params.allowed_mask = f.token_mask.bits
        t0 = time.perf_counter_ns()
        hist = s.history if penalties_active(params) else ()
        tok = sample_option_a(logits, params, f.session_id, st.token_index, hist)
        if penalties_active(params):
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
                    self.up.send_error(_lost("saut aval perdu"))
                    self.closing = True
                    self.up.close()  # débloque le lecteur amont
                return
            mt = f.message_type
            try:
                if mt is MessageType.CREDIT:
                    self.down_credit.grant(f.control.credits)
                elif mt is MessageType.ERROR:
                    ref_op = f.control.ref_operation_id
                    with self.lock:
                        self.ops.pop(ref_op, None)
                        cancelled = ref_op in self.cancelled_ops
                        refused = next((sid for sid, s in self.sessions.items() if s.open_op == ref_op), None)
                    if refused is not None:
                        self._fail_session(refused)
                    if not cancelled:
                        self.up.send(f)
                elif mt is MessageType.SESSION_ACK:
                    self._confirm_open(f)
                    self.up.send(f)
                elif mt is MessageType.ACTIVATION:
                    reply = self._relay_reply(f)
                    if reply is not None:
                        self.up.send(reply)
                else:
                    raise _malformed(f"{mt.name} inattendu sur le lien aval")
            except P2PError as e:
                if self.closing:
                    return
                self.up.send_error(e, f.operation_id)

    def _relay_reply(self, f: Frame) -> Optional[Frame]:
        """Ajoute la ligne de statistiques de cet étage à la réponse du dernier étage."""
        with self.lock:
            if f.operation_id in self.cancelled_ops:
                return None
            op = self.ops.pop(f.operation_id, None)
        if op is None or op.session_id != f.session_id:
            raise _malformed("réponse pour une opération inconnue de cette session")
        _, stats = decode_token_reply(f, op.sequence, self.w.cfg.vocab_size, MAX_HOPS - 1)
        rtt = int((time.perf_counter() - op.sent_at) * 1e9)
        row = torch.tensor([[op.compute_ns, rtt, op.bytes_out]], dtype=torch.int64)
        merged = torch.cat([torch.from_numpy(stats), row])
        return Frame(MessageType.ACTIVATION, f.session_id, f.operation_id, f.sequence_id, f.index, f.phase,
                     (_tensor_map(f)[SAMPLED_TOKEN], tensor_from_array(HOP_STATS, merged)))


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


def _load_trusted_keys(path: Path) -> dict[str, bytes]:
    """Liste de confiance : objet JSON {key_id: 64 caractères hex}."""
    try:
        obj = json.loads(path.read_bytes()[:1 << 16].decode("utf-8"))
        if not isinstance(obj, dict) or not 1 <= len(obj) <= 64:
            raise ValueError
        keys = {str(k): bytes.fromhex(v) for k, v in obj.items() if isinstance(v, str)}
        if len(keys) != len(obj) or any(len(v) != 32 for v in keys.values()):
            raise ValueError
    except (ValueError, UnicodeDecodeError):
        raise ProtocolError(ErrorCode.E_UNTRUSTED, "liste de clés de confiance invalide") from None
    return keys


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
    ap.add_argument("--plan-context", type=int)
    ap.add_argument("--plan-concurrency", type=int, default=1)
    ap.add_argument("--manifest", default=None, help="manifeste signé (JSON) ; défaut : manifeste de dev")
    ap.add_argument("--trusted-keys", default=None, help="JSON {key_id: clé publique Ed25519 hex}")
    ap.add_argument("--qwen-m1", type=Path, help="dossier Qwen T-024, profil BF16 CUDA local épinglé")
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
        if a.qwen_m1:
            from p2pinfer.qwen_m1 import QwenM1Config
            if a.dtype != "float32" or a.n_layers != ModelConfig().n_layers:
                raise _malformed("--qwen-m1 fixe son dtype et son nombre de couches")
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            cfg = QwenM1Config()
        nxt = parse_hostport(a.next) if a.next else None
        if a.manifest and not a.trusted_keys:
            # manifeste externe : jamais de confiance implicite en la clé de dev publique
            raise ProtocolError(ErrorCode.E_UNTRUSTED, "--manifest exige --trusted-keys")
        manifest = load_manifest(Path(a.manifest).read_bytes()) if a.manifest else None
        keys = _load_trusted_keys(Path(a.trusted_keys)) if a.trusted_keys else None
        w = StageWorker(cfg, a.seed, a.start, a.end, next_hop=nxt, credit=a.credit, threads=a.threads,
                        manifest=manifest, trusted_keys=keys, plan_context=a.plan_context,
                        plan_concurrency=a.plan_concurrency, qwen_folder=a.qwen_m1)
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
