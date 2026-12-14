"""Journal local de frontière (§10.5), borné et limité au préfixe confirmé.

Les trames complètes et leur indexation sont stockées dans un seul tampon
réservé. Aucun contenu n'est écrit sur disque ou dans les métriques. Le rejeu
reconstruit uniquement le KV ; il ne confirme ni ne tire de nouveaux tokens.
Le choix du remplaçant, sa confiance et la reprise réseau relèvent de T-043.
"""
from __future__ import annotations

import struct
import threading
from dataclasses import dataclass

import torch

from p2pinfer.engine import Phase as EnginePhase
from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.model import ModelConfig, PartitionSpec
from p2pinfer.protocol import DType, MessageType, Phase, decode_frame, tensor_to_torch

MAX_JOURNAL_BYTES = 256 << 20
_ENTRY = struct.Struct("<QQQQ")  # taille filaire, séquence, position, longueur
_ZERO = bytes(1 << 16)
TOKEN_IDS, RESIDUAL, PROMPT_HISTORY = 1, 2, 4


@dataclass(frozen=True)
class ReplayIdentity:
    config: ModelConfig
    spec: PartitionSpec
    model_fingerprint: str
    numeric_class: str

    def validate(self):
        self.config.validate()
        self.spec.validate(self.config)
        if (len(self.model_fingerprint) != 64
                or any(c not in "0123456789abcdef" for c in self.model_fingerprint)):
            raise EngineError(ErrorCode.E_MALFORMED, "empreinte de rejeu invalide")
        if (not 1 <= len(self.numeric_class) <= 1024
                or not all(0x21 <= ord(c) <= 0x7e for c in self.numeric_class)):
            raise EngineError(ErrorCode.E_MALFORMED, "classe numérique de rejeu invalide")


class BoundaryJournal:
    def __init__(self, identity: ReplayIdentity, session_id: bytes, max_context: int, max_bytes: int):
        identity.validate()
        if not isinstance(session_id, bytes) or len(session_id) != 16:
            raise EngineError(ErrorCode.E_MALFORMED, "identifiant filaire attendu")
        if type(max_context) is not int or not 1 <= max_context <= identity.config.max_context:
            raise EngineError(ErrorCode.E_LIMIT, "contexte de journal hors bornes")
        if type(max_bytes) is not int or not _ENTRY.size < max_bytes <= MAX_JOURNAL_BYTES:
            raise EngineError(ErrorCode.E_LIMIT, "budget de journal hors bornes")
        self.identity, self.session_id = identity, session_id
        self.max_context, self.max_bytes = max_context, max_bytes
        self._data = bytearray(max_bytes)
        self._used = self._entries = self._position = self._last_op = 0
        self._confirmed_used = self._confirmed_entries = self._confirmed_position = self._confirmed_op = 0
        self._seed = None
        self._available = True
        self._closed = threading.Event()
        self._lock = threading.RLock()

    @property
    def available(self):
        return self._available and not self._closed.is_set()

    @property
    def confirmed_position(self):
        return self._confirmed_position

    @property
    def used_bytes(self):
        return self._used

    def _ensure_available(self):
        if not self.available:
            raise EngineError(ErrorCode.E_INVALID_STATE, "journal indisponible : recalcul depuis tokens requis")

    def _zero(self, start, end):
        view = memoryview(self._data)
        while start < end:
            n = min(len(_ZERO), end - start)
            view[start:start + n] = _ZERO[:n]
            start += n

    def _decode(self, packet, sequence, position, last_op, seed):
        cfg, spec = self.identity.config, self.identity.spec
        dt = DType.BF16 if cfg.dtype == "bfloat16" else DType.F32
        f = decode_frame(packet, allowed_dtypes={dt, DType.I64})
        phase = Phase.PREFILL if sequence == 0 else Phase.DECODE
        if (f.message_type is not MessageType.ACTIVATION or f.session_id != self.session_id
                or f.sequence_id != sequence or f.index != position or f.phase is not phase
                or f.operation_id <= last_op or f.sampling is None
                or f.sampling.token_index != sequence or f.sampling.draw_index != 0
                or (seed is not None and f.sampling.seed != seed)):
            raise EngineError(ErrorCode.E_INVALID_STATE, "frontière hors séquence du journal")
        if f.token_mask is not None and f.token_mask.n_bits != cfg.vocab_size:
            raise EngineError(ErrorCode.E_MALFORMED, "masque hors vocabulaire")
        main = TOKEN_IDS if spec.has_embedding else RESIDUAL
        tm = {t.name_id: t for t in f.tensors}
        allowed = {main} | ({PROMPT_HISTORY} if sequence == 0 else set())
        if main not in tm or not set(tm) <= allowed:
            raise EngineError(ErrorCode.E_MALFORMED, "tenseurs inattendus au journal")
        t = tm[main]
        dims = ()
        if t.dims:
            dims = (t.dims[0],) if spec.has_embedding else (t.dims[0], cfg.d_model)
        if not t.dims or t.dims != dims or t.dtype != (DType.I64 if spec.has_embedding else dt):
            raise EngineError(ErrorCode.E_MALFORMED, "forme ou dtype de frontière incorrect")
        length = t.dims[0]
        if length < 1 or position + length > self.max_context or (sequence > 0 and length != 1):
            raise EngineError(ErrorCode.E_LIMIT, "longueur de frontière hors contexte")
        x = tensor_to_torch(t)
        if not torch.isfinite(x).all() or (spec.has_embedding and (x.min() < 0 or x.max() >= cfg.vocab_size)):
            raise EngineError(ErrorCode.E_MALFORMED, "valeurs de frontière invalides")
        if PROMPT_HISTORY in tm:
            h = tensor_to_torch(tm[PROMPT_HISTORY])
            if (h.dtype != torch.int64 or h.shape != (length,) or h.min() < 0 or h.max() >= cfg.vocab_size
                    or (spec.has_embedding and not torch.equal(h, x))):
                raise EngineError(ErrorCode.E_MALFORMED, "historique du prompt incohérent")
        return f, x, length

    def append(self, packet: bytes):
        """Ajoute un pas en attente ; confirmer ou abandonner avant le suivant.

        Un dépassement efface le journal entier et signale explicitement que la
        reprise exige les tokens. Aucun préfixe tronqué n'est rejouable.
        """
        with self._lock:
            self._ensure_available()
            if not isinstance(packet, bytes):
                raise EngineError(ErrorCode.E_MALFORMED, "trame immuable attendue")
            if self._entries != self._confirmed_entries:
                raise EngineError(ErrorCode.E_INVALID_STATE, "pas précédent non confirmé")
            size = _ENTRY.size + len(packet)
            if size > self.max_bytes - self._used:
                self._zero(0, self._used)
                self._available = False
                self._used = self._confirmed_used = 0
                raise EngineError(ErrorCode.E_LIMIT, "budget journal épuisé : recalcul depuis tokens requis")
            f, _, length = self._decode(packet, self._entries, self._position, self._last_op, self._seed)
            _ENTRY.pack_into(self._data, self._used, len(packet), self._entries, self._position, length)
            begin = self._used + _ENTRY.size
            self._data[begin:begin + len(packet)] = packet
            self._used += size
            self._entries += 1
            self._position += length
            self._last_op = f.operation_id
            self._seed = f.sampling.seed

    def confirm(self, sequence: int):
        with self._lock:
            self._ensure_available()
            if type(sequence) is not int or sequence != self._entries - 1 or self._entries == 0:
                raise EngineError(ErrorCode.E_INVALID_STATE, "confirmation hors séquence")
            self._confirmed_used, self._confirmed_entries = self._used, self._entries
            self._confirmed_position, self._confirmed_op = self._position, self._last_op

    def discard_pending(self):
        with self._lock:
            self._ensure_available()
            self._zero(self._confirmed_used, self._used)
            self._used, self._entries = self._confirmed_used, self._confirmed_entries
            self._position, self._last_op = self._confirmed_position, self._confirmed_op
            if self._entries == 0:
                self._seed = None

    def copy_confirmed(self, exchange):
        """Copie locale sur canal de confiance, une trame à la fois, sans le suffixe.

        exchange(packet) rend les octets reçus sur le canal. La copie reste
        privée jusqu'à vérification du préfixe complet. L'appelant doit la fermer.
        """
        with self._lock:
            self._ensure_available()
            if not self._confirmed_entries:
                raise EngineError(ErrorCode.E_INVALID_STATE, "aucun préfixe confirmé")
            copy = BoundaryJournal(self.identity, self.session_id, self.max_context, self.max_bytes)
            try:
                offset = 0
                for seq in range(self._confirmed_entries):
                    self._ensure_available()
                    size, index, pos, span = _ENTRY.unpack_from(self._data, offset)
                    offset += _ENTRY.size
                    if (index != seq or pos != copy.confirmed_position
                            or size > self._confirmed_used - offset):
                        raise EngineError(ErrorCode.E_MALFORMED, "indexation de transfert invalide")
                    packet = bytes(memoryview(self._data)[offset:offset + size])
                    received = exchange(packet)
                    if type(received) is not bytes or received != packet:
                        raise EngineError(ErrorCode.E_MALFORMED, "transfert de journal altéré")
                    copy.append(received)
                    copy.confirm(seq)
                    if copy.confirmed_position != pos + span:
                        raise EngineError(ErrorCode.E_MALFORMED, "longueur de transfert invalide")
                    offset += size
                self._ensure_available()
                if offset != self._confirmed_used or copy.confirmed_position != self._confirmed_position:
                    raise EngineError(ErrorCode.E_INVALID_STATE, "préfixe incomplet")
                return copy
            except BaseException:
                copy.close()
                raise

    def replay(self, engine, session_id: str):
        """Réserve une nouvelle session et rejoue les formes originales confirmées.

        Succès : le KV reste réservé, prêt à continuer à confirmed_position.
        Échec : la nouvelle session est libérée ; une session préexistante reste intacte.
        """
        with self._lock:
            self._ensure_available()
            if engine.replay_identity() != self.identity:
                raise EngineError(ErrorCode.E_NUMERIC_CLASS, "modèle, plage ou classe de rejeu différent")
            if self._confirmed_entries == 0:
                raise EngineError(ErrorCode.E_INVALID_STATE, "aucun préfixe confirmé")
            engine.kv_reserve(session_id, self.max_context)
            try:
                offset = position = last_op = 0
                seed = None
                result = None
                for sequence in range(self._confirmed_entries):
                    if self._closed.is_set():
                        raise EngineError(ErrorCode.E_CANCELLED, "journal fermé pendant le rejeu")
                    size, seq, pos, span = _ENTRY.unpack_from(self._data, offset)
                    if seq != sequence or pos != position or size > self._confirmed_used - offset - _ENTRY.size:
                        raise EngineError(ErrorCode.E_MALFORMED, "indexation du journal corrompue")
                    offset += _ENTRY.size
                    f, x, length = self._decode(bytes(self._data[offset:offset + size]), sequence, position, last_op, seed)
                    if length != span:
                        raise EngineError(ErrorCode.E_MALFORMED, "longueur journal incohérente")
                    phase = EnginePhase.PREFILL if sequence == 0 else EnginePhase.DECODE
                    name = "token_ids" if self.identity.spec.has_embedding else "residual_stream"
                    result = engine.forward(session_id, {name: x}, position, phase)
                    position += length
                    offset += size
                    last_op, seed = f.operation_id, f.sampling.seed
                if self._closed.is_set():
                    raise EngineError(ErrorCode.E_CANCELLED, "journal fermé pendant le rejeu")
                return result
            except BaseException:
                engine.kv_release(session_id)
                raise

    def close(self):
        self._closed.set()
        with self._lock:
            self._zero(0, self._used)
            self._used = self._confirmed_used = 0
            self._available = False

    def __enter__(self):
        self._ensure_available()
        return self

    def __exit__(self, *exc):
        self.close()
