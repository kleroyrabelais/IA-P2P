"""EngineAdapter (CDC §9.1) et moteur de référence PyTorch (§9.2).

Une instance de moteur porte au plus une partition ``[start, end)`` (§6.2). Le KV est réservé par
session et par partition à ``kv_reserve`` (budget de contexte, §10.3), effacé à la libération.
Les tenseurs de frontière entrants sont non fiables : forme, dtype natif exact (aucun cast
implicite, §2.7) et finitude sont vérifiés avant tout calcul.
"""

from __future__ import annotations

import hashlib
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Optional

import torch

from p2pinfer.errors import EngineError, ErrorCode, P2PError
from p2pinfer.model import (
    SUPPORTED_ARCHITECTURES,
    SUPPORTED_DTYPES,
    ModelConfig,
    PartitionSpec,
    layer_forward,
    layer_tensor_shapes,
    partition_tensor_shapes,
    rms_norm,
    rope_tables,
)

ENGINE_NAME = "torch-ref"
ENGINE_VERSION = "0.1"
BATCH_POLICY = "batch1-fixed"
MAX_SESSION_ID_LEN = 128
OUTPUT_MODES = ("logits", "topk", "greedy")


class Phase(str, Enum):
    PREFILL = "PREFILL"
    DECODE = "DECODE"
    SPECULATIVE = "SPECULATIVE"


def _err(code: ErrorCode, msg: str) -> EngineError:
    return EngineError(code, msg)


def tensor_sha256(tensors: Mapping[str, torch.Tensor]) -> str:
    """Empreinte des octets (nom, dtype, forme, données) en ordre de nom."""
    h = hashlib.sha256()
    for name in sorted(tensors):
        t = tensors[name].detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _plain_cpu(t: Any) -> bool:
    """Tenseur dense (strided) sur CPU : refuse sparse, meta, autres périphériques."""
    return isinstance(t, torch.Tensor) and t.layout == torch.strided and t.device.type == "cpu"


@dataclass(frozen=True)
class KVSnapshot:
    """Copie profonde du KV d'une session pour une partition (§10.4)."""

    partition_key: str
    numerical_class: str
    max_context: int
    length: int
    k: torch.Tensor
    v: torch.Tensor


@dataclass(frozen=True)
class SelfTestResult:
    sha256: str
    numerical_class: str
    passed: Optional[bool]
    # Sorties brutes du KAT (comparaison à tolérance, §5.7) ; hors égalité/affichage.
    outputs: Optional[dict] = field(default=None, compare=False, repr=False)


class EngineAdapter(ABC):
    """Contrat fonctionnel du §9.1."""

    @abstractmethod
    def load_partition(self, config: ModelConfig, spec: PartitionSpec,
                       weights: Mapping[str, torch.Tensor], device: str = "cpu") -> None: ...

    @abstractmethod
    def forward(self, session_id: str, boundary: Mapping[str, torch.Tensor], positions: int,
                phase: Phase | str) -> dict[str, torch.Tensor]: ...

    @abstractmethod
    def cancel(self, session_id: str) -> None: ...

    @abstractmethod
    def kv_reserve(self, session_id: str, max_context: int) -> None: ...

    @abstractmethod
    def kv_release(self, session_id: str) -> None: ...

    @abstractmethod
    def kv_truncate(self, session_id: str, position: int) -> None: ...

    @abstractmethod
    def kv_snapshot(self, session_id: str) -> KVSnapshot: ...

    @abstractmethod
    def kv_restore(self, session_id: str, snapshot: KVSnapshot) -> None: ...

    @abstractmethod
    def output_head(self, residual_stream: torch.Tensor, mode: str = "logits",
                    top_k: Optional[int] = None) -> dict[str, torch.Tensor]: ...

    @abstractmethod
    def self_test(self, expected_sha256: Optional[str] = None, *,
                  kat_input: Optional[Mapping[str, torch.Tensor]] = None) -> SelfTestResult: ...

    @abstractmethod
    def telemetry_report(self) -> dict[str, Any]: ...

    @abstractmethod
    def capabilities(self) -> dict[str, Any]: ...

    @abstractmethod
    def health(self) -> dict[str, Any]: ...

    @abstractmethod
    def unload_partition(self) -> None: ...


class Partition:
    """Partition chargée : ne contient QUE les tenseurs de sa plage (capacité 1, §9.2)."""

    def __init__(self, config: ModelConfig, spec: PartitionSpec, tensors: dict[str, torch.Tensor]):
        self.config = config
        self.spec = spec
        self.tensors = tensors
        self.layers: list[dict[str, torch.Tensor]] = []
        for i in range(spec.start, spec.end):
            p = f"layers.{i}."
            self.layers.append({n[len(p):]: tensors[n] for n in layer_tensor_shapes(config, i)})
        self.cos, self.sin = rope_tables(config)
        # Empreinte des poids : un snapshot KV n'est valable que pour ces poids exacts.
        self.weights_sha256 = tensor_sha256(tensors)

    @property
    def tensor_names(self) -> list[str]:
        return sorted(self.tensors)

    @property
    def weights_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors.values())

    @property
    def key(self) -> str:
        c, s = self.config, self.spec
        return (f"{c.architecture}/L{c.n_layers}/d{c.d_model}/{c.dtype}/"
                f"[{s.start},{s.end})/emb{int(s.has_embedding)}/head{int(s.has_head)}/"
                f"w{self.weights_sha256[:16]}")


class _KV:
    def __init__(self, k: torch.Tensor, v: torch.Tensor, max_context: int):
        self.k, self.v = k, v  # [L_local, max_ctx, Hkv, hd]
        self.max_context = max_context
        self.length = 0
        self.cancel = threading.Event()

    def zero_range(self, a: int, b: int) -> None:
        if b > a:
            self.k[:, a:b].zero_()
            self.v[:, a:b].zero_()

    @property
    def nbytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()


class TorchReferenceEngine(EngineAdapter):
    """Moteur de référence CPU, code de modèle contrôlé, une partition par instance."""

    def __init__(self, kv_budget_bytes: Optional[int] = None):
        if kv_budget_bytes is not None and (not isinstance(kv_budget_bytes, int) or kv_budget_bytes < 0):
            raise _err(ErrorCode.E_MALFORMED, "kv_budget_bytes invalide")
        self.kv_budget_bytes = kv_budget_bytes
        self.partition: Optional[Partition] = None
        self._sessions: dict[str, _KV] = {}
        self._lock = threading.RLock()
        self._status = "unloaded"
        self._forward_count = 0
        self._forward_time = 0.0
        # Point d'accroche entre couches (tests d'annulation) : appelé avec l'indice local.
        self._between_layers_hook: Optional[Callable[[str, int], None]] = None

    # --- chargement -----------------------------------------------------------------------------

    def load_partition(self, config, spec, weights, device="cpu"):
        if self.partition is not None:
            raise _err(ErrorCode.E_INVALID_STATE, "une partition est déjà chargée")
        if not isinstance(config, ModelConfig) or not isinstance(spec, PartitionSpec):
            raise _err(ErrorCode.E_MALFORMED, "config ou spec de type invalide")
        if device != "cpu":
            raise _err(ErrorCode.E_UNSUPPORTED, f"périphérique non supporté: {device!r}")
        config.validate()
        spec.validate(config)
        if not isinstance(weights, Mapping):
            raise _err(ErrorCode.E_MALFORMED, "poids: dictionnaire nom -> tenseur attendu")
        dt = config.torch_dtype
        selected: dict[str, torch.Tensor] = {}
        # Sélection par nom : seuls les tenseurs requis sont lus puis copiés.
        for name, shape in partition_tensor_shapes(config, spec).items():
            try:
                t = weights[name]
            except KeyError:
                raise _err(ErrorCode.E_MANIFEST_MISMATCH, f"tenseur manquant: {name}") from None
            if not isinstance(t, torch.Tensor) or tuple(t.shape) != shape:
                raise _err(ErrorCode.E_MANIFEST_MISMATCH, f"forme invalide pour {name}")
            if not _plain_cpu(t):
                raise _err(ErrorCode.E_UNSUPPORTED, f"tenseur non dense ou hors CPU: {name}")
            if t.dtype != dt:
                raise _err(ErrorCode.E_NUMERIC_CLASS, f"dtype {t.dtype} != {dt} pour {name}")
            if not torch.isfinite(t).all():
                raise _err(ErrorCode.E_MANIFEST_MISMATCH, f"valeurs non finies dans {name}")
            selected[name] = t.detach().to("cpu").clone()
        with self._lock:
            self.partition = Partition(config, spec, selected)
            self._status = "ready"

    def unload_partition(self):
        with self._lock:
            for sid in list(self._sessions):
                self.kv_release(sid)
            self.partition = None
            self._status = "unloaded"

    def _require(self) -> Partition:
        if self.partition is None:
            raise _err(ErrorCode.E_INVALID_STATE, "aucune partition chargée")
        return self.partition

    # --- sessions / KV --------------------------------------------------------------------------

    @staticmethod
    def _check_sid(session_id: Any) -> str:
        if not isinstance(session_id, str) or not 1 <= len(session_id) <= MAX_SESSION_ID_LEN:
            raise _err(ErrorCode.E_MALFORMED, "identifiant de session invalide")
        return session_id

    def _session(self, session_id: str) -> _KV:
        self._check_sid(session_id)
        st = self._sessions.get(session_id)
        if st is None:
            raise _err(ErrorCode.E_INVALID_STATE, "session inconnue")
        return st

    @staticmethod
    def _check_int(v: Any, name: str) -> int:
        if not isinstance(v, int) or isinstance(v, bool):
            raise _err(ErrorCode.E_MALFORMED, f"{name} doit être entier")
        return v

    def _kv_bytes(self, p: Partition, max_context: int) -> int:
        c = p.config
        n = len(p.layers) * max_context * c.n_kv_heads * c.head_dim
        return 2 * n * torch.empty((), dtype=c.torch_dtype).element_size()

    def _alloc(self, p: Partition, session_id: str, max_context: int) -> _KV:
        """Vérifie la capacité AVANT d'allouer, puis préalloue des pages à zéro."""
        self._check_int(max_context, "max_context")
        if not 1 <= max_context <= p.config.max_context:
            raise _err(ErrorCode.E_NO_CAPACITY, f"contexte {max_context} hors [1, {p.config.max_context}]")
        need = self._kv_bytes(p, max_context)
        if self.kv_budget_bytes is not None:
            used = sum(s.nbytes for sid, s in self._sessions.items() if sid != session_id)
            if used + need > self.kv_budget_bytes:
                raise _err(ErrorCode.E_NO_CAPACITY, "budget KV épuisé")
        c = p.config
        shape = (len(p.layers), max_context, c.n_kv_heads, c.head_dim)
        try:
            k = torch.zeros(shape, dtype=c.torch_dtype)
            v = torch.zeros(shape, dtype=c.torch_dtype)
        except (RuntimeError, MemoryError):
            raise _err(ErrorCode.E_NO_CAPACITY, "allocation KV impossible") from None
        return _KV(k, v, max_context)

    def kv_reserve(self, session_id, max_context):
        with self._lock:
            p = self._require()
            self._check_sid(session_id)
            if session_id in self._sessions:
                raise _err(ErrorCode.E_INVALID_STATE, "session déjà réservée")
            self._sessions[session_id] = self._alloc(p, session_id, max_context)

    def kv_release(self, session_id):
        with self._lock:
            st = self._session(session_id)
            st.k.zero_()  # effacement avant libération (§10.3)
            st.v.zero_()
            st.length = 0
            del self._sessions[session_id]

    def kv_truncate(self, session_id, position):
        with self._lock:
            st = self._session(session_id)
            self._check_int(position, "position")
            if not 0 <= position <= st.length:
                raise _err(ErrorCode.E_INVALID_STATE, f"position {position} hors [0, {st.length}]")
            st.zero_range(position, st.length)
            st.length = position

    def kv_snapshot(self, session_id):
        with self._lock:
            p = self._require()
            st = self._session(session_id)
            return KVSnapshot(p.key, self.numerical_class(), st.max_context, st.length,
                              st.k.clone(), st.v.clone())

    def kv_restore(self, session_id, snapshot):
        with self._lock:
            p = self._require()
            self._check_sid(session_id)
            if not isinstance(snapshot, KVSnapshot):
                raise _err(ErrorCode.E_MALFORMED, "snapshot de type invalide")
            if snapshot.partition_key != p.key:
                raise _err(ErrorCode.E_MANIFEST_MISMATCH, "snapshot d'une autre partition")
            if snapshot.numerical_class != self.numerical_class():
                raise _err(ErrorCode.E_NUMERIC_CLASS, "classe numérique du snapshot différente")
            mc = self._check_int(snapshot.max_context, "max_context")
            ln = self._check_int(snapshot.length, "length")
            c = p.config
            shape = (len(p.layers), mc, c.n_kv_heads, c.head_dim)
            for t in (snapshot.k, snapshot.v):
                if not _plain_cpu(t) or tuple(t.shape) != shape or t.dtype != c.torch_dtype:
                    raise _err(ErrorCode.E_MALFORMED, "tenseur KV du snapshot invalide")
            if not 0 <= ln <= mc:
                raise _err(ErrorCode.E_MALFORMED, "longueur de snapshot invalide")
            if not (torch.isfinite(snapshot.k).all() and torch.isfinite(snapshot.v).all()):
                raise _err(ErrorCode.E_MALFORMED, "snapshot non fini")
            st = self._alloc(p, session_id, mc)
            st.k.copy_(snapshot.k)
            st.v.copy_(snapshot.v)
            st.zero_range(ln, mc)
            st.length = ln
            old = self._sessions.get(session_id)
            if old is not None:
                old.k.zero_()
                old.v.zero_()
            self._sessions[session_id] = st

    # --- exécution ------------------------------------------------------------------------------

    def cancel(self, session_id):
        # Sans verrou : doit pouvoir interrompre un forward en cours depuis un autre fil.
        self._session(session_id).cancel.set()

    def _validate_boundary(self, p: Partition, boundary: Any, phase: Phase, pos: int, max_ctx: int):
        c = p.config
        if not isinstance(boundary, Mapping):
            raise _err(ErrorCode.E_MALFORMED, "paquet de frontière non dictionnaire")
        name = "token_ids" if p.spec.has_embedding else "residual_stream"
        if set(boundary.keys()) != {name}:
            raise _err(ErrorCode.E_MALFORMED, f"paquet de frontière attendu: {{{name!r}}}")
        t = boundary[name]
        if not isinstance(t, torch.Tensor):
            raise _err(ErrorCode.E_MALFORMED, "tenseur de frontière invalide")
        if not _plain_cpu(t):
            raise _err(ErrorCode.E_UNSUPPORTED, "tenseur de frontière non dense ou hors CPU")
        if p.spec.has_embedding:
            if t.dim() != 1 or t.dtype != torch.int64:
                raise _err(ErrorCode.E_MALFORMED, "token_ids doit être int64 de forme [T]")
        else:
            if t.dim() != 2 or t.shape[1] != c.d_model:
                raise _err(ErrorCode.E_MALFORMED, f"residual_stream doit être [T, {c.d_model}]")
            if t.dtype != c.torch_dtype:
                raise _err(ErrorCode.E_NUMERIC_CLASS, f"dtype de frontière {t.dtype} != natif {c.torch_dtype}")
        T = t.shape[0]
        if T < 1:
            raise _err(ErrorCode.E_MALFORMED, "aucun token")
        if phase is Phase.DECODE and T != 1:
            raise _err(ErrorCode.E_MALFORMED, "DECODE exige un seul token")
        if pos + T > max_ctx:
            raise _err(ErrorCode.E_NO_CAPACITY, "contexte plein")
        if p.spec.has_embedding:
            if int(t.min()) < 0 or int(t.max()) >= c.vocab_size:
                raise _err(ErrorCode.E_MALFORMED, "token_id hors vocabulaire")
        elif not torch.isfinite(t).all():
            raise _err(ErrorCode.E_MALFORMED, "frontière NaN/Inf")
        return t

    def _run(self, p: Partition, x_in: torch.Tensor, pos: int, k: torch.Tensor, v: torch.Tensor,
             check: Callable[[int], None]) -> dict[str, torch.Tensor]:
        c = p.config
        # Copie de l'entrée : la sortie ne doit jamais aliaser le tenseur de l'appelant.
        x = p.tensors["embed_tokens.weight"][x_in] if p.spec.has_embedding else x_in.clone()
        for i, w in enumerate(p.layers):
            check(i)
            x = layer_forward(c, w, x, pos, k[i], v[i], p.cos, p.sin)
        check(len(p.layers))
        out = {"residual_stream": x}
        if p.spec.has_head:
            out["logits"] = self._head_logits(p, x)
        return out

    @staticmethod
    def _head_logits(p: Partition, x: torch.Tensor) -> torch.Tensor:
        h = rms_norm(x, p.tensors["norm.weight"], p.config.norm_eps)
        head = p.tensors["embed_tokens.weight" if p.config.tie_embeddings else "lm_head.weight"]
        return h @ head.T

    def forward(self, session_id, boundary, positions, phase):
        with self._lock:
            p = self._require()
            st = self._session(session_id)
            try:
                ph = Phase(phase)
            except ValueError:
                raise _err(ErrorCode.E_MALFORMED, f"phase invalide: {phase!r}") from None
            pos = self._check_int(positions, "positions")
            if pos != st.length:
                raise _err(ErrorCode.E_INVALID_STATE, f"position {pos} != longueur KV {st.length}")
            t = self._validate_boundary(p, boundary, ph, pos, st.max_context)
            T = t.shape[0]

            def check(i: int) -> None:
                if self._between_layers_hook is not None:
                    self._between_layers_hook(session_id, i)
                if st.cancel.is_set():
                    raise _err(ErrorCode.E_CANCELLED, "étape annulée")

            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    out = self._run(p, t, pos, st.k, st.v, check)
            except BaseException as e:
                # Retour à l'état cohérent : on efface les positions écrites par l'étape.
                st.zero_range(pos, pos + T)
                st.cancel.clear()
                if isinstance(e, P2PError):
                    raise
                if isinstance(e, Exception):
                    self._status = "error"
                    raise _err(ErrorCode.E_INTERNAL, type(e).__name__) from e
                raise
            st.length = pos + T
            st.cancel.clear()  # annulation arrivée trop tard : l'étape est terminée
            self._forward_count += 1
            self._forward_time += time.perf_counter() - t0
            return out

    def output_head(self, residual_stream, mode="logits", top_k=None):
        with self._lock:
            return self._output_head(residual_stream, mode, top_k)

    def _output_head(self, residual_stream, mode, top_k):
        p = self._require()
        c = p.config
        if not p.spec.has_head:
            raise _err(ErrorCode.E_UNSUPPORTED, "partition sans tête de sortie")
        if mode not in OUTPUT_MODES:
            raise _err(ErrorCode.E_UNSUPPORTED, f"mode de sortie non supporté: {mode!r}")
        x = residual_stream
        if not _plain_cpu(x) or x.dim() != 2 or x.shape[1] != c.d_model or x.shape[0] < 1:
            raise _err(ErrorCode.E_MALFORMED, f"residual_stream doit être [T, {c.d_model}]")
        if x.dtype != c.torch_dtype:
            raise _err(ErrorCode.E_NUMERIC_CLASS, "dtype non natif en entrée de tête")
        if mode == "topk":
            if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= c.vocab_size:
                raise _err(ErrorCode.E_MALFORMED, "top_k invalide")
        elif top_k is not None:
            raise _err(ErrorCode.E_UNSUPPORTED, "top_k réservé au mode topk")
        if not torch.isfinite(x).all():
            raise _err(ErrorCode.E_MALFORMED, "entrée NaN/Inf")
        with torch.inference_mode():
            logits = self._head_logits(p, x)
            if mode == "logits":
                return {"logits": logits}
            if mode == "greedy":
                return {"token_ids": torch.argmax(logits, dim=-1)}
            vals, idx = torch.topk(logits, top_k, dim=-1)
            # Constante de normalisation sur le vocabulaire complet (§9.5 option B).
            return {"token_ids": idx, "logits": vals, "logsumexp": torch.logsumexp(logits.float(), dim=-1)}

    # --- tests, télémétrie, capacités -----------------------------------------------------------

    def self_test(self, expected_sha256=None, *, kat_input=None):
        """KAT : entrée fixe, KV éphémère (aucune session touchée), empreinte des sorties.

        ``kat_input`` : paquet de frontière d'une référence KAT signée (``qualification``),
        validé comme toute entrée non fiable ; sinon entrée interne historique.
        """
        with self._lock:
            p = self._require()
            c = p.config
            if kat_input is not None:
                if not isinstance(kat_input, Mapping) or len(kat_input) != 1:
                    raise _err(ErrorCode.E_MALFORMED, "kat_input: un seul tenseur attendu")
                t = next(iter(kat_input.values()))
                n = t.shape[0] if isinstance(t, torch.Tensor) and t.dim() >= 1 else 0
                x = self._validate_boundary(p, kat_input, Phase.PREFILL, 0, max(1, min(n, c.max_context)))
                T = x.shape[0]
            else:
                T = min(4, c.max_context)
                if p.spec.has_embedding:
                    x = (torch.arange(T, dtype=torch.int64) * 7 + 3) % c.vocab_size
                else:
                    g = torch.Generator().manual_seed(1234)
                    x = torch.randn((T, c.d_model), generator=g, dtype=torch.float32).to(c.torch_dtype)
            shape = (len(p.layers), T, c.n_kv_heads, c.head_dim)
            k = torch.zeros(shape, dtype=c.torch_dtype)
            v = torch.zeros(shape, dtype=c.torch_dtype)
            with torch.inference_mode():
                out = self._run(p, x, 0, k, v, lambda i: None)
            digest = tensor_sha256(out)
            passed = None if expected_sha256 is None else digest == expected_sha256
            return SelfTestResult(digest, self.numerical_class(), passed,
                                  {k: v.detach().clone() for k, v in out.items()})

    def kat_class(self) -> str:
        """Classe numérique visée par les références KAT (moteur, périphérique, dtype, batch)."""
        dt = self.partition.config.dtype if self.partition else "none"
        return f"{ENGINE_NAME}-{ENGINE_VERSION}/cpu/{dt}/{BATCH_POLICY}"

    def replay_identity(self):
        """Lie le rejeu aux poids exacts, à la plage et à la classe numérique."""
        from p2pinfer.journal import ReplayIdentity
        p = self._require()
        return ReplayIdentity(p.config, p.spec, p.weights_sha256, self.numerical_class())

    def numerical_class(self) -> str:
        dt = self.partition.config.dtype if self.partition else "none"
        det = int(torch.are_deterministic_algorithms_enabled())
        return (f"{ENGINE_NAME}-{ENGINE_VERSION}/cpu/{dt}/torch-{torch.__version__}/"
                f"threads-{torch.get_num_threads()}/det-{det}/{BATCH_POLICY}")

    def telemetry_report(self):
        # Aucune donnée de contenu (prompt, token, activation) n'est rapportée.
        with self._lock:
            p = self.partition
            return {
                "partition": None if p is None else [p.spec.start, p.spec.end],
                "weights_bytes": 0 if p is None else p.weights_bytes,
                "kv_reserved_bytes": sum(s.nbytes for s in self._sessions.values()),
                "kv_used_tokens": sum(s.length for s in self._sessions.values()),
                "sessions": len(self._sessions),
                "forward_count": self._forward_count,
                "forward_time_s": self._forward_time,
                "device": "cpu",
                "temperature_c": None,
                "power_w": None,
            }

    def capabilities(self):
        p = self.partition
        return {
            "engine": f"{ENGINE_NAME}-{ENGINE_VERSION}",
            "architectures": list(SUPPORTED_ARCHITECTURES),
            "dtypes": list(SUPPORTED_DTYPES),
            "quantizations": [],
            "batch_sizes": [1],
            "phases": [ph.value for ph in Phase],
            "output_modes": list(OUTPUT_MODES),
            "devices": ["cpu"],
            "native_boundary_dtype": None if p is None else p.config.dtype,
            "boundary_tensors": None if p is None else (
                [{"name": "residual_stream", "shape": ["tokens", p.config.d_model],
                  "dtype": p.config.dtype, "role": "residual"}]),
            "numerical_class": self.numerical_class(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "kv_snapshot": True,
        }

    def health(self):
        return {"status": self._status, "loaded": self.partition is not None,
                "sessions": len(self._sessions)}
