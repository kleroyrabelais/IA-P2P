"""Profil local M1 de T-024 : Qwen2.5-7B BF16, Transformers eager épinglé.

La confiance est ancrée dans les empreintes publiées avec T-024, pas dans un
manifeste fourni par un pair. Ce profil expérimental reste strictement loopback.
Le moteur expose le sous-ensemble utilisé par StageWorker (pas de migration KV).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from p2pinfer.engine import Phase
from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.model import ARCHITECTURE, ModelConfig, PartitionSpec

CONFIG_SHA = "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c"
SHARDS = (
    (3945441440, "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7"),
    (3864726352, "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185"),
    (3864726424, "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5"),
    (3556377672, "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd"),
)
PROFILE = {"profile": "qwen2.5-7b-instruct-t024-v1", "config_sha256": CONFIG_SHA,
           "shards": SHARDS, "context": 4096, "boundary": "BF16", "batch": 1}
FINGERPRINT = hashlib.sha256(json.dumps(PROFILE, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class QwenM1Config(ModelConfig):
    vocab_size: int = 152064
    d_model: int = 3584
    n_layers: int = 28
    n_heads: int = 28
    n_kv_heads: int = 4
    ffn_dim: int = 18944
    max_context: int = 4096
    rope_theta: float = 1000000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = False
    dtype: str = "bfloat16"
    architecture: str = "qwen2.5-7b-instruct-t024"

    def validate(self):
        if self != QwenM1Config():
            raise EngineError(ErrorCode.E_UNSUPPORTED, "configuration hors profil M1")
        # Réutilise les bornes, sans déclarer Qwen compatible avec le moteur Llama.
        ModelConfig.validate(replace(self, architecture=ARCHITECTURE))
        return self


def shards(folder):
    return [Path(folder) / f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]


@contextmanager
def verified_snapshot(source: Path, size: int, digest: str):
    """Copie bornée, vérifiée, privée : les octets chargés sont ceux hachés.

    Une seule copie de shard sur disque à la fois, aucun mmap du fichier source
    après vérification (évite une substitution entre hachage et chargement).
    """
    with tempfile.TemporaryDirectory(prefix="p2pinfer-m1-") as temp:
        target = Path(temp) / "weights.safetensors"
        h = hashlib.sha256()
        with source.open("rb") as src, target.open("xb") as dst:
            if os.fstat(src.fileno()).st_size != size:
                raise EngineError(ErrorCode.E_MANIFEST_MISMATCH, "taille de shard M1 incorrecte")
            remaining = size
            while remaining:
                block = src.read(min(1 << 20, remaining))
                if not block:
                    raise EngineError(ErrorCode.E_MANIFEST_MISMATCH, "shard M1 tronqué")
                h.update(block)
                dst.write(block)
                remaining -= len(block)
            if src.read(1) or h.hexdigest() != digest:
                raise EngineError(ErrorCode.E_MANIFEST_MISMATCH, "empreinte de shard M1 incorrecte")
        yield target


def numerical_class():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise EngineError(ErrorCode.E_UNSUPPORTED, "CUDA BF16 requis pour M1")
    try:
        import transformers
    except ImportError:
        raise EngineError(ErrorCode.E_UNSUPPORTED, "installer l'extra e2 pour M1") from None
    if transformers.__version__ != "4.57.6":
        raise EngineError(ErrorCode.E_VERSION, "M1 exige transformers 4.57.6 (extra e2)")
    cc = "".join(map(str, torch.cuda.get_device_capability()))
    return (f"qwen-m1-1/cuda-{torch.version.cuda}/sm{cc}/bfloat16/torch-{torch.__version__}/"
            f"hf-{transformers.__version__}/eager/det-1/tf32-0/batch1-fixed")


def empty_stage(start, end, raw):
    """Code Qwen contrôlé ; paramètres meta avant affectation de poids vérifiés."""
    numerical_class()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise EngineError(ErrorCode.E_NUMERIC_CLASS, "CUBLAS_WORKSPACE_CONFIG requis avant CUDA")
    try:
        from transformers.models.qwen2.modeling_qwen2 import Qwen2Config, Qwen2ForCausalLM, Qwen2RotaryEmbedding
    except ImportError:
        raise EngineError(ErrorCode.E_UNSUPPORTED, "installer l'extra e2 pour M1") from None
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    hf = Qwen2Config(**{**raw, "num_hidden_layers": end - start})
    hf._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen2ForCausalLM(hf)
    if start:
        model.model.embed_tokens = torch.nn.Identity()
    if end < 28:
        model.model.norm = torch.nn.Identity()
        model.lm_head = torch.nn.Identity()
    model.model.rotary_emb = Qwen2RotaryEmbedding(hf, device="cuda")
    return model


def load_stage(folder, start, end):
    """Charge seulement [start,end), avec les mêmes formes/noyaux que T-024."""
    cfg = QwenM1Config().validate()
    PartitionSpec(start, end, start == 0, end == 28).validate(cfg)
    if start == end:
        raise EngineError(ErrorCode.E_UNSUPPORTED, "M1 exige au moins une couche")
    folder = Path(folder)
    with (folder / "config.json").open("rb") as stream:
        raw = stream.read(65537)
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA:
        raise EngineError(ErrorCode.E_MANIFEST_MISMATCH, "configuration hors profil T-024")
    from safetensors import safe_open
    model = empty_stage(start, end, json.loads(raw))
    wanted = {}
    for local, param in model.named_parameters():
        parts = local.split(".")
        if parts[:2] == ["model", "layers"]:
            parts[2] = str(start + int(parts[2]))
        wanted[".".join(parts)] = (local, param.shape)
    state = {}
    try:
        for source, (size, digest) in zip(shards(folder), SHARDS):
            with verified_snapshot(source, size, digest) as snapshot:
                with safe_open(snapshot, framework="pt", device="cpu") as shard:
                    for name in shard.keys():
                        if name not in wanted:
                            continue
                        local, shape = wanted[name]
                        view = shard.get_slice(name)
                        if local in state or view.get_shape() != list(shape) or view.get_dtype() != "BF16":
                            raise EngineError(ErrorCode.E_MANIFEST_MISMATCH, "tenseur M1 incompatible")
                        state[local] = shard.get_tensor(name).to("cuda")
        if len(state) != len(wanted):
            raise EngineError(ErrorCode.E_MANIFEST_MISMATCH, "poids M1 manquants")
        model.load_state_dict(state, assign=True)
    except torch.cuda.OutOfMemoryError:
        raise EngineError(ErrorCode.E_NO_CAPACITY, "VRAM insuffisante pour les poids M1") from None
    return model.eval()


def _cache(layers, context, device):
    from transformers.cache_utils import Cache, DynamicLayer

    class ReservedLayer(DynamicLayer):
        def __init__(self):
            super().__init__()
            self.storage = torch.zeros((2, 1, 4, context, 128), dtype=torch.bfloat16, device=device)
            self.length = 0
            self.keys, self.values = self.storage[0, :, :, :0], self.storage[1, :, :, :0]
            self.is_initialized = True

        def update(self, key_states, value_states, cache_kwargs=None):
            end = self.length + key_states.shape[-2]
            if end > context:
                raise EngineError(ErrorCode.E_LIMIT, "KV M1 hors réservation")
            self.storage[0, :, :, self.length:end].copy_(key_states)
            self.storage[1, :, :, self.length:end].copy_(value_states)
            self.length = end
            self.keys, self.values = self.storage[0, :, :, :end], self.storage[1, :, :, :end]
            # Même disposition contiguë que DynamicCache dans le témoin T-024.
            return self.keys.contiguous(), self.values.contiguous()

        def crop(self, length):
            self.storage[:, :, :, length:].zero_()
            self.length = length
            self.keys, self.values = self.storage[0, :, :, :length], self.storage[1, :, :, :length]

        def reset(self):
            self.crop(0)

    return Cache(layers=[ReservedLayer() for _ in range(layers)])


@dataclass
class _Session:
    cache: object
    context: int
    nbytes: int
    cancelled: threading.Event
    length: int = 0


class QwenM1Engine:
    """Backend du worker loopback ; réservations physiques, batch 1, aucun cast entrant."""

    def __init__(self, folder, start, end, kv_budget_bytes=1 << 30, *,
                 manifest=None, trusted_keys=None, revoked_ids=()):
        if kv_budget_bytes is None or type(kv_budget_bytes) is not int or kv_budget_bytes < 0:
            raise EngineError(ErrorCode.E_LIMIT, "budget KV M1 borné requis")
        self.cfg = QwenM1Config().validate()
        self.spec = PartitionSpec(start, end, start == 0, end == 28).validate(self.cfg)
        if manifest is None:
            if trusted_keys is not None or revoked_ids:
                raise EngineError(ErrorCode.E_UNTRUSTED, "manifeste signé manquant")
            self.model = load_stage(folder, start, end)
            self.fingerprint = FINGERPRINT
        else:
            from .qwen_signed import load_stage as load_signed_stage
            self.model, self.fingerprint = load_signed_stage(folder, start, end, manifest,
                                                            trusted_keys or {}, revoked_ids)
        self.kv_budget_bytes = kv_budget_bytes
        self._sessions = {}
        self._lock = threading.RLock()

    def numerical_class(self):
        return numerical_class()

    def replay_identity(self):
        from p2pinfer.journal import ReplayIdentity
        return ReplayIdentity(self.cfg, self.spec, self.fingerprint, self.numerical_class())

    def capabilities(self):
        return {
            "engine": "qwen-m1", "architectures": [self.cfg.architecture],
            "dtypes": [self.cfg.dtype], "quantizations": [], "batch_sizes": [1],
            "phases": [Phase.PREFILL.value, Phase.DECODE.value], "devices": ["cuda"],
            "max_context": self.cfg.max_context,
            "native_boundary_dtype": self.cfg.dtype,
            "boundary_tensors": [{"name": "residual_stream", "shape": ["tokens", self.cfg.d_model],
                                  "dtype": self.cfg.dtype, "role": "residual"}],
            "numerical_class": self.numerical_class(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "kv_truncate": True, "kv_snapshot": False,
        }

    def telemetry_report(self):
        with self._lock:
            return {
                "partition": [self.spec.start, self.spec.end], "device": "cuda",
                "weights_bytes": sum(p.numel() * p.element_size() for p in self.model.parameters()),
                "kv_reserved_bytes": sum(s.nbytes for s in self._sessions.values()),
                "kv_used_tokens": sum(s.length for s in self._sessions.values()),
                "sessions": len(self._sessions), "kv_budget_bytes": self.kv_budget_bytes,
            }

    def kv_truncate(self, session_id, position):
        """Conserve le préfixe [0, position) et la réservation initiale."""
        if type(session_id) is not str or type(position) is not int:
            raise EngineError(ErrorCode.E_MALFORMED, "session ou position KV invalide")
        with self._lock, torch.inference_mode():
            s = self._sessions.get(session_id)
            if s is None or not 0 <= position <= s.length:
                raise EngineError(ErrorCode.E_INVALID_STATE, "troncature KV hors préfixe")
            if s.cancelled.is_set():
                raise EngineError(ErrorCode.E_CANCELLED, "session annulée")
            try:
                s.cache.crop(position)
                torch.cuda.synchronize()
            except BaseException:
                # Une troncature partielle n'est pas réversible.
                s.cancelled.set()
                raise
            s.length = position

    def kv_reserve(self, session_id, max_context):
        if not isinstance(session_id, str) or not 1 <= len(session_id) <= 128:
            raise EngineError(ErrorCode.E_MALFORMED, "identifiant de session invalide")
        if type(max_context) is not int or not 1 <= max_context <= self.cfg.max_context:
            raise EngineError(ErrorCode.E_LIMIT, "contexte M1 hors bornes")
        size = (self.spec.end - self.spec.start) * max_context * 4 * 128 * 2 * 2
        with self._lock:
            if session_id in self._sessions:
                raise EngineError(ErrorCode.E_INVALID_STATE, "session déjà réservée")
            if sum(s.nbytes for s in self._sessions.values()) + size > self.kv_budget_bytes:
                raise EngineError(ErrorCode.E_NO_CAPACITY, "budget KV M1 épuisé")
            try:
                cache = _cache(self.spec.end - self.spec.start, max_context, "cuda")
            except torch.cuda.OutOfMemoryError:
                raise EngineError(ErrorCode.E_NO_CAPACITY, "VRAM insuffisante pour le KV M1") from None
            self._sessions[session_id] = _Session(cache, max_context, size, threading.Event())

    def cancel(self, session_id):
        # Ne bloque pas derrière un forward : le résultat sera abandonné après CUDA.
        session = self._sessions.get(session_id)
        if session is not None:
            session.cancelled.set()

    def kv_release(self, session_id):
        with self._lock, torch.inference_mode():
            session = self._sessions.pop(session_id, None)
            if session is None:
                raise EngineError(ErrorCode.E_INVALID_STATE, "session inconnue")
            session.cache.reset()
            torch.cuda.synchronize()

    @torch.inference_mode()
    def forward(self, session_id, boundary, positions, phase):
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None:
                raise EngineError(ErrorCode.E_INVALID_STATE, "session inconnue")
            if s.cancelled.is_set():
                raise EngineError(ErrorCode.E_CANCELLED, "session annulée")
            if type(positions) is not int or positions != s.length:
                raise EngineError(ErrorCode.E_INVALID_STATE, "position KV inattendue")
            expected = Phase.PREFILL if s.length == 0 else Phase.DECODE
            if phase != expected:
                raise EngineError(ErrorCode.E_INVALID_STATE, "phase M1 inattendue")
            name = "token_ids" if self.spec.has_embedding else "residual_stream"
            if set(boundary) != {name}:
                raise EngineError(ErrorCode.E_MALFORMED, "frontière M1 incorrecte")
            x = boundary[name]
            ndim, dtype = (1, torch.int64) if self.spec.has_embedding else (2, torch.bfloat16)
            if (not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.layout != torch.strided
                    or x.ndim != ndim or x.dtype != dtype or not x.shape[0]
                    or (ndim == 2 and x.shape[1] != self.cfg.d_model)):
                raise EngineError(ErrorCode.E_MALFORMED, "forme ou dtype de frontière M1 incorrect")
            length = x.shape[0]
            if s.length + length > s.context or (phase == Phase.DECODE and length != 1):
                raise EngineError(ErrorCode.E_LIMIT, "frontière hors contexte ou decode non unitaire")
            if (ndim == 1 and (x.min() < 0 or x.max() >= self.cfg.vocab_size)) or not torch.isfinite(x).all():
                raise EngineError(ErrorCode.E_MALFORMED, "frontière M1 hors valeurs admissibles")
            try:
                inputs = {"input_ids" if ndim == 1 else "inputs_embeds": x.unsqueeze(0).cuda()}
                out = self.model.model(**inputs, past_key_values=s.cache, use_cache=True)
                y = self.model.lm_head(out.last_hidden_state) if self.spec.has_head else out.last_hidden_state
                if not torch.isfinite(y).all():
                    raise EngineError(ErrorCode.E_MALFORMED, "sortie M1 non finie")
                result = y[0].cpu()
                if s.cancelled.is_set():
                    raise EngineError(ErrorCode.E_CANCELLED, "session annulée pendant le calcul")
                s.length += length
                return {"logits" if self.spec.has_head else "residual_stream": result}
            except BaseException as exc:
                s.cache.crop(s.length)
                torch.cuda.synchronize()
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise EngineError(ErrorCode.E_NO_CAPACITY, "VRAM insuffisante au forward M1") from None
                raise
