"""Code de modèle contrôlé : petit décodeur de style Llama (CDC §9.2, §6.2).

RMSNorm, RoPE, attention GQA explicite (matmul), MLP SwiGLU, tête liée ou non.
Aucun ``trust_remote_code`` : l'architecture est codée ici et seule une liste explicite est acceptée.

L'attention est écrite à la main (matmul + softmax) plutôt qu'avec
``scaled_dot_product_attention`` : le noyau SDPA choisit son implémentation selon la forme et le
périphérique, ce qui rendrait la classe numérique dépendante du dispatch. Ici, à formes égales,
le calcul est identique bit à bit, condition du test de coupure (§9.7).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from p2pinfer.errors import EngineError, ErrorCode

ARCHITECTURE = "p2p-tiny-llama"
SUPPORTED_ARCHITECTURES = (ARCHITECTURE,)
SUPPORTED_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}

# Plafonds de validation (entrées non fiables, §0.4)
MAX_VOCAB = 1 << 20
MAX_D_MODEL = 16384
MAX_LAYERS = 512
MAX_CONTEXT = 1 << 20
MAX_ROPE_ELEMS = 1 << 26  # max_context × head_dim (tables RoPE allouées au chargement)


@dataclass(frozen=True)
class ModelConfig:
    """Configuration d'architecture (sous-ensemble du manifeste §6.3)."""

    vocab_size: int = 256
    d_model: int = 64
    n_layers: int = 6
    n_heads: int = 4
    n_kv_heads: int = 2
    ffn_dim: int = 176
    max_context: int = 128
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    dtype: str = "float32"
    architecture: str = ARCHITECTURE

    def validate(self) -> "ModelConfig":
        """Vérifie la configuration ; lève ``EngineError`` sinon."""
        if self.architecture not in SUPPORTED_ARCHITECTURES:
            raise EngineError(ErrorCode.E_UNSUPPORTED, f"architecture non supportée: {self.architecture!r}")
        if self.dtype not in SUPPORTED_DTYPES:
            raise EngineError(ErrorCode.E_UNSUPPORTED, f"dtype non supporté: {self.dtype!r}")
        ints = {
            "vocab_size": (self.vocab_size, MAX_VOCAB),
            "d_model": (self.d_model, MAX_D_MODEL),
            "n_layers": (self.n_layers, MAX_LAYERS),
            "n_heads": (self.n_heads, MAX_D_MODEL),
            "n_kv_heads": (self.n_kv_heads, MAX_D_MODEL),
            "ffn_dim": (self.ffn_dim, 8 * MAX_D_MODEL),
            "max_context": (self.max_context, MAX_CONTEXT),
        }
        for name, (val, cap) in ints.items():
            if not isinstance(val, int) or isinstance(val, bool) or not 1 <= val <= cap:
                raise EngineError(ErrorCode.E_LIMIT, f"{name} hors bornes: {val!r}")
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise EngineError(ErrorCode.E_MALFORMED, "d_model % n_heads ou n_heads % n_kv_heads non nul")
        if self.head_dim % 2:
            raise EngineError(ErrorCode.E_MALFORMED, "head_dim doit être pair (RoPE)")
        if self.max_context * self.head_dim > MAX_ROPE_ELEMS:
            raise EngineError(ErrorCode.E_LIMIT, "max_context × head_dim hors plafond")
        for name in ("rope_theta", "norm_eps"):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not (0 < val < 1e12):
                raise EngineError(ErrorCode.E_MALFORMED, f"{name} invalide: {val!r}")
        if not isinstance(self.tie_embeddings, bool):
            raise EngineError(ErrorCode.E_MALFORMED, "tie_embeddings doit être booléen")
        return self

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def torch_dtype(self) -> torch.dtype:
        return SUPPORTED_DTYPES[self.dtype]


@dataclass(frozen=True)
class PartitionSpec:
    """Plage de couches ``[start, end)`` (§6.2) et drapeaux embedding / tête."""

    start: int
    end: int
    has_embedding: bool = False
    has_head: bool = False

    def validate(self, cfg: ModelConfig) -> "PartitionSpec":
        for v in (self.start, self.end):
            if not isinstance(v, int) or isinstance(v, bool):
                raise EngineError(ErrorCode.E_MALFORMED, "bornes de partition non entières")
        if not isinstance(self.has_embedding, bool) or not isinstance(self.has_head, bool):
            raise EngineError(ErrorCode.E_MALFORMED, "drapeaux de partition non booléens")
        if not 0 <= self.start <= self.end <= cfg.n_layers:
            raise EngineError(ErrorCode.E_MALFORMED, f"plage [{self.start}, {self.end}) hors [0, {cfg.n_layers})")
        if self.start == self.end and not (self.has_embedding or self.has_head):
            raise EngineError(ErrorCode.E_MALFORMED, "partition vide")
        if self.has_embedding and self.start != 0:
            raise EngineError(ErrorCode.E_MALFORMED, "l'embedding exige start == 0")
        if self.has_head and self.end != cfg.n_layers:
            raise EngineError(ErrorCode.E_MALFORMED, "la tête exige end == n_layers")
        return self


def layer_tensor_shapes(cfg: ModelConfig, i: int) -> dict[str, tuple[int, ...]]:
    d, hd, ffn = cfg.d_model, cfg.head_dim, cfg.ffn_dim
    p = f"layers.{i}."
    return {
        p + "input_norm.weight": (d,),
        p + "attn.q_proj.weight": (cfg.n_heads * hd, d),
        p + "attn.k_proj.weight": (cfg.n_kv_heads * hd, d),
        p + "attn.v_proj.weight": (cfg.n_kv_heads * hd, d),
        p + "attn.o_proj.weight": (d, cfg.n_heads * hd),
        p + "post_norm.weight": (d,),
        p + "mlp.gate_proj.weight": (ffn, d),
        p + "mlp.up_proj.weight": (ffn, d),
        p + "mlp.down_proj.weight": (d, ffn),
    }


def partition_tensor_shapes(cfg: ModelConfig, spec: PartitionSpec) -> dict[str, tuple[int, ...]]:
    """Tenseurs requis par une partition (dépendances communes incluses : embedding lié, norme)."""
    out: dict[str, tuple[int, ...]] = {}
    emb = (cfg.vocab_size, cfg.d_model)
    if spec.has_embedding:
        out["embed_tokens.weight"] = emb
    for i in range(spec.start, spec.end):
        out.update(layer_tensor_shapes(cfg, i))
    if spec.has_head:
        out["norm.weight"] = (cfg.d_model,)
        if cfg.tie_embeddings:
            out["embed_tokens.weight"] = emb
        else:
            out["lm_head.weight"] = emb
    return out


def full_tensor_shapes(cfg: ModelConfig) -> dict[str, tuple[int, ...]]:
    return partition_tensor_shapes(cfg, PartitionSpec(0, cfg.n_layers, True, True))


def init_state_dict(cfg: ModelConfig, seed: int) -> dict[str, torch.Tensor]:
    """Poids déterministes à partir d'une graine (générés en float32 puis convertis)."""
    cfg.validate()
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    out: dict[str, torch.Tensor] = {}
    for name, shape in sorted(full_tensor_shapes(cfg).items()):
        if name.endswith("norm.weight"):
            t = 1.0 + 0.1 * torch.randn(shape, generator=g, dtype=torch.float32)
        else:
            t = torch.randn(shape, generator=g, dtype=torch.float32) * (shape[-1] ** -0.5)
        out[name] = t.to(cfg.torch_dtype)
    return out


# --- Calcul -------------------------------------------------------------------------------------


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm calculée en float32 puis ramenée au dtype natif."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


def rope_tables(cfg: ModelConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Tables cos/sin float32 [max_context, head_dim/2]."""
    hd = cfg.head_dim
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    t = torch.arange(cfg.max_context, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x : [T, H, hd] float32 ; cos/sin : [T, hd/2]. Convention « rotate half »."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


def layer_forward(
    cfg: ModelConfig,
    w: Mapping[str, torch.Tensor],
    x: torch.Tensor,
    pos: int,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Une couche décodeur. x : [T, d] ; caches : [max_ctx, Hkv, hd] mis à jour sur [pos, pos+T)."""
    T = x.shape[0]
    H, Hkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    dt = x.dtype
    h = rms_norm(x, w["input_norm.weight"], cfg.norm_eps)
    q = (h @ w["attn.q_proj.weight"].T).view(T, H, hd).float()
    k = (h @ w["attn.k_proj.weight"].T).view(T, Hkv, hd).float()
    v = (h @ w["attn.v_proj.weight"].T).view(T, Hkv, hd)
    c, s = cos[pos : pos + T], sin[pos : pos + T]
    q = apply_rope(q, c, s)
    k = apply_rope(k, c, s)
    k_cache[pos : pos + T] = k.to(dt)
    v_cache[pos : pos + T] = v
    S = pos + T
    rep = H // Hkv
    keys = k_cache[:S].float().repeat_interleave(rep, dim=1)  # [S, H, hd]
    vals = v_cache[:S].float().repeat_interleave(rep, dim=1)
    scores = torch.matmul(q.transpose(0, 1), keys.permute(1, 2, 0)) * (hd ** -0.5)  # [H, T, S]
    qi = torch.arange(T).unsqueeze(1) + pos
    kj = torch.arange(S).unsqueeze(0)
    scores = scores.masked_fill((kj > qi).unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    att = torch.matmul(probs, vals.transpose(0, 1))  # [H, T, hd]
    att = att.transpose(0, 1).reshape(T, H * hd).to(dt)
    x = x + att @ w["attn.o_proj.weight"].T
    h = rms_norm(x, w["post_norm.weight"], cfg.norm_eps)
    gate = h @ w["mlp.gate_proj.weight"].T
    up = h @ w["mlp.up_proj.weight"].T
    x = x + (torch.nn.functional.silu(gate) * up) @ w["mlp.down_proj.weight"].T
    return x
