"""Micro-lots CPU de développement à projections partagées et attention segmentée."""
import torch

from .chunks import Chunk, check
from .engine import Phase, TorchReferenceEngine
from .errors import ErrorCode
from .model import apply_rope, rms_norm


class MixedEngine(TorchReferenceEngine):
    def numerical_class(self):
        return super().numerical_class().rsplit("/", 1)[0] + "/packed-v1"

    def kat_class(self):
        return super().kat_class().rsplit("/", 1)[0] + "/packed-v1"

    @torch.inference_mode()
    def forward_batch(self, jobs):
        """Liste de couples (bloc, frontière). Les lignes annulées ne sont pas livrées."""
        with self._lock:
            part = self._require()
            cfg = part.config
            check(type(jobs) in (tuple, list) and 1 <= len(jobs) <= 256, ErrorCode.E_LIMIT)
            entries = {}
            rows = []
            total = 0
            for chunk, boundary in jobs:
                check(type(chunk) is Chunk and type(chunk.decode) is bool
                      and type(chunk.position) is int and type(chunk.count) is int)
                sid = self._check_sid(chunk.sid)
                kv = self._session(sid)
                check(sid not in entries and kv.length == chunk.position, ErrorCode.E_INVALID_STATE)
                phase = Phase.DECODE if chunk.decode else Phase.PREFILL
                data = self._validate_boundary(part, boundary, phase, kv.length, kv.max_context)
                check(data.shape[0] == chunk.count)
                total += chunk.count
                check(total <= 4096 and total * cfg.d_model <= 2**24, ErrorCode.E_LIMIT)
                check(total * cfg.ffn_dim <= 2**24, ErrorCode.E_LIMIT)
                check(cfg.d_model * (kv.length + chunk.count) <= 2**24, ErrorCode.E_LIMIT)
                if part.spec.has_head:
                    check(total * cfg.vocab_size <= 2**24, ErrorCode.E_LIMIT)
                check(cfg.n_heads * chunk.count * (kv.length+chunk.count) <= 2**26,
                      ErrorCode.E_LIMIT)
                entries[sid] = (kv, kv.length, kv.length+chunk.count)
                rows.append(data)
            try:
                x = torch.cat(rows)
                if part.spec.has_embedding:
                    x = part.tensors["embed_tokens.weight"][x]
                for i, weights in enumerate(part.layers):
                    if self._between_layers_hook:
                        for sid in entries:
                            self._between_layers_hook(sid, i)
                    x = _layer(part, i, weights, x, entries.values())
                out = {"residual_stream": x}
                if part.spec.has_head:
                    out["logits"] = self._head_logits(part, x)
                result = {}
                offset = 0
                for sid, (kv, start, end) in entries.items():
                    n = end-start
                    if not kv.cancel.is_set():
                        result[sid] = {k: v[offset:offset+n].clone() for k, v in out.items()}
                    offset += n
                for sid, (kv, start, end) in entries.items():
                    if sid in result:
                        kv.length = end
                    else:
                        kv.zero_range(start, end)
                    kv.cancel.clear()
                return result
            except BaseException:
                for kv, start, end in entries.values():
                    kv.zero_range(start, end)
                    kv.length = start
                    kv.cancel.clear()
                raise


def _layer(part, layer, w, x, segments):
    c = part.config
    heads, kv_heads, dim = c.n_heads, c.n_kv_heads, c.head_dim
    h = rms_norm(x, w["input_norm.weight"], c.norm_eps)
    q = (h @ w["attn.q_proj.weight"].T).view(-1, heads, dim).float()
    k = (h @ w["attn.k_proj.weight"].T).view(-1, kv_heads, dim).float()
    v = (h @ w["attn.v_proj.weight"].T).view(-1, kv_heads, dim)
    parts = []
    offset = 0
    for cache, start, end in segments:
        rows = slice(offset, offset+end-start)
        cos, sin = part.cos[start:end], part.sin[start:end]
        query = apply_rope(q[rows], cos, sin)
        cache.k[layer, start:end] = apply_rope(k[rows], cos, sin).to(x.dtype)
        cache.v[layer, start:end] = v[rows]
        keys = cache.k[layer, :end].float().repeat_interleave(heads//kv_heads, dim=1)
        vals = cache.v[layer, :end].float().repeat_interleave(heads//kv_heads, dim=1)
        scores = (query.transpose(0, 1) @ keys.permute(1, 2, 0)) * (dim ** -0.5)
        mask = torch.arange(end)[None, :] > torch.arange(start, end)[:, None]
        probs = torch.softmax(scores.masked_fill(mask, -torch.inf), dim=-1)
        att = probs @ vals.transpose(0, 1)
        parts.append(att.transpose(0, 1).reshape(end-start, -1).to(x.dtype))
        offset += end-start
    x = x + torch.cat(parts) @ w["attn.o_proj.weight"].T
    h = rms_norm(x, w["post_norm.weight"], c.norm_eps)
    gate = h @ w["mlp.gate_proj.weight"].T
    up = h @ w["mlp.up_proj.weight"].T
    return x + (torch.nn.functional.silu(gate) * up) @ w["mlp.down_proj.weight"].T
