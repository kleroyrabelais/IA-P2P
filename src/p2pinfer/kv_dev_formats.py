"""T-090. Copies RAM locales du moteur dev FP32 par défaut, sans sérialisation."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch

from .engine import KVSnapshot
from .errors import EngineError, ErrorCode


def _own(stack, tensor):
    stack.callback(tensor.zero_)
    return tensor


def _pack(x, bits, retained, scratch):
    if bits == 32:
        return _own(retained, x.clone()), None
    limit = (1 << (bits - 1)) - 1
    work = _own(scratch, x.abs())
    scale = _own(retained, work.amax(dim=-1, keepdim=True))
    scale.div_(limit).clamp_min_(torch.finfo(x.dtype).tiny)
    work.copy_(x).div_(scale).round_().clamp_(-limit, limit).add_(limit)
    if bits == 8:
        return _own(retained, work.byte()), scale
    low = work[..., ::2]
    low.add_(work[..., 1::2], alpha=16)
    return _own(retained, low.byte()), scale


@dataclass(frozen=True)
class _Page:
    header: tuple
    bits: int
    planes: tuple

    @property
    def nbytes(self):
        return sum(t.nbytes for pair in self.planes for t in pair if t is not None)

    def restore(self, engine, sid):
        with ExitStack() as scratch:
            values = []
            for data, scale in self.planes:
                if self.bits == 32:
                    values.append(data)
                    continue
                if self.bits == 4:
                    x = _own(scratch, torch.empty((*data.shape[:-1], 16)))
                    x[..., ::2].copy_(data).remainder_(16)
                    x[..., 1::2].copy_(data).div_(16).floor_()
                else:
                    x = _own(scratch, data.float())
                values.append(x.sub_((1 << (self.bits - 1)) - 1).mul_(scale))
            engine.kv_restore(sid, KVSnapshot(*self.header, *values))


@contextmanager
def retained_page(engine, sid, bits):
    """Le moteur possède la source. Seule la page reste vivante entre les deux copies."""
    if type(bits) is not int or bits not in (4, 8, 32):
        raise EngineError(ErrorCode.E_UNSUPPORTED, "format KV dev inconnu")
    with ExitStack() as retained:
        with ExitStack() as scratch:
            snap = engine.kv_snapshot(sid)
            for x in (snap.k, snap.v):
                _own(scratch, x)
            for x in (snap.k, snap.v):
                if (x.device.type != "cpu" or x.dtype != torch.float32
                        or x.shape != (6, snap.max_context, 2, 16)
                        or not 1 <= snap.length <= snap.max_context <= 128
                        or not torch.isfinite(x).all()):
                    raise EngineError(ErrorCode.E_MALFORMED, "KV dev incompatible")
            header = (snap.partition_key, snap.numerical_class, snap.max_context, snap.length)
            planes = tuple(_pack(x, bits, retained, scratch) for x in (snap.k, snap.v))
        yield _Page(header, bits, planes)
