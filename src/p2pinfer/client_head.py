"""Option D pour le modèle dev signé, sur un canal déjà authentifié."""
import hashlib
import struct

import torch

from .devmodel import tensor_bytes, verify_for_stage
from .engine import TorchReferenceEngine
from .errors import ErrorCode, ProtocolError
from .model import PartitionSpec
from .sampling import sample_option_a

HEADER = struct.Struct("!4s16sII")


def check(ok, code=ErrorCode.E_MALFORMED):
    if not ok:
        raise ProtocolError(code, "option D refusée")


def required_bytes(cfg):
    """Poids et enveloppe de travail par ligne, hors runtime et modèle source."""
    cfg.validate()
    item = cfg.torch_dtype.itemsize
    return (cfg.vocab_size + 1) * cfg.d_model * item + 64 * cfg.vocab_size + 32 * cfg.d_model


class ClientHead:
    def __init__(self, cfg, manifest, trusted, weights, expected, budget, *, revoked=()):
        check(type(budget) is int and budget >= required_bytes(cfg), ErrorCode.E_NO_CAPACITY)
        spec = PartitionSpec(cfg.n_layers, cfg.n_layers, has_head=True)
        fp, verified = verify_for_stage(manifest, trusted, cfg, spec, weights, revoked_ids=revoked)
        check(fp == expected, ErrorCode.E_MANIFEST_MISMATCH)
        self._engine = TorchReferenceEngine()
        self._engine.load_partition(cfg, spec, verified)
        self.cfg = cfg
        self.size = HEADER.size + cfg.d_model * cfg.torch_dtype.itemsize
        self.profile = hashlib.sha256(b"dev/D1\0" + fp.encode() + self._engine.kat_class().encode()).digest()

    def frame(self, x, session, position, index):
        check(type(x) is torch.Tensor and x.shape == (1, self.cfg.d_model)
              and x.layout == torch.strided and x.device.type == "cpu"
              and x.dtype == self.cfg.torch_dtype and bool(torch.isfinite(x).all()))
        return self._header(session, position, index) + tensor_bytes(x)

    def _header(self, session, position, index):
        check(type(session) is bytes and len(session) == 16 and type(position) is int
              and type(index) is int and 0 <= index <= position < self.cfg.max_context)
        return HEADER.pack(b"DEV1", session, position, index)

    def logits(self, frame, session, position, index):
        check(type(frame) is bytes and len(frame) == self.size)
        check(frame[:HEADER.size] == self._header(session, position, index), ErrorCode.E_INVALID_STATE)
        x = torch.frombuffer(bytearray(frame[HEADER.size:]), dtype=self.cfg.torch_dtype)
        out = self._engine.output_head(x.unsqueeze(0))["logits"][0]
        check(bool(torch.isfinite(out).all()))
        return out

    def sample(self, frame, session, position, index, params, history):
        check(len(history) == position + 1, ErrorCode.E_INVALID_STATE)
        return sample_option_a(self.logits(frame, session, position, index), params, session, index, history)

    def close(self):
        self._engine.unload_partition()
