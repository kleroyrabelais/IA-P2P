"""T-089 : SSM diagonal synthétique mono-session sur CPU, sans historique."""
import hashlib
import math
import struct

import torch

from p2pinfer.errors import EngineError, ErrorCode

WIDTH, MODES, VOCAB = 8, 4, 32
MAX_POSITION = 65536
HEADER = struct.Struct("<4s32sI")
STATE = struct.Struct(f"<{WIDTH * MODES}f")
SNAPSHOT_BYTES = HEADER.size + STATE.size + 32


class TinySSM:
    """La position désigne la prochaine entrée. Poids fixes, état initial nul."""

    def __init__(self, seed: int = 89):
        gen = torch.Generator(device="cpu").manual_seed(seed)

        def weights(*shape):
            return torch.rand(shape, generator=gen, device="cpu", dtype=torch.float32) - 0.5

        self.embedding = weights(VOCAB, WIDTH)
        self.a = 0.75 + 0.4 * weights(WIDTH, MODES)
        self.b = weights(WIDTH, MODES)
        self.c = weights(WIDTH, MODES)
        self.head = weights(WIDTH, VOCAB)
        digest = hashlib.sha256(b"tiny-ssm-v1-cpu-f32")
        for weight in (self.embedding, self.a, self.b, self.c, self.head):
            digest.update(weight.numpy().tobytes())
        self.revision = digest.digest()
        self._state = torch.zeros_like(self.a)
        self.position = 0

    @property
    def state_bytes(self):
        return self._state.numel() * self._state.element_size()

    def step(self, token: int, position: int) -> torch.Tensor:
        if type(position) is not int or position != self.position:
            raise EngineError(ErrorCode.E_INVALID_STATE, "position inattendue")
        if position >= MAX_POSITION:
            raise EngineError(ErrorCode.E_LIMIT, "contexte épuisé")
        if type(token) is not int or not 0 <= token < VOCAB:
            raise EngineError(ErrorCode.E_MALFORMED, "entrée hors vocabulaire")
        x = self.embedding[token]
        h = self.a * self._state + self.b * x[:, None]
        logits = (x + (self.c * h).sum(dim=1)) @ self.head
        self._state = h
        self.position += 1
        return logits

    def snapshot(self) -> bytes:
        body = HEADER.pack(b"SSM1", self.revision, self.position)
        body += STATE.pack(*self._state.flatten().tolist())
        return body + hashlib.sha256(body).digest()

    def restore(self, data: bytes, expected_position: int) -> None:
        if type(data) is not bytes or len(data) != SNAPSHOT_BYTES:
            raise EngineError(ErrorCode.E_MALFORMED, "taille de sauvegarde")
        if hashlib.sha256(data[:-32]).digest() != data[-32:]:
            raise EngineError(ErrorCode.E_MALFORMED, "sauvegarde corrompue")
        magic, revision, position = HEADER.unpack_from(data)
        if magic != b"SSM1":
            raise EngineError(ErrorCode.E_VERSION, "format SSM")
        if revision != self.revision:
            raise EngineError(ErrorCode.E_MANIFEST_MISMATCH, "révision SSM")
        if position > MAX_POSITION:
            raise EngineError(ErrorCode.E_LIMIT, "contexte dépassé")
        if type(expected_position) is not int or expected_position != position:
            raise EngineError(ErrorCode.E_INVALID_STATE, "position de reprise")
        values = STATE.unpack_from(data, HEADER.size)
        # |b*x| <= 0.25 et a <= 0.95, donc |h| <= 5 (marge FP32).
        if any(not math.isfinite(v) or abs(v) > 5.001 or (position == 0 and v != 0)
               for v in values):
            raise EngineError(ErrorCode.E_MALFORMED, "état hors bornes")
        self._state = torch.tensor(values, device="cpu", dtype=torch.float32).view_as(self.a)
        self.position = position
