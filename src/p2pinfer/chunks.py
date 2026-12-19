"""Ordonnancement local sérialisé par étage. Un seul pas en vol par session."""
from dataclasses import dataclass
from time import perf_counter

from .errors import EngineError, ErrorCode


def check(ok, code=ErrorCode.E_MALFORMED):
    if not ok:
        raise EngineError(code, "file de calcul refusée")


@dataclass(frozen=True)
class Chunk:
    sid: str
    position: int
    count: int
    decode: bool
    queued_at: float


class ChunkQueue:
    """Le producteur garde les tenseurs. Un crédit couvre un bloc jusqu'à son acquittement."""

    def __init__(self, *, credits, block, capacity=64, target_us=50000, clock=perf_counter):
        for value, maximum in ((credits, 256), (block, 4096), (capacity, 4096),
                               (target_us, 60_000_000)):
            check(type(value) is int and 1 <= value <= maximum)
        self.credits = credits
        self.block = block
        self.capacity = capacity
        self.target_us = target_us
        self.clock = clock
        self.waiting = {}
        self.flight = {}
        self.cancelled = set()

    def submit(self, sid, position, count, *, decode):
        check(type(sid) is str and 0 < len(sid) <= 128 and type(decode) is bool)
        check(type(position) is int and type(count) is int and position >= 0
              and count > 0 and position + count <= 2**31-1 and (not decode or count == 1))
        check(sid not in self.waiting and sid not in self.flight, ErrorCode.E_INVALID_STATE)
        check(len(self.waiting) + len(self.flight) < self.capacity, ErrorCode.E_BACKPRESSURE)
        self.waiting[sid] = Chunk(sid, position, count, decode, self.clock())

    def take(self, *, decode_us, prefill_us_per_token):
        """Les coûts sont des bornes p95 locales estimées, en microsecondes."""
        check(all(type(x) is int and 0 < x <= 60_000_000
                  for x in (decode_us, prefill_us_per_token)))
        selected = []
        free = self.credits - len(self.flight)
        if not free or not self.waiting:
            return ()
        # FIFO dans chaque classe. Ne jamais dépasser le budget en ajoutant un Prefill.
        for item in self.waiting.values():
            if item.decode:
                check(decode_us <= self.target_us, ErrorCode.E_NO_CAPACITY)
                if selected and (len(selected)+1) * decode_us > self.target_us:
                    break
                selected.append(item)
                if len(selected) == free:
                    break
        remaining = self.target_us - decode_us * len(selected)
        budget = min(self.target_us // 2, remaining)
        if len(selected) < free and budget >= prefill_us_per_token:
            for item in self.waiting.values():
                if not item.decode:
                    size = min(self.block, item.count, budget // prefill_us_per_token)
                    selected.append(Chunk(item.sid, item.position, size, False, item.queued_at))
                    break
        check(selected, ErrorCode.E_NO_CAPACITY)
        for chunk in selected:
            self.flight[chunk.sid] = (chunk, self.waiting.pop(chunk.sid).count)
        return tuple(selected)

    def cancel(self, sid):
        if sid in self.flight:
            self.cancelled.add(sid)
        else:
            self.waiting.pop(sid, None)

    def finish(self, chunk, *, success=True):
        """Un bloc annulé garde son crédit jusqu'au retour du calcul."""
        check(type(chunk) is Chunk and type(success) is bool)
        pair = self.flight.get(chunk.sid)
        check(pair is not None and pair[0] is chunk, ErrorCode.E_INVALID_STATE)
        del self.flight[chunk.sid]
        valid = success and chunk.sid not in self.cancelled
        self.cancelled.discard(chunk.sid)
        if valid and chunk.count < pair[1]:
            self.submit(chunk.sid, chunk.position+chunk.count, pair[1]-chunk.count, decode=False)
        return valid
