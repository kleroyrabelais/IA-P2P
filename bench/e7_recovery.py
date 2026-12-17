"""E7 sur le profil local M1. py -m bench.e7_recovery DOSSIER --output RAPPORT"""
import argparse
import hashlib
from copy import deepcopy
from dataclasses import dataclass, replace
import json
import os
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from p2pinfer.engine import Phase
from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.journal import BoundaryJournal
from p2pinfer.protocol import Frame, MessageType, Phase as WirePhase, SamplingState, encode_frame, tensor_from_array
from p2pinfer.model import ARCHITECTURE, ModelConfig
from p2pinfer.qwen_m1 import FINGERPRINT, PROFILE, QwenM1Config, QwenM1Engine
from p2pinfer.sampling import SamplingParams, sample_option_a
from p2pinfer.session import TokenLedger


LONG_PROFILE = {**PROFILE, "profile": "e7-qwen-local-8192-v1", "context": 8192,
                "prefill": 4096, "decode": 1}
LONG_FINGERPRINT = hashlib.sha256(
    json.dumps(LONG_PROFILE, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()


@dataclass(frozen=True)
class LocalLongConfig(QwenM1Config):
    max_context: int = 8192

    def validate(self):
        if self != LocalLongConfig():
            raise EngineError(ErrorCode.E_UNSUPPORTED, "configuration hors profil E7 local")
        ModelConfig.validate(replace(self, architecture=ARCHITECTURE))
        return self


class LocalLongEngine(QwenM1Engine):
    """Poids T-024 vérifiés, sans chemin de chargement par manifeste signé."""

    def __init__(self, folder, start, end):
        super().__init__(folder, start, end)
        self.cfg = LocalLongConfig().validate()
        self.fingerprint = LONG_FINGERPRINT

    def numerical_class(self):
        return super().numerical_class() + "/e7-local-8192-v1"


def transfer(source):
    """Canal privé local. La taille de lecture vient du journal validé."""
    total = 0
    with ThreadPoolExecutor(1) as pool, ExitStack() as stack:
        tx, rx = socket.socketpair()
        for sock in (tx, rx):
            stack.enter_context(sock)
            sock.settimeout(15)

        def exchange(packet):
            nonlocal total
            sending = pool.submit(tx.sendall, packet)
            buf = bytearray(len(packet))
            view = memoryview(buf)
            while view:
                n = rx.recv_into(view)
                if not n:
                    raise EngineError(ErrorCode.E_PEER_LOST, "journal tronqué")
                view = view[n:]
            sending.result()
            total += len(buf)
            return bytes(buf)

        return source.copy_confirmed(exchange), total


def packet(sid, seq, pos, boundary):
    return encode_frame(Frame(MessageType.ACTIVATION, sid, seq + 1, seq, pos,
                              WirePhase.DECODE if seq else WirePhase.PREFILL,
                              (tensor_from_array(2, boundary["residual_stream"]),),
                              SamplingState(42, seq, 0)))


@contextmanager
def prepare(first, original, standby, n, prefill, budget):
    if not 1 <= prefill < n < original.replay_identity().config.max_context:
        raise EngineError(ErrorCode.E_LIMIT, "longueur E7 hors contexte")
    sid = bytes(range(16))
    ledger = TokenLedger()
    params = SamplingParams(temperature=0.0, seed=42)
    ids = torch.randint(0, first.replay_identity().config.vocab_size, (prefill,), generator=torch.Generator().manual_seed(42))
    with ExitStack() as stack:
        source = stack.enter_context(BoundaryJournal(original.replay_identity(), sid, n + 1, budget))
        if standby.replay_identity() != source.identity:
            raise EngineError(ErrorCode.E_NUMERIC_CLASS, "secours incompatible")
        first.kv_reserve("live", n + 1)
        stack.callback(first.kv_release, "live")
        original.kv_reserve("live", n + 1)
        try:
            for seq, pos in enumerate((0, *range(prefill, n + 1))):
                ledger.claim(seq, "original", f"op-{seq}")
                phase = Phase.DECODE if seq else Phase.PREFILL
                boundary = first.forward("live", {"token_ids": ids}, pos, phase)
                pending = packet(sid, seq, pos, boundary)
                source.append(pending)
                logits = original.forward("live", boundary, pos, phase)["logits"][-1].clone()
                token = sample_option_a(logits, params, sid, seq)
                if pos < n:
                    ledger.confirm(seq, token, f"op-{seq}")
                    source.confirm(seq)
                    ids = torch.tensor([token])
                    last_confirmed = logits
        finally:
            original.kv_release("live")

        def recover(mirror):
            return resume(source, standby, deepcopy(ledger), pending, boundary, last_confirmed,
                          logits, token, params, seq, n, mirror)

        yield recover


def resume(source, standby, ledger, pending, boundary, last_confirmed, logits, token, params, seq, n, mirror):
    sid = source.session_id
    with ExitStack() as stack:
        if mirror:
            target, size = transfer(source)
            stack.enter_context(target)
        # Miroir préparé hors chronométrage, aucune exécution sur le secours.
        start = perf_counter()
        if ledger.revoke_all() != 1 or ledger.next_index != seq:
            raise RuntimeError("opération perdue inattendue")
        ledger.claim(seq, "standby", "retry")
        selected = perf_counter()
        if not mirror:
            target, size = transfer(source)
            stack.enter_context(target)
        copied = perf_counter()
        replayed = target.replay(standby, "new")
        stack.callback(standby.kv_release, "new")
        restored = perf_counter()
        if not torch.equal(replayed["logits"][-1].view(torch.uint8), last_confirmed.view(torch.uint8)):
            raise RuntimeError("dernier pas confirmé divergent")
        if target.confirmed_position != n:
            raise RuntimeError("position de reprise incorrecte")
        target.append(pending)
        actual = standby.forward("new", boundary, target.confirmed_position, Phase.DECODE)["logits"][-1]
        new_token = sample_option_a(actual, params, sid, seq)
        if not torch.equal(actual.view(torch.uint8), logits.view(torch.uint8)) or new_token != token:
            raise RuntimeError("continuation divergente")
        if not ledger.confirm(seq, new_token, "retry") or ledger.confirm(seq, token, f"op-{seq}"):
            raise RuntimeError("doublon après réponse tardive")
        target.confirm(seq)
        if target.confirmed_position != n + 1 or ledger.next_index != seq + 1:
            raise RuntimeError("confirmation incorrecte")
        finished = perf_counter()
        return dict(transfer_s=0 if mirror else copied - selected, replay_s=restored - copied,
                    switch_s=selected - start, continuation_s=finished - restored,
                    recovery_s=finished - start,
                    prefix_bytes=size, recovery_bytes=0 if mirror else size,
                    confirmed_position=target.confirmed_position, confirmed_index=seq,
                    next_index=ledger.next_index, duplicate_ignored=True, bit_exact=True)


def trial(first, original, standby, n, mirror):
    with prepare(first, original, standby, n, n - 1, 32 << 20) as recover:
        return recover(mirror)


def run(folder, *, experimental_8k=False):
    if experimental_8k and folder is None:
        raise ValueError("dossier Qwen requis")
    if folder is None:
        from p2pinfer.engine import TorchReferenceEngine
        from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict

        torch.set_num_threads(4)
        cfg = ModelConfig(n_layers=2, d_model=16, n_heads=1, n_kv_heads=1, ffn_dim=24,
                          max_context=8192, vocab_size=256)
        weights = init_state_dict(cfg, 42)

        def stage(start):
            engine = TorchReferenceEngine(1 << 20)
            engine.load_partition(cfg, PartitionSpec(start, start + 1, start == 0, start == 1), weights)
            return engine

        first, original, standby = stage(0), stage(1), stage(1)
        return dict(experiment="E7", scope="CPU reference only, socketpair, warm standby, simulated KV loss",
                    threads=torch.get_num_threads(), partition=[1, 2], numeric_class=original.replay_identity().numeric_class,
                    fingerprint=original.replay_identity().model_fingerprint,
                    results=series(first, original, standby, (1000, 4000, 8000)))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if torch.cuda.mem_get_info()[0] < 24 << 30:
        raise RuntimeError("24 Gio libres requis")
    if experimental_8k:
        first = LocalLongEngine(folder, 0, 24)
        original = LocalLongEngine(folder, 24, 28)
        standby = LocalLongEngine(folder, 24, 28)
        # 4096 × 3584 × 2 = 28 Mio par tenseur, puis Decode unitaire obligatoire.
        prefill = LONG_PROFILE["prefill"]
        with prepare(first, original, standby, 8000, prefill, 64 << 20) as recover:
            print("Préfixe de 8 000 positions confirmé", file=sys.stderr, flush=True)
            return dict(experiment="E7", scope="experimental local unsigned, socketpair, warm standby, simulated KV loss",
                        profile=LONG_PROFILE["profile"], max_context=original.cfg.max_context,
                        fingerprint=original.fingerprint, numeric_class=original.numerical_class(),
                        partition=[24, 28], gpu=torch.cuda.get_device_name(),
                        prefill=prefill, confirmed_decode_steps=8000 - prefill,
                        shared_prefix=True, results=benchmark(8000, recover))
    first = QwenM1Engine(folder, 0, 24)
    original = QwenM1Engine(folder, 24, 28)
    standby = QwenM1Engine(folder, 24, 28)
    try:
        standby.kv_reserve("oversize", 8001)
    except EngineError as exc:
        if exc.code != ErrorCode.E_LIMIT:
            raise
    else:
        standby.kv_release("oversize")
        raise RuntimeError("profil hors limites accepté")
    return dict(experiment="E7", scope="local socketpair, warm standby, simulated KV loss",
                fingerprint=FINGERPRINT, numeric_class=original.numerical_class(), partition=[24, 28],
                gpu=torch.cuda.get_device_name(), not_evaluated={"8000": "E_LIMIT, M1 context 4096"},
                results=series(first, original, standby, (1000, 4000)))


def series(first, original, standby, lengths):
    results = []
    for n in lengths:
        def measure(mirror):
            return trial(first, original, standby, n, mirror)

        results.extend(benchmark(n, measure))
    return results


def benchmark(n, measure):
    results = []
    measure(False)
    calibration = [measure(False) for _ in range(3)]
    copy = median(r["transfer_s"] for r in calibration)
    replay = median(r["replay_s"] for r in calibration)
    pipeline = median(r["switch_s"] + r["continuation_s"] for r in calibration)
    samples = {True: [], False: []}
    for i in range(5):
        for mirror in (bool(i % 2), not bool(i % 2)):
            samples[mirror].append(measure(mirror))
        print(f"E7 n={n}, paire {i + 1}/5", file=sys.stderr, flush=True)
    for mirror, rows in samples.items():
        prediction = pipeline + replay + (0 if mirror else copy)
        observed = median(r["recovery_s"] for r in rows)
        error = abs(observed / prediction - 1)
        results.append(dict(n=n, mirror=mirror, calibration=calibration if not mirror else None,
                            samples=rows, predicted_s=prediction, median_s=observed,
                            relative_error=error, within_25pct=error <= .25))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--reference-cpu", action="store_true")
    parser.add_argument("--experimental-8k", action="store_true", help="Qwen local non signé, 8 000 positions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.reference_cpu != (args.folder is None):
        parser.error("indiquer soit DOSSIER, soit --reference-cpu")
    if args.experimental_8k and args.reference_cpu:
        parser.error("--experimental-8k exige DOSSIER Qwen")
    report = run(args.folder, experimental_8k=args.experimental_8k)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
