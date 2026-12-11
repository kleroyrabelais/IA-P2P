"""T-049 : rejeu local M1 sur une session KV neuve, mêmes poids résidents.

py bench/journal_qwen.py DOSSIER --output bench/results/journal_qwen_rtx5090.json
Cette recette ne mesure ni transfert réseau ni chargement d'un remplaçant froid.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from p2pinfer.engine import Phase as EnginePhase
from p2pinfer.journal import BoundaryJournal
from p2pinfer.protocol import Frame, MessageType, Phase, SamplingState, encode_frame, tensor_from_array
from p2pinfer.qwen_m1 import FINGERPRINT, QwenM1Engine, numerical_class


def run(folder):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    ncls = numerical_class()
    free, _ = torch.cuda.mem_get_info()
    if free < 19 * (1 << 30):
        raise RuntimeError("19 Gio de VRAM libre requis")
    first = QwenM1Engine(folder, 0, 14)
    last = QwenM1Engine(folder, 14, 28)
    ids = torch.randint(0, 152064, (24,), generator=torch.Generator().manual_seed(42))
    expected = []
    steps = (16,) + (1,) * 8
    journal = BoundaryJournal(last.replay_identity(), bytes(range(16)), 24, 1 << 20)
    active = []
    try:
        for engine in (first, last):
            engine.kv_reserve("original", 24)
            active.append((engine, "original"))
        pos = 0
        for seq, length in enumerate(steps):
            phase = EnginePhase.DECODE if seq else EnginePhase.PREFILL
            boundary = first.forward("original", {"token_ids": ids[pos:pos + length]}, pos, phase)
            packet = encode_frame(Frame(MessageType.ACTIVATION, journal.session_id, seq + 1, seq, pos,
                                         Phase.DECODE if seq else Phase.PREFILL,
                                         (tensor_from_array(2, boundary["residual_stream"]),),
                                         SamplingState(42, seq, 0)))
            journal.append(packet)
            expected.append(last.forward("original", boundary, pos, phase)["logits"])
            if seq < len(steps) - 1:
                journal.confirm(seq)
            pos += length
        confirmed_position, used = journal.confirmed_position, journal.used_bytes
        last.kv_release("original")
        active.remove((last, "original"))
        original_forward = last.forward
        checked = 0

        def verify(*a, **kw):
            nonlocal checked
            out = original_forward(*a, **kw)
            if not torch.equal(out["logits"].view(torch.uint8), expected[checked].view(torch.uint8)):
                raise RuntimeError(f"écart de rejeu au pas {checked}")
            checked += 1
            return out

        last.forward = verify
        start = time.perf_counter()
        journal.replay(last, "restored")
        replay_s = time.perf_counter() - start
        active.append((last, "restored"))
        if checked != 8 or confirmed_position != 23:
            raise RuntimeError("suffixe non confirmé rejoué")
        last.forward("restored", boundary, confirmed_position, EnginePhase.DECODE)
        if checked != 9:
            raise RuntimeError("continuation non vérifiée")
    finally:
        journal.close()
        for engine, sid in active:
            engine.kv_release(sid)
    if any(journal._data) or first._sessions or last._sessions:
        raise RuntimeError("effacement incomplet")
    return {"model": "Qwen2.5-7B-Instruct", "profile_sha256": FINGERPRINT,
            "numeric_class": ncls, "gpu": torch.cuda.get_device_name(), "partition": [14, 28],
            "scope": "local replay, resident weights, fresh KV session", "prefill_tokens": 16,
            "confirmed_position": confirmed_position, "replayed_entries": 8,
            "pending_entries_excluded": 1, "continuation_steps": 1,
            "logits_compared": 24 * 152064, "bit_exact": True,
            "journal_budget_bytes": journal.max_bytes, "journal_used_bytes": used,
            "replay_s": replay_s, "journal_zeroed": True, "kv_released": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.folder), indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result)
