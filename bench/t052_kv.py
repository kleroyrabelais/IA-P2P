"""T-052. Décodeur à KV neuf sur la même carte, transfert privé par socketpair."""
import argparse
import json
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from p2pinfer.engine import Phase
from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.manifest import load_manifest
from p2pinfer.qwen_m1 import QwenM1Engine
from p2pinfer.sampling import SamplingParams, sample_option_a

LAYOUT = "qwen-kv-v1/bf16/layer-kv-batch-head-position-dim"
STEPS = 17


def send_layer(pool, tx, rx, source, target, n):
    """Les dimensions viennent exclusivement de la réservation locale."""
    if (source.dtype != torch.bfloat16 or target.dtype != source.dtype or source.ndim != 5
            or source.shape != target.shape or not 1 <= n <= source.shape[3] <= 4096
            or tuple(source.shape[:3]) != (2, 1, 4) or source.shape[-1] != 128):
        raise EngineError(ErrorCode.E_MALFORMED, "disposition de cache incompatible")
    cpu = source[:, :, :, :n].contiguous().to("cpu", copy=True)
    raw = memoryview(cpu.view(torch.uint8).numpy()).cast("B")
    buf = bytearray(len(raw))
    received = memoryview(buf)
    try:
        job = pool.submit(tx.sendall, raw)
        view = received
        while view:
            count = rx.recv_into(view)
            if not count:
                raise EngineError(ErrorCode.E_PEER_LOST, "cache tronqué")
            view = view[count:]
        job.result()
        restored = torch.frombuffer(buf, dtype=torch.bfloat16).view_as(cpu)
        if not torch.equal(restored.view(torch.uint8), cpu.view(torch.uint8)) or not torch.isfinite(restored).all():
            raise EngineError(ErrorCode.E_MALFORMED, "cache altéré ou non fini")
        target[:, :, :, :n].copy_(restored)
        return len(raw)
    except OSError:
        raise EngineError(ErrorCode.E_PEER_LOST, "liaison du cache interrompue") from None
    finally:
        cpu.zero_()
        buf[:] = bytes(len(buf))


@torch.inference_mode()
def handoff(engine, identity, n):
    """Transfert du préfixe confirmé vers une seconde réservation du même moteur."""
    with engine._lock, ExitStack() as stack:
        src = engine._sessions["prefill"]
        layers = src.cache.layers
        if engine.replay_identity() != identity:
            raise EngineError(ErrorCode.E_NUMERIC_CLASS, "identité incompatible")
        if (type(n) is not int or not 1 <= n < src.context or src.length != n
                or len(layers) != identity.spec.end - identity.spec.start
                or any(layer.length != n for layer in layers)):
            raise EngineError(ErrorCode.E_INVALID_STATE, "préfixe incohérent")
        engine.kv_reserve("decode", src.context)
        try:
            dst = engine._sessions["decode"]
            pool = stack.enter_context(ThreadPoolExecutor(1))
            tx, rx = socket.socketpair()
            for sock in (tx, rx):
                stack.enter_context(sock)
                sock.settimeout(10)
            size = 0
            for source, target in zip(layers, dst.cache.layers, strict=True):
                if src.cancelled.is_set() or dst.cancelled.is_set():
                    raise EngineError(ErrorCode.E_CANCELLED, "transfert annulé")
                size += send_layer(pool, tx, rx, source.storage, target.storage, n)
                target.crop(n)
            dst.length = n
            torch.cuda.synchronize()
            return size
        except BaseException:
            engine.kv_release("decode")
            raise


def trial(engine, prompt, split):
    n = len(prompt)
    identity = engine.replay_identity()
    params = SamplingParams(temperature=0.0, seed=42)
    sid = bytes(range(16))
    generated, times, outputs = [], [], []
    copied = 0
    transfer = 0.0
    active = "prefill"
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    engine.kv_reserve(active, n + STEPS - 1)
    try:
        for i in range(STEPS):
            x = prompt if not i else torch.tensor([generated[-1]])
            out = engine.forward(active, {"token_ids": x}, 0 if not i else n + i - 1,
                                 Phase.DECODE if i else Phase.PREFILL)
            logits = out["logits"][-1].clone()
            del out
            generated.append(sample_option_a(logits, params, sid, i))
            outputs.append(logits.view(torch.uint8))
            times.append(perf_counter())
            if i == 0 and split:
                copied = handoff(engine, identity, n)
                active = "decode"
                engine.kv_release("prefill")
                transfer = perf_counter() - times[0]
        peak = torch.cuda.max_memory_allocated()
    finally:
        engine.kv_release(active)
    return dict(ttft_ms=1000*(times[0]-start), first_itl_ms=1000*(times[1]-times[0]),
                steady_itl_ms=1000*median(b-a for a, b in zip(times[1:], times[2:])),
                end_ms=1000*(times[-1]-start), transfer_ms=transfer*1000,
                kv_bytes=copied, peak_allocated_bytes=peak), generated, torch.stack(outputs)


def run(folder):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if torch.cuda.mem_get_info()[0] < 23 << 30:
        raise RuntimeError("23 Gio libres requis")
    keys = json.loads((folder / "trusted-keys.json").read_bytes())
    engine = QwenM1Engine(folder, 0, 28, manifest=load_manifest((folder / "manifest.json").read_bytes()),
                          trusted_keys={k: bytes.fromhex(v) for k, v in keys.items()})
    results = []
    for n in (128, 512, 2048):
        prompt = torch.randint(0, engine.cfg.vocab_size, (n,), generator=torch.Generator().manual_seed(42))
        ref = trial(engine, prompt, False)
        rows = {False: [], True: []}
        for rep in range(7):
            for split in (bool(rep % 2), not bool(rep % 2)):
                row, generated, logits = trial(engine, prompt, split)
                if (generated != ref[1] or not torch.equal(logits, ref[2]) or engine._sessions
                        or row["kv_bytes"] != (n * 28 * 2048 if split else 0)):
                    raise RuntimeError("reprise, taille KV ou libération incorrecte")
                if rep:
                    rows[split].append(row)
        for split, samples in rows.items():
            results.append(dict(context=n, split=split, samples=samples,
                                medians={k: median(s[k] for s in samples) for k in samples[0]}))
    return dict(task="T-052", scope="one GPU, shared signed weights, separate KV sessions, socketpair",
                manifest_sha256=engine.fingerprint, gpu=torch.cuda.get_device_name(), layout=LAYOUT,
                numeric_class=engine.numerical_class(), generated_count=STEPS, bit_exact_last_logits=True,
                sessions_released=True, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.folder)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([r["medians"] for r in report["results"]]))
