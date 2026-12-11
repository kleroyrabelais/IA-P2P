"""T-037 : témoin T-024 monolithe contre deux StageWorker M1 en TCP loopback.

py bench/e2_worker_qwen.py DOSSIER --cut 14
Les seuls prompts sont synthétiques. Les logits restent dans un dossier
temporaire effacé ; le résultat publié contient uniquement les métadonnées.
"""
import argparse
import json
import multiprocessing as mp
import os
import tempfile
import threading
import time
from pathlib import Path

import torch

from e2_cuda_qwen import STEPS, stage
from p2pinfer.qwen_m1 import CONFIG_SHA, FINGERPRINT, SHARDS, QwenM1Config, numerical_class, shards
from p2pinfer.protocol import Frame, MessageType, Phase, SamplingState, tensor_from_array
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import (TOKEN_IDS, Link, StageWorker, decode_token_reply, handshake_initiator,
                            make_hello, session_open_from_params)


def worker(folder, start, end, next_hop, temp, control):
    w = StageWorker(QwenM1Config(), 0, start, end, next_hop=next_hop, qwen_folder=folder,
                    timeout_s=60, plan_context=24, plan_concurrency=1)
    count = 0
    original = w.engine.forward

    def checked(*args, **kwargs):
        nonlocal count
        out = original(*args, **kwargs)
        if "logits" in out:
            bits = out["logits"].contiguous().view(torch.uint8).numpy().tobytes()
            if bits != (temp / f"{count}.bf16").read_bytes():
                raise RuntimeError(f"écart E2 au pas {count}")
        count += 1
        return out

    w.engine.forward = checked
    address = w.bind()
    threading.Thread(target=w.serve_forever, daemon=True).start()
    control.send(address)
    if not control.poll(180):
        raise RuntimeError("coordinateur de recette absent")
    control.recv()
    deadline = time.monotonic() + 15
    while w.engine._sessions and time.monotonic() < deadline:
        time.sleep(0.05)
    clean = not w.engine._sessions and w._active == 0
    control.send({"steps": count, "kv_released": clean})
    w.close()
    if not clean or count != len(STEPS):
        raise RuntimeError("recette incomplète ou réservation non rendue")


def receive(link, expected):
    while True:
        frame = link.recv()
        if frame.message_type == MessageType.ERROR:
            raise RuntimeError(str(frame.control))
        if frame.message_type == expected:
            return frame
        if frame.message_type != MessageType.CREDIT:
            raise RuntimeError("réponse inattendue")


def run(folder, cut):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    ncls = numerical_class()
    free, _ = torch.cuda.mem_get_info()
    if free < 19 * (1 << 30):
        raise RuntimeError("19 Gio de VRAM libre requis avant la recette")
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="p2pinfer-e2-worker-") as temp_name:
        temp = Path(temp_name)
        mono = ctx.Process(target=stage, args=(folder, 0, 28, None, temp))
        mono.start()
        mono.join(600)
        if mono.is_alive():
            mono.terminate()
            mono.join()
        if mono.exitcode != 0:
            raise RuntimeError("échec du témoin monolithe T-024")
        processes, controls = [], []
        try:
            next_hop = None
            for start, end in [(cut, 28), (0, cut)]:
                parent, child = ctx.Pipe()
                p = ctx.Process(target=worker, args=(folder, start, end, next_hop, temp, child))
                p.start()
                processes.append(p)
                controls.append(parent)
                child.close()
                if not parent.poll(600):
                    raise RuntimeError("worker M1 non prêt")
                next_hop = parent.recv()
            link = Link.connect(*next_hop, timeout=60)
            try:
                handshake_initiator(link, make_hello(QwenM1Config(), FINGERPRINT, ncls, 4))
                sid = bytes(range(16))
                params = SamplingParams(temperature=0.0)
                body = session_open_from_params(params, sum(STEPS), ncls, FINGERPRINT)
                link.send(Frame(MessageType.SESSION_OPEN, sid, 1, control=body))
                receive(link, MessageType.SESSION_ACK)
                ids = torch.randint(0, 152064, (sum(STEPS),), generator=torch.Generator().manual_seed(42))
                pos = 0
                for step, length in enumerate(STEPS):
                    phase = Phase.DECODE if step else Phase.PREFILL
                    link.send(Frame(MessageType.ACTIVATION, sid, step + 2, step, pos, phase,
                                    (tensor_from_array(TOKEN_IDS, ids[pos:pos + length]),),
                                    SamplingState(params.seed, step, 0)))
                    reply = receive(link, MessageType.ACTIVATION)
                    token, _ = decode_token_reply(reply, step, 152064, 2)
                    raw = bytearray((temp / f"{step}.bf16").read_bytes())
                    logits = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(length, 152064)
                    if token != int(logits[-1].argmax()):
                        raise RuntimeError("token option A différent du témoin")
                    pos += length
            finally:
                link.close()  # fermeture réelle du coordinateur : libération de tous les étages
            checks = []
            for control in reversed(controls):
                control.send("stop")
                if not control.poll(30):
                    raise RuntimeError("libération du worker non confirmée")
                checks.append(control.recv())
            for p in processes:
                p.join(30)
                if p.exitcode != 0:
                    raise RuntimeError("worker terminé en erreur")
        finally:
            for p in processes:
                if p.is_alive():
                    p.terminate()
                p.join()
            for control in controls:
                control.close()
    return {"model": "Qwen2.5-7B-Instruct", "config_sha256": CONFIG_SHA,
            "shards_sha256": {p.name: h for p, (_, h) in zip(shards(folder), SHARDS)},
            "profile_sha256": FINGERPRINT, "numeric_class": ncls,
            "gpu": torch.cuda.get_device_name(), "cut": cut, "transport": "TCP loopback StageWorker",
            "dtype": "BF16", "prefill_tokens": STEPS[0], "decode_steps": len(STEPS) - 1,
            "logits_compared": sum(STEPS) * 152064, "bit_exact": True,
            "greedy_tokens_equal": True, "workers": checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cut", type=int, default=14, choices=range(1, 28))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.folder, args.cut), indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result)
