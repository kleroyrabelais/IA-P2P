"""T-078. Mesure appariée du retour A/D sur les deux postes Windows."""
import os
if __name__ == "__main__" and not os.getenv("P2P_T078_NATIVE"):
    os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
    os.environ["MKL_CBWR"] = "AVX2"
import argparse
import hashlib
import json
from pathlib import Path
import socket
from statistics import median
import struct
from time import perf_counter_ns as now

import torch

from p2pinfer.client_head import ClientHead, HEADER, check, required_bytes
from p2pinfer.devmodel import dev_fingerprint, dev_manifest, dev_trusted_keys, tensor_bytes, verify_for_stage
from p2pinfer.engine import Phase, TorchReferenceEngine
from p2pinfer.lan import _Channel
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict
from p2pinfer.sampling import SamplingParams, sample_option_a
from scripts.test_lan_cpu import PORT, accept, address, confirm, local_ip, pair, read

CFG = ModelConfig(dtype="bfloat16")
SEED = 78
CONTROL = struct.Struct("!QQ32s")
COUNT = 32


def stats(times):
    return dict(p50_us=median(times)/1000, p95_us=sorted(times)[(95*len(times)-1)//100]/1000)


def exercise(channel, server):
    cfg = CFG
    weights = init_state_dict(cfg, SEED)
    manifest = dev_manifest(cfg, SEED)
    keys = dev_trusted_keys()
    fp = dev_fingerprint(cfg, SEED)
    start = now()
    head = ClientHead(cfg, manifest, keys, weights, fp, required_bytes(cfg))
    load_us = (now()-start)/1000
    body = TorchReferenceEngine()
    spec = PartitionSpec(0, cfg.n_layers, True, False)
    _, verified = verify_for_stage(manifest, keys, cfg, spec, weights)
    body.load_partition(cfg, spec, verified)
    try:
        # Contrôle de classe et réponse à un vecteur fixe avant le premier Prefill.
        sid = bytes(16)
        probe = head.frame(torch.arange(cfg.d_model, dtype=cfg.torch_dtype)[None], sid, 0, 0)
        hello = (b"AD0N" if os.getenv("P2P_T078_NATIVE") else b"AD01") + head.profile + hashlib.sha256(tensor_bytes(head.logits(probe, sid, 0, 0))).digest()
        channel.sendall(hello)
        check(read(channel, len(hello)) == hello)
        result = dict(load_head_us=load_us, budget_bytes=required_bytes(cfg), clients={},
                      cpu="native" if os.getenv("P2P_T078_NATIVE") else "AVX2, no MKLDNN")
        for i, client in enumerate(("principal", "ryzen")):
            node = server != bool(i)
            for sampled in (False, True):
                session = bytes([i+1, int(sampled)]) + bytes(14)
                if node:
                    body.kv_reserve(session.hex(), cfg.max_context)
                try:
                    row = compare(channel, head, body, session, sampled, node)
                    if not node:
                        result["clients"].setdefault(client, {})["sampled" if sampled else "greedy"] = row
                finally:
                    if node:
                        body.kv_release(session.hex())
        channel.sendall(b"OK")
        check(read(channel, 2) == b"OK")
        return result
    finally:
        body.unload_partition()
        head.close()


def compare(link, head, body, sid, sampled, node):
    params = SamplingParams(seed=78, temperature=.7, top_p=.9, repetition_penalty=1.1,
                            allowed_mask=b"\xfe" * 32) if sampled else SamplingParams(temperature=0.)
    history = list(range(16))
    samples = {key: [] for key in ("A_head", "A_sample", "D_head", "D_sample", "A_roundtrip", "D_roundtrip")}
    for j in range(COUNT+2):
        pos = len(history)-1
        if node:
            ids = torch.tensor(history if not j else history[-1:])
            out = body.forward(sid.hex(), {"token_ids": ids}, pos+1-len(ids),
                               Phase.DECODE if j else Phase.PREFILL)
            x = out["residual_stream"][-1:]
        for mode in ("AD" if j % 2 else "DA"):
            tag = mode.encode() + sid + struct.pack("!II", pos, j)
            if node:
                check(read(link, len(tag)) == tag)
                if mode == "A":
                    start = now()
                    logits = head._engine.output_head(x)["logits"][0]
                    mid = now()
                    token = sample_option_a(logits, params, sid, j, history)
                    end = now()
                    link.sendall(tag + struct.pack("!I", token))
                else:
                    link.sendall(head.frame(x, sid, pos, j))
            else:
                begin = now()
                link.sendall(tag)
                if mode == "A":
                    answer = read(link, len(tag)+4)
                    check(answer[:-4] == tag)
                    token, = struct.unpack("!I", answer[-4:])
                    check(token < CFG.vocab_size)
                else:
                    frame = read(link, head.size)
                    start_d = now()
                    local = head.logits(frame, sid, pos, j)
                    mid_d = now()
                    chosen = sample_option_a(local, params, sid, j, history)
                    end_d = now()
                if j >= 2:
                    samples[mode+"_roundtrip"].append(now()-begin)
        if node:
            link.sendall(CONTROL.pack(mid-start, end-mid, hashlib.sha256(tensor_bytes(logits)).digest()))
            check(read(link, 1) == b"+")
        else:
            compute, draw, digest = CONTROL.unpack(read(link, CONTROL.size))
            if digest != hashlib.sha256(tensor_bytes(local)).digest() or token != chosen:
                raise RuntimeError(f"parité refusée au pas {j}, tirage identique={token == chosen}")
            check(max(compute, draw) < 30_000_000_000)
            if j >= 2:
                for key, t in zip(("A_head", "A_sample", "D_head", "D_sample"),
                                  (compute, draw, mid_d-start_d, end_d-mid_d)):
                    samples[key].append(t)
            link.sendall(b"+")
        history.append(token)
    if not node:
        return dict(steps=COUNT, warmup=2, logits_equal=True, tokens_equal=True,
                    A_payload=4, D_payload=head.size-HEADER.size, A_frame=len(tag)+4,
                    D_frame=head.size, **{k: stats(v) for k, v in samples.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["principal", "ryzen"])
    parser.add_argument("peer", type=address)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not os.getenv("P2P_T078_NATIVE"):
        torch.backends.mkldnn.enabled = False
    host = address(local_ip(args.peer))
    check(host != args.peer and host.split(".")[:3] == args.peer.split(".")[:3])
    server = args.role == "ryzen"

    def run(sock):
        route = pair(sock, server, confirm)
        sock.settimeout(30)
        return exercise(_Channel(sock, route, not server), server)

    if server:
        with socket.create_server((host, PORT)) as listener:
            listener.settimeout(180)
            print("Worker CPU prêt", flush=True)
            with accept(listener, args.peer) as sock:
                result = run(sock)
    else:
        with socket.create_connection((args.peer, PORT), timeout=10) as sock:
            result = run(sock)
    output = json.dumps(result, indent=2)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
