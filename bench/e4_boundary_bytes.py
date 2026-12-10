"""E4 sur M1 (T-035, CDC v9 §2.7, §3.2 « volume de frontière », §17.2 E4).

Usage (extra e2, PyTorch CUDA) ::

    py bench/e4_boundary_bytes.py H:/LLM/models/Qwen/Qwen2.5-7B-Instruct > bench/results/e4_qwen_7b_rtx5090.json

Qwen2.5-7B est coupé en quatre étages ``[0,7) [7,14) [14,21) [21,28)`` chargés dans un seul
processus et sur un seul GPU (chargement partiel : une seule copie des poids). Chaque lien
(client → étage 0, trois frontières, retour du dernier étage) transporte une vraie trame
``p2pinfer.protocol`` sur une paire de sockets TCP loopback, avec compteurs d'octets émis et
reçus. Pour chaque lien, chaque phase et chaque taille ``n`` on publie séparément : le tenseur
principal (dtype, forme, octets par position), les tenseurs annexes, les descripteurs de trame
(en-tête, descripteurs de tenseurs, état d'échantillonnage) et les octets applicatifs
réellement transmis. Les octets IP/TCP du fil ne sont pas observables sur loopback : ils sont
**estimés** et étiquetés comme tels. Aucun token ni activation n'est publié.
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.m1_common import (QWEN_D, QWEN_LAYERS, QWEN_VOCAB, deterministic_cuda, dump_compact,  # noqa: E402
                             e2_module, gpu_state, ids_sha256, provenance, random_prompt)
from p2pinfer.errors import ErrorCode, ProtocolError  # noqa: E402
from p2pinfer.memory import activation_bytes_per_token  # noqa: E402
from p2pinfer.protocol import (DEFAULT_LIMITS, HEADER_SIZE, DType, Frame, Limits, MessageType,  # noqa: E402
                               Phase, SamplingState, encode_frame, make_recv_exact, read_frame,
                               tensor_from_array)

# Vocabulaire filaire du worker (p2pinfer.worker) : recopié pour ne pas importer le worker.
TOKEN_IDS, RESIDUAL, SAMPLED_TOKEN, PROMPT_HISTORY, HOP_STATS = 1, 2, 3, 4, 7
WIRE_NAMES = {TOKEN_IDS: "TOKEN_IDS", RESIDUAL: "RESIDUAL", SAMPLED_TOKEN: "SAMPLED_TOKEN",
              PROMPT_HISTORY: "PROMPT_HISTORY", HOP_STATS: "HOP_STATS"}
MAIN = {TOKEN_IDS, RESIDUAL, SAMPLED_TOKEN}
SAMPLING_BYTES = 24
CRC_BYTES = 4
MSS = 1460             # IPv4, Ethernet 1500, sans options TCP
IP_TCP_HEADERS = 40    # 20 IPv4 + 20 TCP
CUTS = (7, 14, 21)
ANNEX_LIMIT = 0.25     # §2.7 : annexes > 25 % du principal -> architecture hors MVP


def tensor_descriptor_bytes(rank: int) -> int:
    """Descripteur d'un tenseur dans la trame : 6 o + 8 o par dimension + 8 o de longueur."""
    return 6 + 8 * rank + 8


def max_positions_per_frame(d: int, b: int, limits: Limits = DEFAULT_LIMITS) -> int:
    """Positions d'un flux résiduel ``[n, d]`` admises dans une seule trame (``max_tensor_bytes``)."""
    return limits.max_tensor_bytes // (d * b)


def wire_estimate(frame_bytes: int, mss: int = MSS) -> int:
    """Octets IP/TCP estimés (segments pleins, sans options ni Ethernet) — **estimé**."""
    return frame_bytes + -(-frame_bytes // mss) * IP_TCP_HEADERS


def account(frame: Frame, encoded: bytes) -> dict:
    """Ventilation des octets d'une trame : principal, annexes, descripteurs, total."""
    principal = [t for t in frame.tensors if t.name_id in MAIN]
    if len(principal) != 1:
        raise ValueError("une trame de données porte exactement un tenseur principal")
    p = principal[0]
    n = p.dims[0]
    annexes = [{"name": WIRE_NAMES.get(t.name_id, str(t.name_id)), "dtype": DType(t.dtype).name,
                "dims": list(t.dims), "bytes": len(t.payload)} for t in frame.tensors if t is not p]
    payload = sum(len(t.payload) for t in frame.tensors)
    desc = {"header": HEADER_SIZE,
            "tensor_descriptors": sum(tensor_descriptor_bytes(len(t.dims)) for t in frame.tensors),
            "sampling": SAMPLING_BYTES if frame.sampling is not None else 0,
            "crc": CRC_BYTES if frame.checksum else 0}
    desc["other"] = len(encoded) - payload - sum(desc.values())
    if desc["other"] != 0:
        raise ValueError("octets de trame non attribués")
    annex_bytes = sum(a["bytes"] for a in annexes)
    return {"principal": {"name": WIRE_NAMES[p.name_id], "dtype": DType(p.dtype).name, "dims": list(p.dims),
                          "bytes": len(p.payload), "bytes_per_position": len(p.payload) // n},
            "annexes": annexes, "annex_bytes": annex_bytes,
            "annex_ratio": annex_bytes / len(p.payload),
            "descriptor_bytes": desc, "frame_bytes": len(encoded)}


def client_frame(ids: Sequence[int], step: int, pos: int, phase: Phase, seed: int,
                 history: Sequence[int] | None = None) -> Frame:
    import numpy as np

    tensors = [tensor_from_array(TOKEN_IDS, np.asarray(ids, dtype=np.int64))]
    if history is not None:
        tensors.append(tensor_from_array(PROMPT_HISTORY, np.asarray(history, dtype=np.int64)))
    return Frame(MessageType.ACTIVATION, sequence_id=step, index=pos, phase=phase, tensors=tuple(tensors),
                 sampling=SamplingState(seed, pos + len(ids) - 1, 0))


def boundary_frame(residual: Any, step: int, pos: int, phase: Phase, seed: int) -> Frame:
    """Flux résiduel ``[n, d]`` BF16 natif, sans cast ni compression (worker.py)."""
    n = residual.shape[-2]
    t = tensor_from_array(RESIDUAL, residual.reshape(n, residual.shape[-1]))
    return Frame(MessageType.ACTIVATION, sequence_id=step, index=pos, phase=phase, tensors=(t,),
                 sampling=SamplingState(seed, pos + n - 1, 0))


def return_frame(token: int, hop_stats: Sequence[Sequence[int]], step: int, pos: int, phase: Phase) -> Frame:
    import numpy as np

    return Frame(MessageType.ACTIVATION, sequence_id=step, index=pos, phase=phase,
                 tensors=(tensor_from_array(SAMPLED_TOKEN, np.asarray([token], dtype=np.int64)),
                          tensor_from_array(HOP_STATS, np.asarray(hop_stats, dtype=np.int64))))


@dataclass
class CountingLink:
    """Paire de sockets TCP loopback : envoie une trame encodée, la relit, compte les octets."""

    tx: socket.socket
    rx: socket.socket
    sent: int = 0
    received: int = 0

    @classmethod
    def open(cls) -> "CountingLink":
        family = socket.AF_INET if sys.platform == "win32" else socket.AF_UNIX
        a, b = socket.socketpair(family)
        return cls(a, b)

    def transfer(self, frame: Frame, limits: Limits = DEFAULT_LIMITS) -> tuple[Frame, bytes]:
        data = encode_frame(frame, limits)
        err: list[BaseException] = []

        def push() -> None:
            try:
                self.tx.sendall(data)
            except OSError as e:  # pragma: no cover - remonté plus bas
                err.append(e)
        t = threading.Thread(target=push, daemon=True)
        t.start()
        pull = make_recv_exact(self.rx)

        def counted(n: int) -> bytes:
            chunk = pull(n)
            self.received += len(chunk)
            return chunk
        out = read_frame(counted, limits, allowed_dtypes=frozenset({DType.BF16, DType.I64}))
        t.join()
        if err:
            raise err[0]
        self.sent += len(data)
        return out, data

    def close(self) -> None:
        self.tx.close()
        self.rx.close()


def link_row(link: str, phase: str, n: int, frame: Frame, data: bytes, got: Frame, before: tuple[int, int],
             counter: CountingLink) -> dict:
    row = {"link": link, "phase": phase, "n": n, **account(frame, data)}
    sent, received = counter.sent - before[0], counter.received - before[1]
    row["transport_app_bytes"] = {"sent": sent, "received": received}
    row["wire_bytes_estimated"] = wire_estimate(len(data))
    row["intact"] = got == frame and sent == received == len(data)
    return row


def check_rows(rows: list[dict], d: int, b: int) -> list[str]:
    """Critères E4 v9 : principal = d × b par position sur chaque frontière, annexes ≤ 25 %."""
    bad = []
    expect = activation_bytes_per_token(d, b)
    for r in rows:
        tag = f"{r['link']} {r['phase']} n={r['n']}"
        if not r["intact"]:
            bad.append(f"{tag} : trame altérée ou octets transmis ≠ trame")
        if r["principal"]["name"] == "RESIDUAL" and r["principal"]["bytes_per_position"] != expect:
            bad.append(f"{tag} : {r['principal']['bytes_per_position']} o/position ≠ d × b = {expect}")
        if r["principal"]["name"] == "RESIDUAL" and r["annex_ratio"] > ANNEX_LIMIT:
            bad.append(f"{tag} : annexes > 25 % du principal")
    return bad


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--prefill", type=int, nargs="+", default=[1, 16, 512, 2048, 4096])
    ap.add_argument("--decode-steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    cap = max_positions_per_frame(QWEN_D, 2)
    if not a.prefill or not all(1 <= n <= cap for n in a.prefill) or not 1 <= a.decode_steps <= 64:
        ap.error(f"tailles de Prefill dans [1, {cap}] et 1 à 64 pas de Decode")

    deterministic_cuda(a.seed)
    import torch
    from transformers.cache_utils import DynamicCache

    prov = provenance(a.folder)
    gpu_start = gpu_state()
    e2 = e2_module()
    bounds = (0, *CUTS, QWEN_LAYERS)
    stages = [e2.load_stage(a.folder, s, e) for s, e in zip(bounds, bounds[1:])]
    k = len(stages)
    prompt = random_prompt(max(a.prefill), QWEN_VOCAB, a.seed)
    names = ["client→s0"] + [f"s{i}→s{i + 1}" for i in range(k - 1)] + [f"s{k - 1}→client"]
    links = [CountingLink.open() for _ in names]
    rows: list[dict] = []
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            for n in a.prefill:
                caches = [DynamicCache() for _ in stages]
                ids, pos = prompt[:n], 0
                for step in range(1 + a.decode_steps):
                    phase = Phase.PREFILL if step == 0 else Phase.DECODE
                    label = phase.name.capitalize()
                    record = step <= 1  # Decode : formes identiques à chaque pas, une ligne suffit
                    hops = []
                    frame = client_frame(ids, step, pos, phase, a.seed)
                    before = (links[0].sent, links[0].received)
                    got, data = links[0].transfer(frame)
                    if record:
                        rows.append(link_row(names[0], label, len(ids), frame, data, got, before, links[0]))
                    x = torch.tensor([ids], device="cuda")
                    for i, model in enumerate(stages):
                        c0 = time.perf_counter_ns()
                        kw = {"input_ids": x} if i == 0 else {"inputs_embeds": x}
                        h = model.model(**kw, past_key_values=caches[i], use_cache=True).last_hidden_state
                        torch.cuda.synchronize()
                        hops.append([time.perf_counter_ns() - c0, 0, 0])
                        if i == k - 1:
                            token = int(model.lm_head(h[:, -1:])[0, -1].argmax())
                            break
                        frame = boundary_frame(h[0].cpu(), step, pos, phase, a.seed)
                        before = (links[i + 1].sent, links[i + 1].received)
                        got, data = links[i + 1].transfer(frame)
                        hops[-1][2] = len(data)
                        if record:
                            rows.append(link_row(names[i + 1], label, len(ids), frame, data, got, before,
                                                 links[i + 1]))
                        x = got.tensors[0]
                        from p2pinfer.protocol import tensor_to_torch
                        x = tensor_to_torch(x).to("cuda").reshape(1, len(ids), QWEN_D)
                    frame = return_frame(token, hops[::-1], step, pos, phase)
                    before = (links[-1].sent, links[-1].received)
                    got, data = links[-1].transfer(frame)
                    if record:
                        rows.append(link_row(names[-1], label, 1, frame, data, got, before, links[-1]))
                    pos += len(ids)
                    ids = [token]
        refused = None
        try:
            encode_frame(boundary_frame(torch.zeros(cap + 1, QWEN_D, dtype=torch.bfloat16), 0, 0,
                                        Phase.PREFILL, a.seed))
        except ProtocolError as e:
            refused = e.code.value
    finally:
        for link in links:
            link.close()

    bad = check_rows(rows, QWEN_D, 2)
    if refused != ErrorCode.E_LIMIT.value:
        bad.append(f"trame de {cap + 1} positions non refusée ({refused})")
    report = {
        "experiment": "E4", "task": "T-035", **prov,
        "d_model": QWEN_D, "boundary_dtype": "BF16", "b": 2, "cuts": list(CUTS), "stages": k,
        "expected_principal_bytes_per_position": activation_bytes_per_token(QWEN_D, 2),
        "prefill_sizes": a.prefill, "decode_steps": a.decode_steps, "seed": a.seed,
        "prompt": {"kind": "ids uniformes (graine)", "sha256": ids_sha256(prompt)},
        "transport": {"kind": "paire de sockets TCP loopback (AF_INET)" if sys.platform == "win32"
                      else "paire de sockets AF_UNIX", "compression": "NONE", "crc": False},
        "wire_estimate": {"status": "estimé", "method": f"trame + ceil(trame/{MSS}) × {IP_TCP_HEADERS} o "
                          "(IPv4 + TCP sans options, hors Ethernet)",
                          "reason": "octets IP non observables sur loopback ; compteurs ESTATS = admin"},
        "limits": {"max_tensor_bytes": DEFAULT_LIMITS.max_tensor_bytes, "max_positions_per_frame": cap,
                   "refused_positions": cap + 1, "refusal": refused,
                   "note": "au-delà, le Prefill doit être découpé en chunks (§3.2)"},
        "gpu_start": gpu_start, "gpu_end": gpu_state(), "elapsed_s": time.perf_counter() - t0,
        "rows": rows,
        "scope": "profil 0 : 1 processus, 1 GPU, 4 étages ; octets applicatifs mesurés sur loopback, "
                 "octets IP estimés ; pas de LAN",
        "verdict": "réussi" if not bad else "échoué", "reasons": bad,
    }
    print(dump_compact(report))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
