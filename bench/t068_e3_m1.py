"""T-068 : les 16 cas simulés d'E3 (§17.2) sur le M1 signé à deux étages.

py -m bench.t068_e3_m1 PARTITIONS CLES TOKENIZER --report RAPPORT

Les étages tournent sous Windows. Leur lien Noise traverse un espace réseau WSL2 où netem applique
RTT, pertes et débit (bench/t068_netem.py). La prévision est figée avant les cas : ITL médiane d'un
étalonnage sur lien nu, plus RTT, plus sérialisation des octets. Aucun cas ne sert à l'ajuster.
"""
import argparse
import itertools
import json
import math
import platform
import queue
import random
import socket
import subprocess
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from bench.t044_http_m1 import Authority
from p2pinfer.errors import P2PError
from p2pinfer.lan import AgentServer, forward_agent, serve_agent
from p2pinfer.local_api import M1Source, load_m1
from p2pinfer.pipeline_client import PipelineClient, PipelineConfig
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import LOOPBACK, launch_worker

CASES = [{"rtt_ms": r, "loss_percent": p, "mbit": b}
         for r, p, b in itertools.product((0.4, 10, 30, 60), (0, 0.5), (20, 100))]
TOLERANCE = 0.20
MSS, SEGMENT_HEADERS = 1448, 14 + 20 + 32  # Ethernet, IPv4, TCP avec horodatage
NOISE_MAX, NOISE_OVERHEAD = 65519, 18      # longueur sur deux octets et étiquette


def wire_bytes(frame):
    """Octets comptés par netem pour une trame applicative d'un envoi."""
    data = frame + NOISE_OVERHEAD * math.ceil(frame / NOISE_MAX)
    return data + SEGMENT_HEADERS * math.ceil(data / MSS)


def predict(base_itl_ms, case, frame_bytes):
    """§3.2 pour un client colocalisé : frontière à l'aller, token au retour, puis un RTT.

    Le modèle n'a pas de terme de perte : il prévoit la médiane, pas la queue.
    """
    serial = sum(wire_bytes(n) for n in frame_bytes) * 8 / (case["mbit"] * 1000)
    return base_itl_ms + case["rtt_ms"] + serial


def describe(itl_ms):
    q = [float(x) for x in np.percentile(itl_ms, [25, 50, 75, 95])]
    return {"tokens": len(itl_ms), "itl_p50_ms": q[1], "itl_p95_ms": q[3], "itl_iqr_ms": q[2] - q[0],
            "itl_mean_ms": float(np.mean(itl_ms))}


def judge(rows, base):
    """Compare chaque cas à sa prévision. Le seuil porte sur la médiane d'ITL."""
    for row in rows:
        row["relative_error"] = row["itl_p50_ms"] / row["predicted_itl_ms"] - 1
        row["network_added_ms"] = row["itl_p50_ms"] - base
        row["network_predicted_ms"] = row["predicted_itl_ms"] - base
        row["within_20_percent"] = abs(row["relative_error"]) <= TOLERANCE
    complete = [tuple(sorted(r["case"].items())) for r in rows]
    if sorted(complete) != sorted(tuple(sorted(c.items())) for c in CASES):
        return "non évalué"
    return "réussi" if all(r["within_20_percent"] for r in rows) else "échoué"


class Netem:
    def __init__(self, distro):
        path = Path(__file__).with_name("t068_netem.py").resolve()
        linux = f"/mnt/{path.drive[0].lower()}{path.as_posix()[2:]}"
        self.proc = subprocess.Popen(["wsl", "-d", distro, "-u", "root", "--exec", "python3", "-u", linux],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.info = self._reply("ready")

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put("")

    def _reply(self, event, timeout=90):
        line = self.lines.get(timeout=timeout)
        msg = json.loads(line) if line else {}
        if msg.pop("event", None) != event:
            raise RuntimeError("banc netem (WSL2, sch_netem) : " + msg.get("message", "aucune réponse"))
        return msg

    def shape(self, case=None):
        self._send({"op": "shape", "case": case or {}})
        return self._reply("shaped")

    def counters(self):
        self._send({"op": "counters"})
        return self._reply("counters")

    def _send(self, obj):
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def close(self):
        self.proc.stdin.close()  # le script supprime son espace réseau
        self.proc.wait(30)


def tail_loop(stop, address, route, port):
    """L'étage final se connecte au banc : aucun port entrant à ouvrir sous Windows."""
    while not stop.is_set():
        try:
            sock = socket.create_connection(address, timeout=10)
        except OSError:
            return
        sock.settimeout(None)
        try:
            if sock.recv(1, socket.MSG_PEEK):
                serve_agent(sock, route, port, 120.0)
        except (P2PError, OSError):
            pass  # fin ordinaire d'une série
        finally:
            sock.close()


def series(config, prompt, tokens, expected=None):
    with PipelineClient(config) as client:
        result = client.generate(prompt, tokens, SamplingParams(temperature=0.0))
    if expected is not None and result.tokens != expected:
        raise RuntimeError("sortie différente du témoin")
    m = result.metrics
    # Retirer le premier intervalle : il suit le Prefill et ses crédits.
    return result.tokens, [1000 * x for x in m.itl_s[1:]], 1000 * m.ttft_s, m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partitions", type=Path)
    parser.add_argument("trusted_keys", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--distro", default="Ubuntu")
    parser.add_argument("--tokens", type=int, default=66)
    parser.add_argument("--blocks", type=int, default=3, help="passages de chaque cas, ordre tiré à chaque bloc")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    import torch
    chat, fingerprint, numeric, extra = load_m1(M1Source(args.partitions, args.trusted_keys, args.tokenizer))
    prompt = list(range(1, 33))
    rng = random.Random(68)
    with ExitStack() as stack:
        netem = Netem(args.distro)
        stack.callback(netem.close)
        print("Banc netem prêt.", flush=True)
        authority = Authority()
        tail = launch_worker(0, 14, 28, timeout_s=600, extra_args=extra)
        stack.callback(tail.stop)
        stop = threading.Event()
        host = LOOPBACK
        threading.Thread(target=tail_loop, daemon=True,
                         args=(stop, (host, netem.info["back"]), authority.routes[1], tail.port)).start()
        stack.callback(stop.set)
        agent = AgentServer(socket.create_server((LOOPBACK, 0)),
                            lambda s: forward_agent(s, authority.routes[0], host, netem.info["front"], 120.0))
        stack.callback(agent.close)
        head = launch_worker(0, 0, 14, next_hop=agent.address, timeout_s=600, extra_args=extra)
        stack.callback(head.stop)
        config = PipelineConfig(chat.config, fingerprint, numeric, head.port, timeout_s=120,
                                privacy=authority.routes[0].profile)

        bare = netem.shape()
        expected = series(config, prompt, args.tokens)[0]  # échauffement
        calibration = []
        for _ in range(4):
            _, itl, _, full = series(config, prompt, args.tokens, expected)
            calibration += itl
        base = float(np.median(calibration))
        # Octets par token : différence entre deux longueurs de génération, Prefill exclu.
        short = series(config, prompt, args.tokens - 10)[3]
        sizes = ((full.bytes_sent_per_hop[1] - short.bytes_sent_per_hop[1]) / 10,
                 (full.bytes_received - short.bytes_received) / 10)
        predictions = {json.dumps(c): predict(base, c, sizes) for c in CASES}
        print(f"Étalonnage : {base:.1f} ms, {sizes[0]:.0f} octets à l'aller, {sizes[1]:.0f} au retour.", flush=True)

        samples = {json.dumps(c): {"itl": [], "ttft": [], "link": [], "dropped": 0, "packets": 0} for c in CASES}
        controls = []
        for block in range(args.blocks):
            for case in rng.sample(CASES, len(CASES)):
                cell = samples[json.dumps(case)]
                cell["link"].append(netem.shape(case))
                before = netem.counters()
                _, itl, ttft, _ = series(config, prompt, args.tokens, expected)
                after = netem.counters()
                cell["itl"] += itl
                cell["ttft"].append(ttft)
                for k in ("dropped", "packets"):
                    cell[k] += after[k] - before[k]
            netem.shape()
            controls.append(float(np.median(series(config, prompt, args.tokens, expected)[1])))
            print(f"Bloc {block + 1}/{args.blocks} terminé, témoin {controls[-1]:.1f} ms.", flush=True)
        stop.set()

    rows = []
    for case in CASES:
        cell = samples[json.dumps(case)]
        rates = [x["mbit_measured"] for x in cell["link"] if "mbit_measured" in x]
        rows.append({"case": case, "predicted_itl_ms": predictions[json.dumps(case)], **describe(cell["itl"]),
                     "ttft_median_ms": float(np.median(cell["ttft"])),
                     "link_rtt_ms_measured": float(np.median([x["rtt_ms_median"] for x in cell["link"]])),
                     "link_mbit_measured": float(np.median(rates)) if rates else None,
                     "packets": cell["packets"], "packets_dropped": cell["dropped"]})
    verdict = judge(rows, base)
    report = {"task": "T-068", "experiment": "E3", "model": "Qwen2.5-7B-Instruct", "profile": "M1",
              "scope": "simulated network: signed M1, two CUDA stages on one GPU, Noise agents, kernel netem in WSL2",
              "gpu": torch.cuda.get_device_name(), "numeric_class": numeric, "manifest_sha256": fingerprint,
              "os": platform.platform(), "netem_kernel": netem.info["kernel"],
              "congestion_control": netem.info["congestion"], "tokens_per_series": args.tokens, "blocks": args.blocks,
              "seed": 68, "tolerance": TOLERANCE, "frame_bytes": {"forward": sizes[0], "return": sizes[1]},
              "calibration": {**describe(calibration), "link_rtt_ms_measured": bare["rtt_ms_median"]},
              "controls_itl_p50_ms": controls, "same_tokens_in_all_series": True, "rows": rows,
              "lan_overhead_under_1_ms": "not evaluated: needs two physical hosts",
              "model_limit": "no loss term: the prediction targets the median", "verdict": verdict}
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in rows:
        print(r["case"], *(f"{k}={r[k]:.1f}" for k in ("predicted_itl_ms", "itl_p50_ms", "itl_p95_ms", "itl_mean_ms",
                                                      "link_rtt_ms_measured")),
              f"err={r['relative_error']:+.1%}", f"perdus={r['packets_dropped']}/{r['packets']}", r["link_mbit_measured"])
    print("Verdict :", verdict)


if __name__ == "__main__":
    main()
