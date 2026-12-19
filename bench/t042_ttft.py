"""T-042, partie TTFT d'E6 (§9.8, §17.2) : trois codages du Prefill à 20 Mbit/s et 30 ms de RTT.

py -m bench.t042_ttft --essai    (après l'essai de bench.t042_quality)
py -m bench.t042_ttft            (après sa mesure complète, qui fournit le profil gelé)

Les deux étages sont deux fils de ce processus, reliés par un canal Noise qui traverse l'espace
réseau netem de WSL2 (bench/t068_netem.py). Le worker reste inchangé : il n'annonce que NONE.
Le second étage calcule les logits de la dernière position seulement, dans les trois modes.
"""
import argparse
import queue
import random
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import torch

from bench.m1_common import dump_compact, gpu_state
from bench.t042_quality import (CUT, LIMITS, MIXED, MODES, NAIVE, NATIVE, PARTITIONS, QUALITY, REPORT as PROFILE, ROOT,
                                SID, TOKENIZER, TRIAL_REPORT as TRIAL_PROFILE, WIDTH, encode_corpus, load_profile,
                                load_tokenizer, open_engines)
from bench.t044_http_m1 import Authority
from bench.t068_e3_m1 import Netem, wire_bytes
from p2pinfer.devmodel import tensor_bytes
from p2pinfer.engine import Phase as EnginePhase
from p2pinfer.errors import EngineError, ErrorCode, P2PError, ProtocolError
from p2pinfer.lan import _Channel
from p2pinfer.prefill_codec import MixedProfile, _size, decode_prefill, encode_prefill
from p2pinfer.protocol import Phase
from p2pinfer.worker import LOOPBACK
from scripts.test_lan_cpu import read

REPORT = ROOT / "bench" / "results" / "t042_ttft_netem.json"
CASE = {"rtt_ms": 30, "loss_percent": 0, "mbit": 20}
LENGTHS, BLOCKS, BARE_RUNS, SEED = (512, 2048), 4, 3, 42
PROMPT = "quotas.md"
HEADER, TOKEN = struct.Struct("<BI"), struct.Struct("<I")  # mode et positions, puis premier token
STEPS = ("head_ms", "encode_ms", "transfer_ms", "decode_ms", "tail_ms", "return_ms")
LOCAL = ("head_ms", "encode_ms", "decode_ms", "tail_ms")


class Counted:
    """Socket qui compte les octets remis à TCP, chiffrement Noise compris."""

    def __init__(self, sock):
        self._sock, self.sent = sock, 0

    def __getattr__(self, name):
        return getattr(self._sock, name)

    def sendall(self, data):
        self._sock.sendall(data)
        self.sent += len(data)


def pack(x, profile):
    return tensor_bytes(x) if profile is None else encode_prefill(x, profile, phase=Phase.PREFILL)


def unpack(payload, profile, rows):
    if profile is None:
        return torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(rows, WIDTH)
    return decode_prefill(payload, profile, rows=rows, phase=Phase.PREFILL)


def payload_bytes(profiles, mode, rows):
    raw, packed = _size(profiles[mode] or profiles[MIXED], rows)
    return raw if profiles[mode] is None else packed


@torch.inference_mode()
def first_token(engine, x):
    """Dernière position seulement : QwenM1Engine.forward copierait en RAM tous les logits."""
    with engine._lock:
        session = engine._sessions[SID]
        if session.length or not torch.isfinite(x).all():
            raise EngineError(ErrorCode.E_MALFORMED, "Prefill non fini ou KV non vide")
        out = engine.model.model(inputs_embeds=x.unsqueeze(0).cuda(), past_key_values=session.cache, use_cache=True)
        logits = engine.model.lm_head(out.last_hidden_state[:, -1:])[0, -1]
        if not torch.isfinite(logits).all():
            raise EngineError(ErrorCode.E_MALFORMED, "logits non finis")
        session.length = len(x)
        return int(logits.argmax())


def serve_tail(channel, engine, profiles, lengths, results, infer=first_token):
    """Second étage. La taille attendue vient du mode et de la longueur admis, jamais du pair."""
    try:
        while True:
            index, rows = HEADER.unpack(read(channel, HEADER.size))
            if index >= len(MODES) or rows not in lengths:
                raise ProtocolError(ErrorCode.E_MALFORMED, "mode ou longueur hors banc")
            mode = MODES[index]
            payload = read(channel, payload_bytes(profiles, mode, rows))
            received = time.perf_counter()
            x = unpack(payload, profiles[mode], rows)
            decoded = time.perf_counter()
            token = infer(engine, x)
            results.put((received, decoded, time.perf_counter()))
            channel.sendall(TOKEN.pack(token))
    except Exception as exc:  # rendu au fil principal, qui distingue la fermeture ordinaire
        results.put(exc)
        channel.close()


def passage(channel, head, tail, ids, mode, profiles, results):
    """TTFT du client colocalisé avec le premier étage. Les réservations de KV sont hors mesure."""
    rows, sent = len(ids), channel.sock.sent
    with ExitStack() as stack:
        for engine in (head, tail):
            engine.kv_reserve(SID, rows)
            stack.callback(engine.kv_release, SID)
        start = time.perf_counter()
        x = head.forward(SID, {"token_ids": ids}, 0, EnginePhase.PREFILL)["residual_stream"]
        computed = time.perf_counter()
        payload = pack(x, profiles[mode])
        encoded = time.perf_counter()
        try:
            channel.sendall(HEADER.pack(MODES.index(mode), rows))
            channel.sendall(payload)
            token, = TOKEN.unpack(read(channel, TOKEN.size))
            end = time.perf_counter()
        except (P2PError, OSError) as exc:
            try:
                cause = results.get(timeout=5)
            except queue.Empty:
                cause = None
            raise RuntimeError("second étage interrompu") from (cause if isinstance(cause, Exception) else exc)
        marks = (start, computed, encoded, *results.get(timeout=5), end)
    row = {name: 1000 * (b - a) for name, a, b in zip(STEPS, marks, marks[1:])}
    return dict(row, ttft_ms=1000 * (end - start), payload_bytes=len(payload), sent_bytes=channel.sock.sent - sent), token


def open_channels(front, back):
    """Négociation Noise KK simultanée des deux extrémités."""
    routes = Authority().routes
    for sock in (front, back):
        sock.settimeout(120)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(_Channel, Counted(sock), routes[i], not i) for i, sock in enumerate((front, back))]
        return [job.result() for job in jobs]


def serial_ms(size, mbit=CASE["mbit"]):
    """Durée d'émission, en-têtes TCP, IP, Ethernet et étiquettes Noise compris."""
    return (wire_bytes(HEADER.size) + wire_bytes(size) + wire_bytes(TOKEN.size)) * 8 / (mbit * 1000)


def predict(local_ms, size):
    """Calcul et conversions locaux, sérialisation et un RTT. Le démarrage lent de TCP n'y figure pas."""
    return local_ms + serial_ms(size) + CASE["rtt_ms"]


def check_link(link):
    if not (CASE["rtt_ms"] <= link["rtt_ms_median"] <= 1.1 * CASE["rtt_ms"]
            and 0.9 * CASE["mbit"] <= link["mbit_measured"] <= CASE["mbit"]):
        raise RuntimeError(f"lien simulé hors profil : {link}")
    return link


def time_criterion(profiles, mode, rows, conversion_ms):
    """Critère de temps seul du §9.8. ``prefer_mixed`` exige des seuils de qualité et un profil à canaux."""
    saved = (payload_bytes(profiles, NATIVE, rows) - payload_bytes(profiles, mode, rows)) * 8 / (CASE["mbit"] * 1000)
    return dict(conversion_ms=conversion_ms, transfer_saved_ms=saved, met=conversion_ms < saved)


def summarize(samples, forecast, same_token, profiles):
    """Une ligne par longueur et par mode. ``samples`` : {(positions, mode): passages}."""
    rows = []
    for (n, mode), runs in samples.items():
        ttft = [r["ttft_ms"] for r in runs]
        mid, native = median(ttft), median(r["ttft_ms"] for r in samples[n, NATIVE])
        row = dict(tokens=n, mode=mode, ttft_ms=ttft, ttft_median_ms=mid, ttft_range_ms=[min(ttft), max(ttft)],
                   components_median_ms={k: median(r[k] for r in runs) for k in STEPS},
                   payload_bytes=runs[0]["payload_bytes"], sent_bytes=[r["sent_bytes"] for r in runs],
                   predicted_ttft_ms=forecast[n, mode], relative_error=mid / forecast[n, mode] - 1,
                   first_token_equals_native=same_token[n, mode])
        if mode != NATIVE:
            conversion = median(r["encode_ms"] + r["decode_ms"] for r in runs)
            row.update(ttft_gain_ms=native - mid, ttft_gain=1 - mid / native,
                       time_criterion=time_criterion(profiles, mode, n, conversion))
        rows.append(row)
    return rows


def build_report(*, trial, gpu, numeric_class, profile, links, netem, packets, gpu_states, blocks, bare_runs, order,
                 rows):
    """``order`` : pour chaque bloc, indices dans ``rows`` des passages, dans leur ordre d'exécution."""
    bare, before, after = links
    return {"task": "T-042", "experiment": "E6", "part": "TTFT", "trial": trial,
            "model": "Qwen2.5-7B-Instruct", "gpu": gpu, "numeric_class": numeric_class,
            "manifest_sha256": profile.manifest_sha256, "profile_sha256": profile.digest().hex(),
            "fp16_channels": len(profile.outliers),
            "case": CASE, "link_bare": bare, "link_before": before, "link_after": after,
            "netem_kernel": netem["kernel"], "congestion_control": netem["congestion"], "packets": packets,
            "gpu_state": gpu_states, "blocks": blocks, "seed": SEED, "bare_runs": bare_runs, "order": order,
            "ttft": "des ids remis au premier étage au premier token reçu par le client colocalisé ; "
                    "réservation du KV exclue",
            "logits": "dernière position seulement, dans les trois modes",
            "forecast": "calcul et conversions sur lien nu + octets/débit + RTT, sans terme de démarrage lent TCP, "
                        "figée avant la série",
            "rows": rows, "quality": QUALITY,
            "decision": {"mode": "NONE", "reason": "qualité non évaluée ; prefer_mixed non appelé faute de seuils"},
            "limits": [*LIMITS, "lien simulé par netem dans WSL2, sans perte : ni WAN ni second hôte",
                       "connexion TCP unique et réutilisée, fenêtre héritée des passages précédents : "
                       "TTFT d'une connexion neuve non mesuré",
                       "deux fils d'un même processus, décodage mesuré sur le CPU du PC principal",
                       "Prefill en un bloc : gain non transposable à un Prefill découpé et recouvert",
                       "une médiane et une étendue par cellule, pas un p95"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("partitions", type=Path, nargs="?", default=PARTITIONS)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--profile", type=Path, help="rapport de bench.t042_quality qui porte le profil gelé")
    parser.add_argument("--distro", default="Ubuntu")
    parser.add_argument("--essai", action="store_true", help="64 tokens, un bloc, rapport non écrit par défaut")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    lengths, blocks, bare_runs = ((64,), 1, 1) if args.essai else (LENGTHS, BLOCKS, BARE_RUNS)
    dest = args.report or (None if args.essai else REPORT)
    source = args.profile or (TRIAL_PROFILE if args.essai else PROFILE)
    if not source.exists():
        parser.error(f"profil absent : {source}. Lancer d'abord bench.t042_quality.")
    ids = torch.tensor(encode_corpus(load_tokenizer(args.tokenizer), PROMPT)[:max(lengths)])
    head, tail = open_engines(args.partitions)
    profiles = {NATIVE: None, NAIVE: MixedProfile(head.fingerprint, CUT, WIDTH, ()),
                MIXED: load_profile(source, head.fingerprint, args.essai)}
    cells = [(n, mode) for n in lengths for mode in MODES]
    with ExitStack() as stack:
        netem = Netem(args.distro)
        stack.callback(netem.close)
        bare = netem.shape()
        socks = []
        for side in ("front", "back"):
            socks.append(socket.create_connection((LOOPBACK, netem.info[side]), timeout=10))
            stack.callback(socks[-1].close)
        near, far = open_channels(*socks)
        results = queue.Queue()
        threading.Thread(target=serve_tail, args=(far, tail, profiles, lengths, results), daemon=True).start()

        def run(n, mode):
            return passage(near, head, tail, ids[:n], mode, profiles, results)

        # Lien nu : chauffe, coûts locaux de la prévision et premier token de chaque mode.
        tokens, forecast = {}, {}
        for n, mode in cells:
            tokens[n, mode] = run(n, mode)[1]
            local = [run(n, mode)[0] for _ in range(bare_runs)]
            forecast[n, mode] = predict(median(sum(r[k] for k in LOCAL) for r in local),
                                        payload_bytes(profiles, mode, n))
        same_token = {(n, mode): tokens[n, mode] == tokens[n, NATIVE] for n, mode in cells}
        for (n, mode), value in forecast.items():
            print(f"Prévision figée : {n} tokens, {mode} : {value:.0f} ms.", flush=True)

        link = check_link(netem.shape(CASE))
        total = blocks * sum(serial_ms(payload_bytes(profiles, mode, n)) for n, mode in cells) / 1000
        print(f"Lien vérifié. Transferts à {CASE['mbit']} Mbit/s : au moins {total:.0f} s.", flush=True)
        before, gpu_before = netem.counters(), gpu_state()
        rng, samples, order = random.Random(SEED), {cell: [] for cell in cells}, []
        for block in range(blocks):
            order.append(rng.sample(range(len(cells)), len(cells)))
            for cell in (cells[i] for i in order[-1]):
                row, token = run(*cell)
                if token != tokens[cell]:
                    raise RuntimeError("premier token non reproductible")
                samples[cell].append(row)
            print(f"Bloc {block + 1}/{blocks} terminé.", flush=True)
        after, gpu_after = netem.counters(), gpu_state()
        link_after = check_link(netem.shape(CASE))

    rows = summarize(samples, forecast, same_token, profiles)
    report = build_report(trial=args.essai, gpu=torch.cuda.get_device_name(), numeric_class=head.numerical_class(),
                          profile=profiles[MIXED], links=(bare, link, link_after), netem=netem.info,
                          packets={k: after[k] - before[k] for k in before}, gpu_states=[gpu_before, gpu_after],
                          blocks=blocks, bare_runs=bare_runs, order=order, rows=rows)
    text = dump_compact(report)
    if dest:
        dest.write_text(text + "\n", encoding="utf-8")
    for r in rows:
        print(f"{r['tokens']} tokens, {r['mode']} : {r['ttft_median_ms']:.0f} ms, prévu {r['predicted_ttft_ms']:.0f}, "
              f"{r['payload_bytes']} octets, gain {r.get('ttft_gain_ms', 0):.0f} ms", flush=True)
    print("Qualité :", QUALITY["verdict"], "- rapport :", dest or "non écrit (essai)")


if __name__ == "__main__":
    main()
