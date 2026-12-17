"""T-043 : perte réelle de l'étage final M1 signé, trois workers sur une carte."""
import argparse
import json
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path

import torch

from bench.e7_lan_cpu import (COUNT, LOSS, PROMPT_LEN, Recovery, T, exchange, interrupt,
                              receive, require)
from p2pinfer.journal import BoundaryJournal, ReplayIdentity
from p2pinfer.lan import connect_agent
from p2pinfer.manifest import load_manifest
from p2pinfer.model import PartitionSpec
from p2pinfer.pipeline_client import PipelineClient, PipelineConfig
from p2pinfer.qwen_m1 import QwenM1Config, numerical_class
from p2pinfer.qwen_signed import validate
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import Link, handshake_initiator, handshake_responder, launch_worker, make_hello
from scripts.test_lan_cpu import pair

CUT = 24


def routes(pool):
    # Le canal de provisionnement privé n'est jamais exposé au réseau.
    a, b = socket.socketpair()
    with a, b:
        future = pool.submit(pair, b, True, lambda _: True)
        client = pair(a, False, lambda _: True)
        server = future.result(5)
    require(client.peer == server.certificate and client.certificate == server.peer, "paire incorrecte")
    return client, server


def run(folder):
    folder = folder.resolve()
    cfg = QwenM1Config()
    mp, kp = folder / "manifest.json", folder / "trusted-keys.json"
    manifest = load_manifest(mp.read_bytes())
    keys = {k: bytes.fromhex(v) for k, v in json.loads(kp.read_bytes()).items()}
    digest, _ = validate(manifest, keys, CUT, cfg.n_layers)
    cls = numerical_class()
    if torch.cuda.mem_get_info()[0] < 24 << 30:
        raise RuntimeError("24 Gio de VRAM libre requis")
    greeting = make_hello(cfg, digest, cls, 1)
    identity = ReplayIdentity(cfg, PartitionSpec(CUT, cfg.n_layers, False, True), digest, cls)
    args = ("--qwen-partitions", str(folder), "--manifest", str(mp), "--trusted-keys", str(kp),
            "--plan-context", str(PROMPT_LEN + COUNT - 1), "--plan-concurrency", "1")

    def launch(start, end, nxt=None):
        return launch_worker(0, start, end, extra_args=args, next_hop=nxt, timeout_s=600)

    def pipeline(worker, profile):
        return PipelineClient(PipelineConfig(cfg, digest, cls, worker.port, timeout_s=90, privacy=profile))

    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(2))
        client, server = routes(pool)
        mono = launch(0, cfg.n_layers)
        try:
            with pipeline(mono, client.profile) as pipe:
                reference = pipe.generate(list(range(1, PROMPT_LEN + 1)), COUNT,
                                          SamplingParams(temperature=0.0)).tokens
        finally:
            mono.stop()
        listeners = [stack.enter_context(socket.create_server(("127.0.0.1", 0))) for _ in range(2)]
        front, back = listeners
        for listener in listeners:
            listener.settimeout(30)
        original = launch(CUT, cfg.n_layers)
        stack.callback(original.stop)
        spare = launch(CUT, cfg.n_layers)
        stack.callback(spare.stop)
        first = launch(0, CUT, front.getsockname())
        stack.callback(first.stop)
        test = Recovery(cfg)

        def drop():
            with back.accept()[0] as sock:
                interrupt(sock, server, original, greeting=greeting, vocab_size=cfg.vocab_size)

        def bridge():
            with ExitStack() as links:
                up = links.enter_context(closing(Link(front.accept()[0])))
                up.settimeout(60)
                remote = links.enter_context(closing(connect_agent(client, *back.getsockname(), 60, client.profile)))
                local = links.enter_context(closing(Link.connect(spare.host, spare.port, 60)))
                local.settimeout(60)
                handshake_initiator(local, greeting)
                handshake_responder(up, greeting, lambda: handshake_initiator(remote, greeting))
                opening = receive(up, T.SESSION_OPEN)
                require(opening.control.privacy is client.profile, "profil incohérent")
                journal = links.enter_context(BoundaryJournal(identity, opening.session_id,
                                                              opening.control.max_context, 1 << 20))
                up.send(exchange(remote, opening))
                test._run(up, remote, local, opening, journal)
            require(not any(journal._data), "journal non effacé")

        fault, relay = pool.submit(drop), pool.submit(bridge)
        with pipeline(first, client.profile) as pipe:
            result = test.generate(pipe, reference)
        relay.result(30)
        fault.result(30)
        require(original.proc.poll() is not None, "étage encore actif")
        return dict(task="T-043", scope="signed Qwen M1 BF16, Noise loopback, warm local standby",
                    gpu=torch.cuda.get_device_name(), numeric_class=cls, manifest_sha256=digest,
                    partition=[CUT, cfg.n_layers], withheld_index=LOSS, worker_stopped=True,
                    journal_zeroed=True, prompt_length=PROMPT_LEN, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.folder)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
