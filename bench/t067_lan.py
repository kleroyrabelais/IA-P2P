"""T-067. Perte du coordinateur pendant une admission sur le Ryzen."""
import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import socket
import struct
from tempfile import TemporaryDirectory

from bench.e7_lan_cpu import exchange, hello, require
from p2pinfer.control import ControlVerifier, MAX_FRAME, sign_control
from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.host_quota import QuotaSpec
from p2pinfer.lan import _Channel
from p2pinfer.protocol import Frame, MessageType
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import (Link, handshake_initiator, launch_worker, local_fingerprint,
                             numeric_class, session_open_from_params)
from p2pinfer.worker_lease import WorkerSlot
from scripts.test_lan_cpu import (CUT, MODEL, PORT, accept, address, confirm,
                                  local_ip, pair, public, read)

RAM = 2 << 30
STEPS = ("reserved", "started", "opened", "confirmed", "serving")
CASES = (*STEPS, "complete")
REQUEST = (b'{"model_id":"dev","privacy_profile":"TRUSTED",'
           b'"output_option":"A","objective":"interactive"}')
RESULT = struct.Struct("!QQ??")


def trial(slot, channel, verifier, cut):
    size, = struct.unpack("!H", read(channel, 2))
    require(0 < size <= MAX_FRAME, "taille de contrôle invalide")
    frame = read(channel, size)
    body = read(channel, len(REQUEST))
    peer, _ = channel.route.check(False)
    data = verifier.verify(frame, peer, body=body)
    require(data["operation"] == "createSession" and body == REQUEST, "demande non autorisée")
    sid = data["idempotency_key"]
    require(len(sid) == 32 and all(c in "0123456789abcdef" for c in sid), "identifiant invalide")
    worker = None
    peak = 0
    reached = None
    lost = False

    def checkpoint(stage):
        nonlocal reached
        reached = stage
        require(slot.used == RAM, "réservation absente")
        channel.sendall(bytes([STEPS.index(stage)]))
        require(read(channel, 1) == b"Y", "transition refusée")
        channel.check()

    def launch():
        nonlocal worker
        worker = launch_worker(7, CUT, MODEL.n_layers, timeout_s=30,
                               quota=QuotaSpec(cpu_percent=50, ram_bytes=RAM))
        return worker

    def open_session(process):
        nonlocal peak
        link = stack.enter_context(closing(Link.connect(process.host, process.port, 10)))
        link.settimeout(10)
        handshake_initiator(link, hello())
        params = session_open_from_params(SamplingParams(temperature=0.), 64,
                                          numeric_class(MODEL, 1), local_fingerprint(MODEL, 7),
                                          privacy=channel.route.profile)
        exchange(link, Frame(MessageType.SESSION_OPEN, bytes.fromhex(sid), 1, control=params))
        status = process.kv_state(timeout_s=10)
        peak = status["kv_reserved_bytes"]
        require(status["sessions"] == 1 and peak > 0, "réservation KV absente")

    try:
        with ExitStack() as stack:
            with slot.transaction(sid, ttl=60, launch=launch, open_session=open_session,
                                  checkpoint=checkpoint):
                checkpoint("serving")
    except (P2PError, ConnectionError) as exc:
        if isinstance(exc, P2PError) and exc.code != ErrorCode.E_PEER_LOST:
            raise
        if cut == "complete" or reached != cut:
            raise
        lost = True
    require(lost == (cut != "complete"), "coupure inattendue")
    stopped = worker is None or worker.proc.poll() is not None
    require(stopped and slot.used == 0, "nettoyage incomplet")
    return RESULT.pack(peak, slot.used, worker is not None, stopped)


def coordinator(channel, cut):
    peer, _ = channel.route.check(True)
    envelope = sign_control(channel.route.identity, channel.route.network, peer, "createSession",
                            body=REQUEST, idempotency_key=os.urandom(16).hex())
    channel.sendall(struct.pack("!H", len(envelope)) + envelope + REQUEST)
    for i, stage in enumerate(STEPS):
        require(read(channel, 1) == bytes([i]), "transition inattendue")
        if stage == cut:
            return
        channel.sendall(b"Y")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["principal", "ryzen"])
    parser.add_argument("peer", type=address)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    host = address(local_ip(args.peer))
    require(host != args.peer and host.split(".")[:3] == args.peer.split(".")[:3], "LAN requis")
    server = args.role == "ryzen"
    report = {}
    with ExitStack() as resources:
        if server:
            listener = resources.enter_context(socket.create_server((host, PORT)))
            listener.settimeout(180)
            print("Worker CPU prêt", flush=True)

        def connect():
            if server:
                return accept(listener, args.peer)
            return socket.create_connection((args.peer, PORT), timeout=10, source_address=(host, 0))

        sock = resources.enter_context(connect())
        route = pair(sock, server, confirm)
        sock.settimeout(75)
        monitor = _Channel(sock, route, not server)
        if server:
            listener.settimeout(20)
            slot = WorkerSlot(RAM)
            folder = resources.enter_context(TemporaryDirectory())
            verifier = resources.enter_context(closing(ControlVerifier(
                route.network, public(route.identity), database=Path(folder) / "control.db")))
        for case in CASES:
            with connect() as conn:
                conn.settimeout(15 if server else 60)
                channel = _Channel(conn, route, not server)
                if server:
                    result = trial(slot, channel, verifier, case)
                else:
                    coordinator(channel, case)
            if server:
                monitor.sendall(result)
            else:
                kv, used, started, stopped = RESULT.unpack(read(monitor, RESULT.size))
                require(used == 0 and stopped and started == (case != "reserved")
                        and (kv > 0) == (case not in ("reserved", "started")), "bilan invalide")
                report[case] = dict(kv_open_bytes=kv, reserved_after=used,
                                    launched=started, alive_after=not stopped)
    if not server and args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Transactions terminées")


if __name__ == "__main__":
    main()
