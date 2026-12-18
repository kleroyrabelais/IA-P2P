"""T-082. Reçu de démonstration après recalcul CPU, sans activation de crédits."""
import argparse
from contextlib import closing
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import socket
import struct
from tempfile import TemporaryDirectory
from time import perf_counter

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from bench.e7_lan_cpu import require
from p2pinfer.lan import _Channel
from p2pinfer.pipeline_client import reference_generate
from p2pinfer.receipts import Ledger, MAX_PACKET, Terms, countersign, offer
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import local_fingerprint, numeric_class
from scripts.test_lan_cpu import MODEL, PORT, accept, address, confirm, local_ip, pair, public, read


def send(channel, packet):
    channel.sendall(struct.pack("!H", len(packet)) + packet)


def receive(channel):
    size, = struct.unpack("!H", read(channel, 2))
    require(0 < size <= MAX_PACKET, "taille de reçu invalide")
    return read(channel, size)


def exercise(sock, server, db):
    route = pair(sock, server, confirm)
    sock.settimeout(45)
    channel = _Channel(sock, route, not server)
    peer, _ = route.check(not server)
    key = Ed25519PrivateKey.generate()
    channel.sendall(public(key))
    other = read(channel, 32)
    if server:
        session, secret = read(channel, 16), read(channel, 32)
        parties = public(route.identity), peer, public(key), other
    else:
        session, secret = os.urandom(16), os.urandom(32)
        channel.sendall(session + secret)
        parties = peer, public(route.identity), other, public(key)
    start = perf_counter()
    output = reference_generate(MODEL, 7, list(range(1, 17)), 32,
                                SamplingParams(temperature=0.), session)
    elapsed = round((perf_counter()-start)*1000)
    require(len(output) == 32, "calcul incomplet")
    state = sha256(route.network + bytes.fromhex(local_fingerprint(MODEL, 7))
                   + numeric_class(MODEL, 1).encode()).digest()
    commitment = hmac.digest(secret, session + struct.pack("!32I", *output), "sha256")
    terms = Terms(session, 1, *parties, "U", 1, state, commitment)
    if server:
        proposal = offer(terms, key, elapsed)
        send(channel, proposal)
        packet = receive(channel)
    else:
        packet = countersign(receive(channel), terms, key)
        send(channel, packet)
    with closing(Ledger(db)) as ledger:
        digest, created = ledger.record(packet, terms)
        require(created, "reçu déjà enregistré")
    channel.sendall(bytes.fromhex(digest))
    require(read(channel, 32) == bytes.fromhex(digest), "reçus distincts")
    with closing(Ledger(db)) as ledger:
        require(ledger.record(packet, terms) == (digest, False), "doublon")
        ledger.transition(digest, "dispute")
        audit = reference_generate(MODEL, 7, list(range(1, 17)), 32,
                                   SamplingParams(temperature=0.), session)
        require(audit == output, "audit divergent")
        ledger.transition(digest, "accept")
        require(len(ledger.redacted(digest)["history"]) == 3, "journal incomplet")
    channel.sendall(b"F")
    require(read(channel, 1) == b"F", "pair incomplet")
    return dict(bilateral=True, outputs_verified=len(output), duplicate_after_reopen="ignored",
                audit_matched=True, receipt_bytes=len(packet), credits_enabled=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["principal", "ryzen"])
    parser.add_argument("peer", type=address)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    host = address(local_ip(args.peer))
    require(host != args.peer and host.split(".")[:3] == args.peer.split(".")[:3], "LAN requis")
    with TemporaryDirectory() as folder:
        db = Path(folder) / "receipts.db"
        if args.role == "ryzen":
            with socket.create_server((host, PORT)) as listener:
                listener.settimeout(180)
                print("Worker CPU prêt", flush=True)
                with accept(listener, args.peer) as sock:
                    exercise(sock, True, db)
            print("Reçu vérifié")
        else:
            with socket.create_connection((args.peer, PORT), timeout=10) as sock:
                result = exercise(sock, False, db)
            output = json.dumps(result, indent=2)
            if args.report:
                args.report.write_text(output + "\n", encoding="utf-8")
            print(output)


if __name__ == "__main__":
    main()
