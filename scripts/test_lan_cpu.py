"""T-038, essai ponctuel sur deux PC personnels Windows. Aucune clé persistée."""
import argparse
import hashlib
import ipaddress
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from statistics import median

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.host_quota import QuotaSpec
from p2pinfer.lan import (Route, MEMBER, CONTRIBUTOR, DAY, issue, revoke_list,
                          serve_agent, forward_agent)
from p2pinfer.model import ModelConfig
from p2pinfer.pipeline_client import PipelineConfig, PipelineClient, reference_generate
from p2pinfer.protocol import PrivacyProfile
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import launch_worker

MODEL = ModelConfig()
PORT = 49381
CUT = 3
PRIVATE = tuple(map(ipaddress.ip_network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))


def address(value):
    ip = ipaddress.IPv4Address(value)
    if not any(ip in net for net in PRIVATE):
        raise argparse.ArgumentTypeError("adresse IPv4 privée du LAN requise")
    return str(ip)


def local_ip(peer):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((peer, PORT))
        return probe.getsockname()[0]


def public(key):
    return key.public_key().public_bytes_raw()


def read(sock, count):
    data = bytearray()
    while len(data) < count:
        block = sock.recv(count - len(data))
        if not block:
            raise ConnectionError("pair déconnecté")
        data.extend(block)
    return bytes(data)


def confirm(code):
    print("Empreinte commune :", code, flush=True)
    return input("Compare les 8 groupes sur les deux écrans. Si identiques, tape OUI : ").strip() == "OUI"


def pair(sock, server, approve):
    """Échange public borné. Les deux opérateurs épinglent la même publication."""
    sock.settimeout(180)
    identity = Ed25519PrivateKey.generate()
    transport = X25519PrivateKey.generate()
    mine = public(identity) + public(transport)
    if server:
        client = read(sock, 64)
        authority = Ed25519PrivateKey.generate()
        ca = public(authority)
        net = os.urandom(32)
        now = int(time.time())
        def sign(keys, role):
            return issue(authority, net, keys[:32], keys[32:], role, now, now + 7 * DAY)
        a, b = sign(client, MEMBER), sign(mine, CONTRIBUTOR)
        # Le client peut avoir jusqu'à 5 minutes de retard (§12.2).
        # Seule la borne de début de cet instantané éphémère est anticipée.
        listing = revoke_list(authority, net, 1, now - 300, now + 1800)
        bundle = ca + net + a + b + listing
        sock.sendall(bundle)
        peer = client
    else:
        sock.sendall(mine)
        # 2 clés, 2 certificats signés et une liste vide signée (format ADR-0017).
        bundle = read(sock, 64 + 2 * 177 + 120)
        ca, net = bundle[:32], bundle[32:64]
        a, b, listing = bundle[64:241], bundle[241:418], bundle[418:]
        peer = b[32:96]
    route = Route(net, ca, b if server else a, a if server else b, identity, transport,
                  lambda: listing, PrivacyProfile.TRUSTED, frozenset([peer[:32]]))
    try:
        route.check(not server)
    except P2PError:
        if not server:
            issued = int.from_bytes(b[97:105], "big")
            print(f"Écart apparent de l’horloge du Ryzen : {issued - int(time.time()):+d} s "
                  "(avant appairage, valeur non authentifiée).", flush=True)
        raise
    digest = hashlib.sha256(bundle).hexdigest()[:32]
    if not approve(" ".join(digest[i:i+4] for i in range(0, 32, 4))):
        raise ValueError("appairage annulé")
    sock.sendall(b"Y")
    if read(sock, 1) != b"Y":
        raise ValueError("appairage non confirmé")
    return route


def accept(listener, allowed):
    conn, addr = listener.accept()
    if addr[0] != allowed:
        conn.close()
        raise ValueError("adresse du pair non autorisée")
    return conn


def ryzen(peer, port=PORT, approve=confirm, ready=None, *, failure=False):
    host = local_ip(peer)
    worker = launch_worker(7, CUT, MODEL.n_layers, quota=QuotaSpec(cpu_percent=50, ram_bytes=2 << 30))
    try:
        with socket.create_server((host, port), backlog=1) as listener:
            listener.settimeout(300)
            mode = " --panne" if failure else ""
            print(f"Worker CPU prêt. Sur le PC principal : .\\scripts\\test-lan.cmd principal {host}{mode}", flush=True)
            if ready:
                ready(listener.getsockname()[1])
            with accept(listener, peer) as sock:
                route = pair(sock, True, approve)
            with accept(listener, peer) as sock:
                if failure:
                    from bench.e7_lan_cpu import interrupt
                    interrupt(sock, route, worker)
                    return
                try:
                    serve_agent(sock, route, worker.port, timeout=60)
                except P2PError as exc:
                    if exc.code != ErrorCode.E_PEER_LOST:
                        raise
    finally:
        if worker.proc.poll() is None:
            stats = worker.local_stop()
            print(json.dumps({"stop_complete": stats["complete"], "kv_after_stop": stats["kv_reserved_bytes"]}))
        else:
            worker.stop()
            if not failure:
                raise RuntimeError("arrêt imprévu du worker")
    if not stats["complete"] or stats["kv_reserved_bytes"] != 0:
        raise RuntimeError("arrêt incomplet")


def principal(peer, port=PORT, approve=confirm, experiment=None, *, bridge=forward_agent):
    with socket.create_connection((peer, port), timeout=15) as sock:
        route = pair(sock, False, approve)
    with socket.create_server(("127.0.0.1", 0), backlog=1) as listener:
        listener.settimeout(15)
        with ExitStack() as stack:
            worker = launch_worker(7, 0, CUT, next_hop=listener.getsockname())
            stack.callback(worker.stop)
            def relay():
                with accept(listener, "127.0.0.1") as conn:
                    try:
                        bridge(conn, route, peer, port, timeout=60)
                    except P2PError as exc:
                        if bridge is not forward_agent or exc.code != ErrorCode.E_PEER_LOST:
                            raise
            with ThreadPoolExecutor(1) as pool:
                future = pool.submit(relay)
                cfg = PipelineConfig.for_local_model(MODEL, 7, worker.port, privacy=route.profile, timeout_s=60)
                with PipelineClient(cfg) as pipe:
                    report = (experiment or smoke)(pipe)
                future.result(65)
    return report


def smoke(pipe):
    sid, prompt, params = os.urandom(16), [1, 2, 3, 4, 5], SamplingParams(temperature=0.0)
    ref = reference_generate(MODEL, 7, prompt, 16, params, sid)
    result = pipe.generate(prompt, 16, params, session_id=sid)
    metrics = result.metrics
    if result.tokens != ref or len(ref) != 16 or len(metrics.bytes_sent_per_hop) != 2:
        raise RuntimeError("génération différente du témoin")
    return {"same_as_reference": True, "generated_count": len(ref), "stages": 2,
            "ttft_ms": round(metrics.ttft_s * 1000, 2), "itl_ms": round(median(metrics.itl_s) * 1000, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["ryzen", "principal"])
    parser.add_argument("peer", type=address)
    parser.add_argument("--panne", action="store_true", help="T-043 : interrompre le worker d'essai du Ryzen")
    args = parser.parse_args()
    if local_ip(args.peer) == args.peer:
        parser.error("indiquer l’adresse de l’autre PC")
    try:
        if args.role == "ryzen":
            ryzen(args.peer, failure=args.panne)
        elif args.panne:
            from bench.e7_lan_cpu import Recovery
            test = Recovery()
            print(json.dumps(principal(args.peer, experiment=test.generate, bridge=test.bridge)))
        else:
            print(json.dumps(principal(args.peer)))
    except (OSError, EOFError, P2PError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Échec du test LAN : {exc}") from None


if __name__ == "__main__":
    main()
