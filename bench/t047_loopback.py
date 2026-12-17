"""T-047 — débit utile TCP/Noise en boucle locale, direct et via relais opaque."""
import argparse
import hashlib
import json
import platform
import socket
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from p2pinfer import lan
from p2pinfer.protocol import PrivacyProfile

HOST = "127.0.0.1"
BLOCK = 256 * 1024
TIMEOUT = 10


def _routes():
    def public(key):
        return key.public_key().public_bytes_raw()

    ca = Ed25519PrivateKey.generate()
    network = public(ca)
    start = int(time.time()) - 1
    listing = lan.revoke_list(ca, network, 1, start, start + lan.DAY)
    ids = [Ed25519PrivateKey.generate() for _ in range(2)]
    keys = [X25519PrivateKey.generate() for _ in range(2)]
    certs = [
        lan.issue(ca, network, public(ids[i]), public(keys[i]), role, start, start + 7 * lan.DAY)
        for i, role in enumerate((lan.MEMBER, lan.CONTRIBUTOR))
    ]
    return [
        lan.Route(network, public(ca), certs[i], certs[1-i], ids[i], keys[i],
                  lambda: listing, PrivacyProfile.PRIVATE)
        for i in range(2)
    ]


def _pair(stack):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.settimeout(TIMEOUT)
        listener.bind((HOST, 0))
        listener.listen(1)
        client = stack.enter_context(socket.create_connection(listener.getsockname(), TIMEOUT))
        server = stack.enter_context(listener.accept()[0])
        if server.getpeername() != client.getsockname():
            raise ConnectionError("connexion locale inattendue")
    for sock in (client, server):
        sock.settimeout(TIMEOUT)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return client, server


def _pump(source, target):
    total = 0
    while chunk := source.recv(65536):
        target.sendall(chunk)
        total += len(chunk)
    target.shutdown(socket.SHUT_WR)
    return total


def _receive(sock, route, size, expected):
    channel = lan._Channel(sock, route, False)
    channel.sendall(b"ready")
    digest = hashlib.sha256()
    while size:
        part = channel.recv(65535)
        if not part or len(part) > size:
            raise ValueError("taille inattendue")
        digest.update(part)
        size -= len(part)
    channel.check()
    if digest.digest() != expected:
        raise ValueError("SHA-256 reçu incorrect")
    channel.sendall(digest.digest())


def _trial(routes, relay, blocks, expected):
    with ThreadPoolExecutor(max_workers=3) as pool, ExitStack() as stack:
        client, server = _pair(stack)
        pumps = {}
        if relay:
            left = server
            right, server = _pair(stack)
            pumps["forward"] = pool.submit(_pump, left, right)
            pumps["reverse"] = pool.submit(_pump, right, left)
        receiver = pool.submit(_receive, server, routes[1], len(blocks) * BLOCK, expected)
        channel = lan._Channel(client, routes[0], True)
        if channel.recv(5) != b"ready":
            raise ValueError("récepteur indisponible")
        start = time.perf_counter_ns()
        for block in blocks:
            channel.sendall(block)
        receiver.result(timeout=TIMEOUT)
        if channel.recv(32) != expected:
            raise ValueError("accusé SHA-256 incorrect")
        elapsed = time.perf_counter_ns() - start
        client.shutdown(socket.SHUT_WR)
        server.shutdown(socket.SHUT_WR)
        counts = {name: job.result(timeout=TIMEOUT) for name, job in pumps.items()}
    return dict(path="relay" if relay else "direct", elapsed_ns=elapsed,
                mib_s=round(len(blocks) * BLOCK * 1e9 / elapsed / 2**20, 3),
                sha256_ok=True, relay_tcp_bytes=counts)


def run(mib=8, repeats=4):
    if not 1 <= mib <= 128 or not 1 <= repeats <= 50:
        raise ValueError("charge attendue 1–128 Mio, répétitions 1–50")
    routes = _routes()
    blocks = [hashlib.shake_256(i.to_bytes(4, "big")).digest(BLOCK)
              for i in range(mib * 2**20 // BLOCK)]
    digest = hashlib.sha256()
    for block in blocks:
        digest.update(block)
    for relay in (False, True):
        _trial(routes, relay, blocks[:4], hashlib.sha256(b"".join(blocks[:4])).digest())
    samples = []
    for i in range(repeats):
        for relay in ((True, False) if i % 2 else (False, True)):
            samples.append(_trial(routes, relay, blocks, digest.digest()))
    medians = {path: statistics.median(s["mib_s"] for s in samples if s["path"] == path)
               for path in ("direct", "relay")}
    return dict(scope="TCP IPv4 loopback only, no NAT", noise="KK_25519_ChaChaPoly_SHA256",
                python=platform.python_version(), os=platform.platform(),
                versions={p: version(p) for p in ("noiseprotocol", "cryptography")},
                block_bytes=BLOCK, mib=mib, repeats=repeats, warmup_mib_per_path=1,
                sha256=digest.hexdigest(), samples=samples, median_mib_s=medians,
                relay_over_direct=round(medians["relay"] / medians["direct"], 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mib", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.mib, args.repeats)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["median_mib_s"] if args.output else report))
