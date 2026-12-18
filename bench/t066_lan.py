"""T-066. Enveloppes de contrôle sur un canal d'essai Noise authentifié."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import socket
import struct
from tempfile import TemporaryDirectory
import time

from p2pinfer.control import ControlVerifier, MAX_FRAME, sign_control
from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.lan import _Channel
from scripts.test_lan_cpu import PORT, accept, address, confirm, local_ip, pair, public, read

CASES = (("first", "OK"), ("replay_after_reopen", "E_UNTRUSTED"),
         ("expired", "E_UNTRUSTED"), ("unknown_version", "E_VERSION"),
         ("fresh", "OK"))


def check(ok):
    if not ok:
        raise ProtocolError(ErrorCode.E_INVALID_STATE, "résultat de contrôle inattendu")


def receiver(channel, route, db):
    for _, expected in CASES:
        size, = struct.unpack("!H", read(channel, 2))
        if not 0 < size <= MAX_FRAME:
            raise ProtocolError(ErrorCode.E_LIMIT)
        frame = read(channel, size)
        peer, _ = route.check(False)
        with closing(ControlVerifier(route.network, public(route.identity), database=db)) as verifier:
            try:
                request = verifier.verify(frame, peer)
            except ProtocolError as exc:
                verdict = exc.code.value
            else:
                check(request["operation"] == "getNetworkHealth")
                verdict = "OK"
        check(verdict == expected)
        channel.sendall(verdict.encode("ascii"))


def sender(channel, route):
    peer, _ = route.check(True)

    def signed(**options):
        return sign_control(route.identity, route.network, peer, "getNetworkHealth", **options)

    first = signed()
    frames = (first, first, signed(now=int(time.time()) - 120),
              first.replace(b'"version":1', b'"version":2'), signed())
    results = {}
    for (name, expected), frame in zip(CASES, frames, strict=True):
        channel.sendall(struct.pack("!H", len(frame)) + frame)
        verdict = read(channel, len(expected)).decode("ascii")
        check(verdict == expected)
        results[name] = verdict
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["principal", "ryzen"])
    parser.add_argument("peer", type=address)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    host = address(local_ip(args.peer))
    check(host != args.peer and host.split(".")[:3] == args.peer.split(".")[:3])
    if args.role == "ryzen":
        with socket.create_server((host, PORT)) as listener, TemporaryDirectory() as folder:
            listener.settimeout(180)
            print("Worker CPU prêt", flush=True)
            with accept(listener, args.peer) as sock:
                route = pair(sock, True, confirm)
                sock.settimeout(15)
                receiver(_Channel(sock, route, False), route, Path(folder) / "control.db")
        print("Contrôles terminés")
    else:
        with socket.create_connection((args.peer, PORT), timeout=10, source_address=(host, 0)) as sock:
            route = pair(sock, False, confirm)
            sock.settimeout(15)
            result = sender(_Channel(sock, route, True), route)
        output = json.dumps(result, indent=2)
        if args.report:
            args.report.write_text(output + "\n", encoding="utf-8")
        print(output)


if __name__ == "__main__":
    main()
