"""T-069. Autorité éphémère, appairage de contrôle et quatre reconnexions."""
import argparse
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.lan import CONTRIBUTOR, MEMBER, Route, _Channel
from p2pinfer.membership import Authority, require
from p2pinfer.protocol import PrivacyProfile
from scripts.test_lan_cpu import PORT, accept, address, confirm, local_ip, pair, public, read


def keys():
    return Ed25519PrivateKey.generate(), X25519PrivateKey.generate()


def enroll(authority, identity, transport, role):
    return authority.redeem(authority.invite(identity, transport, role))


def denied(operation):
    try:
        operation()
    except P2PError as exc:
        require(exc.code == ErrorCode.E_UNTRUSTED)
        return
    raise RuntimeError("refus attendu")


def route(network, ca, mine, other, private, listing, generation):
    return Route(network, ca, mine, other, *private, lambda: listing, PrivacyProfile.TRUSTED,
                 frozenset([other[32:64]]), minimum_generation=generation)


def server(control, connect, db):
    signer = Ed25519PrivateKey.generate()
    authority = Authority(db, signer)
    authority.initialize()
    private = keys()
    mine = enroll(authority, *map(public, private), CONTRIBUTOR)
    original, transport, replacement, new_transport = (read(control, 32) for _ in range(4))
    invitation = authority.invite(original, transport, MEMBER)
    old = authority.redeem(invitation)
    denied(lambda: Authority(db, signer).redeem(invitation))
    network, generation, listing = authority.snapshot()
    control.sendall(network + authority.public + mine + old + listing)

    def attempt(cert, allowed):
        net, floor, latest = Authority(db, signer).snapshot()
        current = route(net, authority.public, mine, cert, private, latest, floor)
        with connect() as sock:
            sock.settimeout(10)
            if allowed:
                channel = _Channel(sock, current, False)
                require(read(channel, 1) == b"P")
                channel.sendall(b"A")
            else:
                denied(lambda: _Channel(sock, current, False))
        control.sendall(b"Y" if allowed else b"N")

    attempt(old, True)
    new = authority.rotate(original, replacement, new_transport)
    control.sendall(new + authority.snapshot()[2])
    attempt(old, False)
    attempt(new, True)
    authority.revoke(replacement)
    attempt(new, False)
    require(Authority(db, signer).snapshot()[1] == generation + 2)
    control.sendall(b"F")


def client(control, connect):
    first, second = keys(), keys()
    control.sendall(b"".join(map(public, first + second)))
    net, ca, other, old, listing = (read(control, n) for n in (32, 32, 177, 177, 120))
    # Les essais négatifs conservent exprès la dernière liste acceptée côté client.
    initial = route(net, ca, old, other, first, listing, 1)

    def attempt(current, allowed):
        current.check(True)
        with connect() as sock:
            sock.settimeout(10)
            if allowed:
                channel = _Channel(sock, current, True)
                channel.sendall(b"P")
                require(read(channel, 1) == b"A")
            else:
                try:
                    _Channel(sock, current, True)
                except P2PError as exc:
                    require(exc.code == ErrorCode.E_PEER_LOST)
                except ConnectionError:
                    pass
                else:
                    raise RuntimeError("reconnexion interdite acceptée")
        require(read(control, 1) == (b"Y" if allowed else b"N"))

    attempt(initial, True)
    new, latest = read(control, 177), read(control, 152)
    rotated = route(net, ca, new, other, second, latest, 2)
    attempt(initial, False)
    attempt(rotated, True)
    attempt(rotated, False)
    require(read(control, 1) == b"F")
    return dict(invitation_reuse="E_UNTRUSTED", original="authenticated",
                old_after_rotation="E_UNTRUSTED", replacement="authenticated",
                replacement_after_revocation="E_UNTRUSTED", generations=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["principal", "ryzen"])
    parser.add_argument("peer", type=address)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    host = address(local_ip(args.peer))
    require(host != args.peer and host.split(".")[:3] == args.peer.split(".")[:3])
    if args.role == "ryzen":
        with socket.create_server((host, PORT)) as listener, TemporaryDirectory() as folder:
            listener.settimeout(180)
            print("Worker CPU prêt", flush=True)
            with accept(listener, args.peer) as sock:
                bootstrap = pair(sock, True, confirm)
                sock.settimeout(15)
                listener.settimeout(15)
                server(_Channel(sock, bootstrap, False), lambda: accept(listener, args.peer),
                       Path(folder) / "members.db")
        print("Contrôles terminés")
    else:
        def connect():
            return socket.create_connection((args.peer, PORT), timeout=10, source_address=(host, 0))

        with connect() as sock:
            bootstrap = pair(sock, False, confirm)
            sock.settimeout(15)
            result = client(_Channel(sock, bootstrap, True), connect)
        output = json.dumps(result, indent=2)
        if args.report:
            args.report.write_text(output + "\n", encoding="utf-8")
        print(output)


if __name__ == "__main__":
    main()
