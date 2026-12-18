"""Gestion hors ligne de l'autorité privée. Utiliser un dossier à accès restreint."""
import argparse
from getpass import getpass
import os
from pathlib import Path
import sqlite3

from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from p2pinfer.errors import P2PError
from p2pinfer.lan import CONTRIBUTOR, MEMBER
from p2pinfer.membership import Authority, require


def read(path, size):
    with path.open("rb") as stream:
        data = stream.read(size+1)
    require(len(data) == size)
    return data


def load_signer(pem, password):
    with pem.open("rb") as stream:
        try:
            signer = ser.load_pem_private_key(stream.read(4096), password)
        except (ValueError, TypeError):
            signer = None
    require(isinstance(signer, Ed25519PrivateKey))
    return signer


def perform(authority, args):
    if args.action == "invite":
        role = MEMBER if args.role == "member" else CONTRIBUTOR
        return authority.invite(read(args.identity, 32), read(args.transport, 32), role)
    if args.action == "rotate":
        return authority.rotate(read(args.old, 32), read(args.identity, 32), read(args.transport, 32))
    if args.action == "redeem":
        return authority.redeem(read(args.invitation, 32))
    if args.action == "export":
        return authority.certificate(read(args.identity, 32))
    if args.action == "renew":
        return authority.renew(read(args.identity, 32))
    return authority.snapshot(refresh=True)[2]


def save(path, operation):
    """Réserve la sortie avant d'engager l'état, et la retire si l'opération est refusée."""
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    stream = os.fdopen(os.open(path, flags, 0o600), "wb")
    try:
        output = operation()
    except BaseException:
        stream.close()
        path.unlink()
        raise
    try:
        with stream:
            stream.write(output)
            stream.flush()
            os.fsync(stream.fileno())
    except OSError:
        raise SystemExit("Opération enregistrée mais sortie non écrite. Supprimer le fichier incomplet, "
                         "puis utiliser export pour un certificat, invite ou refresh sinon") from None


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("init")
    for action in ("invite", "rotate", "redeem", "revoke", "refresh", "export", "renew"):
        command = actions.add_parser(action)
        if action in ("rotate", "revoke"):
            command.add_argument("old", type=Path)
        if action in ("invite", "rotate", "export", "renew"):
            command.add_argument("identity", type=Path)
        if action in ("invite", "rotate"):
            command.add_argument("transport", type=Path)
        if action == "invite":
            command.add_argument("role", choices=["member", "contributor"])
        if action == "redeem":
            command.add_argument("invitation", type=Path)
        if action != "revoke":
            command.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    folder = args.folder
    pem = folder / "authority.pem"
    password = getpass("Mot de passe de l'autorité privée > ").encode()
    require(bool(password))
    if args.action == "init":
        require(password == getpass("Confirmation > ").encode())
        signer = Ed25519PrivateKey.generate()
        encrypted = signer.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8,
                                         ser.BestAvailableEncryption(password))
        folder.mkdir(mode=0o700)
        pem.write_bytes(encrypted)
        (folder / "authority.pub").write_bytes(signer.public_key().public_bytes_raw())
        authority = Authority(folder / "state.db", signer)
        authority.initialize()
        (folder / "network.bin").write_bytes(authority.snapshot()[0])
        return
    signer = load_signer(pem, password)
    authority = Authority(folder / "state.db", signer)
    if args.action == "revoke":
        authority.revoke(read(args.old, 32))
        return
    save(args.output, lambda: perform(authority, args))


def main(argv=None):
    try:
        run(argv)
    except P2PError as exc:
        raise SystemExit(f"{exc.code.value} : opération refusée") from None
    except (OSError, sqlite3.Error) as exc:
        raise SystemExit(f"Fichier ou base inutilisable ({type(exc).__name__})") from None


if __name__ == "__main__":
    main()
