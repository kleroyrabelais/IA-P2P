"""T-322. Commandes locales d'adhésion et état persistant."""
from concurrent.futures import ThreadPoolExecutor
import sqlite3

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from p2pinfer import membership
from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.lan import ADMIN, CONTRIBUTOR, MEMBER, Route
from p2pinfer.membership import Authority
from p2pinfer.protocol import PrivacyProfile
from scripts import membership as cli

PASSWORD = "mot-de-passe-d-essai"


def pair():
    private = Ed25519PrivateKey.generate(), X25519PrivateKey.generate()
    return private, tuple(k.public_key().public_bytes_raw() for k in private)


def refused(fn):
    with pytest.raises(ProtocolError) as caught:
        fn()
    assert caught.value.code == ErrorCode.E_UNTRUSTED


@pytest.fixture
def authority(tmp_path):
    authority = Authority(tmp_path / "state.db", Ed25519PrivateKey.generate())
    authority.initialize()
    return authority


def reopened(authority):
    return Authority(authority.path, authority.signer)


def join(authority, public, role=MEMBER):
    return authority.redeem(authority.invite(*public, role))


def route(authority, private, certificate, peer):
    network, generation, listing = authority.snapshot()
    return Route(network, authority.public, certificate, peer, *private, lambda: listing,
                 PrivacyProfile.PRIVATE, minimum_generation=generation)


def test_invitation_survives_restart_and_is_single_use(authority):
    (private, public), (_, server) = pair(), pair()
    secret = authority.invite(*public, MEMBER)
    certificate = reopened(authority).redeem(secret)
    other = join(authority, server, CONTRIBUTOR)
    assert route(authority, private, certificate, other).check(True) == server
    refused(lambda: reopened(authority).redeem(secret))
    refused(lambda: authority.redeem(b"x" * 32))


def test_invitation_expires(authority, monkeypatch):
    clock = [1_800_000_000]
    monkeypatch.setattr(membership.time, "time", lambda: clock[0])
    secret, late = (authority.invite(*pair()[1], MEMBER, ttl=10) for _ in range(2))
    clock[0] += 9
    authority.redeem(secret)
    clock[0] += 1
    refused(lambda: authority.redeem(late))


def test_invitation_inputs(authority):
    _, (identity, transport) = pair()
    for role in (ADMIN, 0, True, "member"):
        refused(lambda: authority.invite(identity, transport, role))
    for ttl in (0, 3601, True, 1.5):
        refused(lambda: authority.invite(identity, transport, MEMBER, ttl=ttl))
    for bad in (b"", bytes(32), b"x" * 31, "x" * 32, authority.public, transport):
        refused(lambda: authority.invite(bad, transport, MEMBER))


def test_revocation_persists_and_blocks_return(authority):
    (private, public), (_, server) = pair(), pair()
    certificate, other = join(authority, public), join(authority, server, CONTRIBUTOR)
    generation = authority.snapshot()[1]
    authority.revoke(public[0])
    again = reopened(authority)
    assert again.snapshot()[1] == generation + 1
    refused(lambda: route(again, private, certificate, other).check(True))
    refused(lambda: again.revoke(public[0]))
    refused(lambda: again.invite(*public, MEMBER))
    refused(lambda: again.revoke(pair()[1][0]))


def test_rotation_replaces_identity_and_keeps_role(authority):
    (old_private, old), (private, new), (peer_private, peer) = pair(), pair(), pair()
    certificate = join(authority, old, CONTRIBUTOR)
    other = join(authority, peer)
    pending = authority.invite(*new, MEMBER)
    rotated = authority.rotate(old[0], *new)
    again = reopened(authority)
    # Un simple membre ne peut pas servir : accepter ici prouve que le rôle est conservé.
    assert route(again, private, rotated, other).check(False) == peer
    assert route(again, peer_private, other, rotated).check(True) == new
    refused(lambda: route(again, old_private, certificate, other).check(False))
    refused(lambda: again.redeem(pending))


def test_refused_rotation_changes_nothing(authority):
    (private, public), (_, taken) = pair(), pair()
    certificate, other = join(authority, public), join(authority, taken, CONTRIBUTOR)
    before = authority.snapshot()
    refused(lambda: authority.rotate(public[0], *taken))
    assert reopened(authority).snapshot() == before
    assert route(authority, private, certificate, other).check(True) == taken


def test_concurrent_redeem_has_one_winner(authority):
    secret = authority.invite(*pair()[1], MEMBER)

    def attempt(_):
        try:
            return reopened(authority).redeem(secret)
        except ProtocolError:
            return None

    with ThreadPoolExecutor(8) as pool:
        assert sum(r is not None for r in pool.map(attempt, range(8))) == 1


def test_state_is_bound_to_signer_and_keeps_no_secret(authority):
    refused(lambda: Authority(authority.path, Ed25519PrivateKey.generate()).snapshot())
    with pytest.raises(FileExistsError):
        authority.initialize()
    secret = authority.invite(*pair()[1], MEMBER)
    content = authority.path.read_bytes()
    assert secret not in content and authority.signer.private_bytes_raw() not in content


def test_missing_database_is_not_recreated(tmp_path):
    authority = Authority(tmp_path / "absent.db", Ed25519PrivateKey.generate())
    with pytest.raises(sqlite3.OperationalError):
        authority.snapshot()
    assert not authority.path.exists()


def test_transport_and_crossed_keys_are_never_reused(authority):
    (_, member), (_, gone), (_, fresh) = pair(), pair(), pair()
    for public in (member, gone):
        join(authority, public)
    authority.revoke(gone[0])
    for used in (member, gone):
        for keys in ((fresh[0], used[1]), (used[0], fresh[1]), (used[1], fresh[1]), (fresh[0], used[0])):
            refused(lambda: authority.invite(*keys, MEMBER))
            refused(lambda: authority.rotate(member[0], *keys))


def listed(authority):
    return (len(authority.snapshot(refresh=True)[2]) - 120) // 32


def test_expired_certificates_leave_list_but_stay_retired(authority, monkeypatch):
    clock = [1_800_000_000]
    monkeypatch.setattr(membership.time, "time", lambda: clock[0])
    _, public = pair()
    join(authority, public)
    authority.revoke(public[0])
    clock[0] += 8 * membership.DAY - 1
    assert listed(authority) == 1
    clock[0] += 1
    assert listed(authority) == 0
    refused(lambda: authority.invite(*public, MEMBER))


def test_full_revocation_list_recovers_after_expiry(authority, monkeypatch):
    clock = [1_800_000_000]
    monkeypatch.setattr(membership.time, "time", lambda: clock[0])
    with authority._transaction() as db:
        db.executemany("INSERT INTO members VALUES(?,?,1,1,?,x'')",
                       ((i.to_bytes(32, "big"), (i + 5000).to_bytes(32, "big"), clock[0] + 60)
                        for i in range(1, 4097)))
    _, public = pair()
    join(authority, public)
    refused(lambda: authority.revoke(public[0]))
    clock[0] += 60 + membership.DAY
    authority.revoke(public[0])
    assert listed(authority) == 1


def test_certificate_export_only_for_active_member(authority):
    _, public = pair()
    certificate = join(authority, public)
    assert reopened(authority).certificate(public[0]) == certificate
    authority.revoke(public[0])
    refused(lambda: authority.certificate(public[0]))


@pytest.fixture
def command(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "getpass", lambda _: PASSWORD)
    folder = tmp_path / "authority"
    cli.main([str(folder), "init"])

    def run(*args):
        cli.main([str(folder), *map(str, args)])
    run.folder = folder
    return run


def write_keys(tmp_path, name, public):
    paths = tmp_path / f"{name}.id", tmp_path / f"{name}.tr"
    for path, value in zip(paths, public, strict=True):
        path.write_bytes(value)
    return paths


def test_commands_end_to_end(command, tmp_path):
    (private, first), (new_private, second), (_, server) = pair(), pair(), pair()
    old, new, srv = (write_keys(tmp_path, n, p) for n, p in (("a", first), ("b", second), ("s", server)))
    for name, keys, role in (("a", old, "member"), ("s", srv, "contributor")):
        command("invite", *keys, role, tmp_path / f"{name}.inv")
        command("redeem", tmp_path / f"{name}.inv", tmp_path / f"{name}.cert")
    command("rotate", old[0], *new, tmp_path / "b.cert")

    def check(current, name, listing):
        command("refresh", tmp_path / listing)
        data = (tmp_path / listing).read_bytes()
        return Route((command.folder / "network.bin").read_bytes(),
                     (command.folder / "authority.pub").read_bytes(),
                     (tmp_path / f"{name}.cert").read_bytes(), (tmp_path / "s.cert").read_bytes(),
                     *current, lambda: data, PrivacyProfile.PRIVATE).check(True)

    refused(lambda: check(private, "a", "1.list"))
    assert check(new_private, "b", "2.list")[0] == server[0]
    command("revoke", new[0])
    refused(lambda: check(new_private, "b", "3.list"))
    assert PASSWORD.encode() not in (command.folder / "state.db").read_bytes()
    assert b"ENCRYPTED" in (command.folder / "authority.pem").read_bytes()


def test_refused_command_is_short_and_leaves_no_output(command, tmp_path, monkeypatch):
    bad, out = tmp_path / "bad.inv", tmp_path / "out.cert"
    bad.write_bytes(b"x" * 32)
    with pytest.raises(SystemExit, match="^E_UNTRUSTED"):
        command("redeem", bad, out)
    assert not out.exists()
    monkeypatch.setattr(cli, "getpass", lambda _: "faux")
    with pytest.raises(SystemExit, match="^E_UNTRUSTED"):
        command("refresh", out)
    assert not out.exists()


def test_existing_output_is_kept_and_invitation_not_consumed(command, tmp_path):
    keys = write_keys(tmp_path, "a", pair()[1])
    invitation, out = tmp_path / "a.inv", tmp_path / "a.cert"
    command("invite", *keys, "member", invitation)
    out.write_bytes(b"existant")
    with pytest.raises(SystemExit):
        command("redeem", invitation, out)
    assert out.read_bytes() == b"existant"
    command("redeem", invitation, tmp_path / "b.cert")
    assert (tmp_path / "b.cert").stat().st_size == 177


def test_init_refuses_existing_folder(command):
    before = (command.folder / "authority.pem").read_bytes()
    with pytest.raises(SystemExit):
        command("init")
    assert (command.folder / "authority.pem").read_bytes() == before


def test_certificate_is_recoverable_after_failed_write(command, tmp_path, monkeypatch):
    keys, out = write_keys(tmp_path, "a", pair()[1]), tmp_path / "a.cert"
    command("invite", *keys, "member", tmp_path / "a.inv")

    def full(_):
        raise OSError(28, "disque plein")

    with monkeypatch.context() as patch:
        patch.setattr(cli.os, "fsync", full)
        with pytest.raises(SystemExit, match="export"):
            command("redeem", tmp_path / "a.inv", out)
    command("export", keys[0], tmp_path / "b.cert")
    assert (tmp_path / "b.cert").stat().st_size == 177
