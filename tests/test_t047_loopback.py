import hashlib
import socket

import pytest

from bench import t047_loopback as bench
from p2pinfer.errors import ErrorCode, ProtocolError


@pytest.mark.parametrize("mib,repeats", [(0, 1), (129, 1), (1, 0), (1, 51)])
def test_bounds(mib, repeats):
    with pytest.raises(ValueError):
        bench.run(mib, repeats)


def test_paths(monkeypatch):
    pytest.importorskip("noise.connection")
    bind = socket.socket.bind
    addresses = []

    def local_only(sock, address):
        assert address == ("127.0.0.1", 0)
        addresses.append(address)
        return bind(sock, address)

    monkeypatch.setattr(socket.socket, "bind", local_only)
    report = bench.run(1, 2)
    assert len(addresses) == 9  # échauffement et deux paires, trois segments par paire
    assert [s["path"] for s in report["samples"]] == ["direct", "relay", "relay", "direct"]
    for sample in report["samples"]:
        assert sample["sha256_ok"]
        assert sample["mib_s"] == round(1e9 / sample["elapsed_ns"], 3)
        counts = sample["relay_tcp_bytes"]
        if sample["path"] == "relay":
            assert counts["forward"] > 2**20
            assert counts["reverse"] > 32
        else:
            assert not counts


def test_wrong_digest():
    pytest.importorskip("noise.connection")
    with pytest.raises(ValueError, match="SHA-256 reçu incorrect"):
        bench._trial(bench._routes(), False, [bytes(bench.BLOCK)], bytes(32))


def test_relay_tampering(monkeypatch):
    pytest.importorskip("noise.connection")
    pump = bench._pump

    class Corrupt:
        # Après les 48 + 80 octets de négociation, dans le premier enregistrement.
        # Le sens retour entier fait moins de 256 octets.
        def __init__(self, source):
            self.source = source
            self.offset = 256

        def recv(self, size):
            data = bytearray(self.source.recv(size))
            if 0 <= self.offset < len(data):
                data[self.offset] ^= 1
            self.offset -= len(data)
            return data

    monkeypatch.setattr(bench, "_pump", lambda src, dst: pump(Corrupt(src), dst))
    block = bytes(bench.BLOCK)
    with pytest.raises(ProtocolError) as error:
        bench._trial(bench._routes(), True, [block], hashlib.sha256(block).digest())
    assert error.value.code == ErrorCode.E_UNTRUSTED
