"""Contrôles du banc ponctuel Windows, sans matériel distant."""
import argparse
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from scripts.test_lan_cpu import address, pair


@pytest.mark.parametrize("ip", ["0.0.0.0", "127.0.0.1", "8.8.8.8", "169.254.1.1", "224.1.1.1"])
def test_only_private_destinations(ip):
    with pytest.raises(argparse.ArgumentTypeError):
        address(ip)
    assert address("192.168.1.96") == "192.168.1.96"


@pytest.mark.parametrize("offset", [0, 15, 299, -299])
def test_ephemeral_pair_has_same_fingerprint_and_pinned_keys(monkeypatch, offset):
    # Décaler uniquement l'émission du banc. La validation garde l'heure réelle.
    monkeypatch.setattr("scripts.test_lan_cpu.time", SimpleNamespace(time=lambda: time.time() + offset))
    codes = []

    def agree(code):
        codes.append(code)
        return True

    a, b = socket.socketpair()
    with a, b, ThreadPoolExecutor(1) as pool:
        future = pool.submit(pair, b, True, agree)
        client = pair(a, False, agree)
        server = future.result(5)
    assert len(codes) == 2 and codes[0] == codes[1]
    assert client.peer == server.certificate and server.peer == client.certificate
    assert client.check(True)[0] in client.approved
    assert server.check(False)[0] in server.approved


@pytest.mark.parametrize("refuse_server", [False, True])
def test_pair_refused_on_one_screen_stops_both(refuse_server):
    a, b = socket.socketpair()

    def attempt(sock, server):
        with sock:
            with pytest.raises((ValueError, OSError)):
                pair(sock, server, lambda code: server != refuse_server)

    with ThreadPoolExecutor(1) as pool:
        f = pool.submit(attempt, b, True)
        attempt(a, False)
        f.result(5)
