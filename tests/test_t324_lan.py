"""Recette LAN de T-324, les deux rôles sur la boucle locale."""
import json
import socket
from concurrent.futures import ThreadPoolExecutor

from bench import t324_lan as bench

HOST = "127.0.0.1"


def test_both_roles_agree(monkeypatch):
    for name, value in dict(WARMUP=1, CONNECTIONS=3, REFUSALS=2, SILENT=1, confirm=lambda code: True).items():
        monkeypatch.setattr(bench, name, value)
    with socket.create_server((HOST, 0)) as listener, ThreadPoolExecutor(1) as pool:
        listener.settimeout(20)
        monkeypatch.setattr(bench, "PORT", listener.getsockname()[1])
        job = pool.submit(bench.serve, listener, HOST)
        report = bench.client(HOST, HOST)
        assert job.result(30) == {"connexion": {"ok": 4}, "refus_par_le_pair": {"E_UNTRUSTED": 2}}
    cases = report["cas"]
    assert cases["connexion"]["conforme"] and cases["connexion"]["attempts"] == {"direct": {"ok": 3}}
    assert cases["refus_par_le_pair"]["attempts"] == {"direct": {"handshake_closed": 2}}
    assert HOST not in json.dumps(report)
