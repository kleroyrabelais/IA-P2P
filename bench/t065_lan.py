"""T-065. Contrôle du trafic applicatif et franchissements thermiques injectés."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
from time import sleep

from bench.e7_lan_cpu import require
from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.host_guard import HostGuard
from p2pinfer.lan import _Channel
from scripts.test_lan_cpu import PORT, accept, address, confirm, local_ip, pair, read

BLOCK = bytes(16384)
LIMIT = 4 * len(BLOCK) * 8


def temperature():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu",
                                 "--format=csv,noheader,nounits", "-i", "0"],
                                capture_output=True, timeout=3, check=True)
    except subprocess.SubprocessError:
        return None
    return float(result.stdout)


def refused(action, code):
    try:
        action()
    except AdmissionError as exc:
        require(exc.code == code, "mauvais code de refus")
        return exc.code.value
    raise RuntimeError("opération non refusée")


def exercise(channel, server):
    guard = HostGuard(LIMIT, 75)
    # Sur le Ryzen, aucune sonde CPU qualifiée. Injection explicite sur le banc.
    probe = (lambda: 55) if server else temperature
    guard.sample(probe)
    guard.admit()

    def transfer():
        guard.send(channel, BLOCK)
        require(read(channel, len(BLOCK)) == BLOCK, "bloc différent")

    for _ in range(4):
        transfer()
    over = refused(lambda: guard.send(channel, b"X"), ErrorCode.E_BACKPRESSURE)
    sleep(1.05)
    guard.sample(probe)
    transfer()
    states = []
    for value in (76, 77, 78, 71, 70):
        sleep(1)
        states.append(guard.sample(lambda: value))
        if value == 76:
            refused(guard.admit, ErrorCode.E_NO_CAPACITY)
        if value == 78:
            refused(lambda: guard.send(channel, b"X"), ErrorCode.E_NO_CAPACITY)
    require(states == ["limited", "limited", "suspended", "suspended", "normal"],
            "transition thermique incorrecte")
    guard.admit()
    transfer()
    missing = refused(lambda: guard.sample(lambda: None), ErrorCode.E_UNSUPPORTED)
    refused(guard.admit, ErrorCode.E_UNSUPPORTED)
    refused(lambda: guard.send(channel, b"X"), ErrorCode.E_UNSUPPORTED)
    require(guard.charged_bytes == 6 * len(BLOCK), "imputation invalide")
    # Confirmation hors quota de contribution, comme les messages d'arrêt.
    channel.sendall(b"F")
    require(read(channel, 1) == b"F", "pair incomplet")
    return dict(limit_bps=LIMIT, window_s=1, payload_bytes_each_direction=guard.charged_bytes,
                traffic_refusal=over, missing_probe=missing, injected_states=states,
                target_c=75, principal_initial_probe="nvidia-smi", ryzen_initial_probe="injected",
                both_completed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["principal", "ryzen"])
    parser.add_argument("peer", type=address)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    host = address(local_ip(args.peer))
    require(host != args.peer and host.split(".")[:3] == args.peer.split(".")[:3], "LAN requis")
    if args.role == "ryzen":
        with socket.create_server((host, PORT)) as listener:
            listener.settimeout(180)
            print("Worker CPU prêt", flush=True)
            with accept(listener, args.peer) as sock:
                route = pair(sock, True, confirm)
                sock.settimeout(15)
                exercise(_Channel(sock, route, False), True)
        print("Contrôles terminés")
    else:
        with socket.create_connection((args.peer, PORT), timeout=10) as sock:
            route = pair(sock, False, confirm)
            sock.settimeout(15)
            result = exercise(_Channel(sock, route, True), False)
        output = json.dumps(result, indent=2)
        if args.report:
            args.report.write_text(output + "\n", encoding="utf-8")
        print(output)


if __name__ == "__main__":
    main()
