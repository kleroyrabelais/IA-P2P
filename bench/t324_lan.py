"""T-324 sur deux PC : phases TCP et Noise des connexions directes, appairage confirmé des deux côtés.

Le rôle ``ryzen`` n'utilise que l'API antérieure à T-324 : un pair non mis à jour suffit.
Aucun relais ni repli n'est tenté (T-070). Le rapport ne contient ni adresse ni identité.
"""
import argparse
import json
import platform
import socket
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from p2pinfer.errors import P2PError
from p2pinfer.lan import _Channel
from scripts.test_lan_cpu import PORT, accept, address, confirm, local_ip, pair

WARMUP, CONNECTIONS, REFUSALS, SILENT = 5, 200, 20, 2
PAUSE_S = 0.02  # laisse le pair revenir à accept : son tour de boucle n'est pas une latence réseau


def serve(listener, peer):
    with accept(listener, peer) as sock:
        route = pair(sock, True, confirm)
    listener.settimeout(20)
    seen = {}
    for name, current, count in (("connexion", route, WARMUP + CONNECTIONS),
                                 ("refus_par_le_pair", replace(route, approved=frozenset()), REFUSALS)):
        outcomes = Counter()
        for _ in range(count):
            with accept(listener, peer) as sock:
                sock.settimeout(10)
                try:
                    channel = _Channel(sock, current, False)
                except P2PError as exc:
                    outcomes[exc.code.value] += 1
                    continue
                outcomes["ok"] += 1
                try:
                    channel.recv(1)  # attend la fermeture par le client
                except (P2PError, OSError):
                    pass
        seen[name] = dict(outcomes)
    return seen


def measure(route, peer, port, count, metrics):
    from p2pinfer.lan import connect_agent
    for _ in range(count):
        time.sleep(PAUSE_S)
        try:
            connect_agent(route, peer, port, 10, route.profile, metrics.connection).close()
        except P2PError:
            pass  # l'issue est dans le relevé


def client(host, peer):
    from bench.t324_connexion import rounded
    from p2pinfer.diagnostics import Metrics
    with socket.create_connection((peer, PORT), timeout=10, source_address=(host, 0)) as sock:
        route = pair(sock, False, confirm)
    measure(route, peer, PORT, WARMUP, Metrics())
    report = {}
    for name, expected, port, count in (("connexion", {"ok"}, PORT, CONNECTIONS),
                                        ("refus_par_le_pair", {"handshake_closed"}, PORT, REFUSALS),
                                        # Selon le pare-feu du pair : rejet explicite ou silence.
                                        ("port_sans_ecoute", {"tcp_refused", "tcp_timeout"}, PORT + 1, SILENT)):
        metrics = Metrics()
        measure(route, peer, port, count, metrics)
        found = metrics.export()["connections"]
        attempts = found["attempts"]["direct"]
        report[name] = {**found, "ok": rounded(found["ok"]),
                        "failed": {label: rounded(phases) for label, phases in found["failed"].items()},
                        "conforme": sum(attempts.values()) == count and set(attempts) <= expected}
    return {"tache": "T-324", "portee": "LAN privé entre deux PC Windows, chemin direct, aucun repli tenté",
            "python": platform.python_version(), "os": platform.platform(), "echauffement": WARMUP,
            "non_chronometre": "contrôles locaux de la route et chargement de Noise",
            "cas": report, "conforme": all(case["conforme"] for case in report.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["principal", "ryzen"])
    parser.add_argument("peer", type=address)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    host = address(local_ip(args.peer))
    if host == args.peer or host.split(".")[:3] != args.peer.split(".")[:3]:
        raise SystemExit("deux adresses distinctes du même /24 requises")
    if args.role == "ryzen":
        with socket.create_server((host, PORT)) as listener:
            listener.settimeout(180)
            print("Worker CPU prêt", flush=True)
            print(json.dumps(serve(listener, args.peer)), flush=True)
        return 0
    report = client(host, args.peer)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["conforme"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
