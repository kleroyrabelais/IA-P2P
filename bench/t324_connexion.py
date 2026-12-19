"""T-324 : délai et issue des connexions directes au pair, sur boucle locale.

Le banc passe par ``connect_agent`` et l'export de diagnostic du produit. Il ne mesure ni NAT, ni
relais, ni repli : le produit n'en a pas encore (T-070). Le rapport ne contient que des nombres et
des issues, sans adresse ni identité.

``tcp_ms`` + ``handshake_ms`` n'est pas le délai total : les contrôles locaux (deux lectures et
vérifications de la liste de révocation et des certificats) et le chargement de Noise au premier lien
ne sont pas chronométrés. L'échauffement écarte aussi les premiers liens : aucun coût à froid ici.
"""
import argparse
import json
import platform
import socket
from dataclasses import replace
from pathlib import Path

from bench.t047_loopback import HOST, TIMEOUT, _routes
from p2pinfer.diagnostics import Metrics
from p2pinfer.errors import P2PError
from p2pinfer.lan import AgentServer, _Channel, connect_agent
from p2pinfer.protocol import PrivacyProfile

WARMUP = 5


def attempts(route, port, count, metrics):
    for _ in range(count):
        try:
            connect_agent(route, HOST, port, TIMEOUT, route.profile, metrics.connection).close()
        except P2PError:
            pass  # l'issue est dans le relevé


def rounded(phases):
    return {name: {key: round(value, 3) for key, value in stats.items()} for name, stats in phases.items()}


def run(connections=200, refusals=20, closed=3):
    if not 1 <= connections <= 2000 or not 1 <= refusals <= 200 or not 1 <= closed <= 10:
        raise ValueError("attendu : 1–2000 connexions, 1–200 refus, 1–10 ports fermés")
    client, server = _routes()
    stranger = dict(profile=PrivacyProfile.TRUSTED, approved=frozenset())  # pair jamais approuvé
    agents = [AgentServer(socket.create_server((HOST, 0)), lambda sock, r=r: _Channel(sock, r, False).recv(1),
                          max_links=64) for r in (server, replace(server, **stranger))]
    # Port réservé sans écoute : aucun autre programme ne peut y répondre.
    with socket.socket() as reserved:
        reserved.bind((HOST, 0))
        try:
            listening, refusing = (agent.address[1] for agent in agents)
            attempts(client, listening, WARMUP, Metrics())
            report = {}
            for name, expected, route, port, count in (
                    ("connexion", "ok", client, listening, connections),
                    ("refus_par_le_pair", "handshake_closed", client, refusing, refusals),
                    ("refus_local", "local_refused", replace(client, **stranger), listening, refusals),
                    ("port_ferme", "tcp_refused", client, reserved.getsockname()[1], closed)):
                print(f"{name} : {count} tentatives", flush=True)
                metrics = Metrics()
                attempts(route, port, count, metrics)
                found = metrics.export()["connections"]
                report[name] = {**found, "ok": rounded(found["ok"]),
                                "failed": {label: rounded(phases) for label, phases in found["failed"].items()},
                                "conforme": found["attempts"] == {"direct": {expected: count}}}
        finally:
            for agent in agents:
                agent.close()
    # Côté client, ``handshake_closed`` ne dit pas la cause : seul le pair prouve le refus d'identité.
    refused, seen = report["refus_par_le_pair"], dict(agents[1].outcomes)
    refused.update(issues_du_pair=seen, conforme=refused["conforme"] and seen == {"E_UNTRUSTED": refusals})
    return {"tache": "T-324", "portee": "TCP IPv4 en boucle locale, chemin direct, aucun repli tenté",
            "python": platform.python_version(), "os": platform.platform(), "echauffement": WARMUP,
            "non_chronometre": "contrôles locaux de la route et chargement de Noise",
            "cas": report, "conforme": all(case["conforme"] for case in report.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connections", type=int, default=200)
    parser.add_argument("--refusals", type=int, default=20)
    parser.add_argument("--closed", type=int, default=3, help="essais sur port fermé, environ 2 s chacun sous Windows")
    parser.add_argument("--essai", action="store_true", help="vérifie les quatre cas en quelques secondes")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(5, 2, 1) if args.essai else run(args.connections, args.refusals, args.closed)
    text = json.dumps({**report, "essai": args.essai}, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"conforme : {report['conforme']}")
    else:
        print(text)
    return 0 if report["conforme"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
