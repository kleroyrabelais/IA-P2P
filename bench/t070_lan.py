"""T-070. Deux pairs sur LAN, relais opaque colocalisé avec le client."""
import argparse
from contextlib import ExitStack, closing
from functools import partial
import json
from pathlib import Path
import socket
from time import perf_counter

from p2pinfer.lan import _Channel
from scripts.test_lan_cpu import PORT, accept, address, confirm, local_ip, pair, read

COUNT = 30
PAYLOAD = bytes(range(256))*16


def serve(listener, peer):
    listener.settimeout(180)
    print("Worker CPU prêt", flush=True)
    with accept(listener, peer) as sock:
        route = pair(sock, True, confirm)
    listener.settimeout(15)
    for _ in range(2*COUNT):
        with accept(listener, peer) as sock:
            sock.settimeout(5)
            channel = _Channel(sock, route, False)
            channel.sendall(read(channel, len(PAYLOAD)))


def measure(peer):
    from bench.t070_paths import HOST, listen
    from p2pinfer.diagnostics import Metrics, summary
    from p2pinfer.lan import connect_agent
    from p2pinfer.relay import Relay, splice

    target = (peer, PORT)
    with socket.create_connection(target, timeout=10) as sock:
        route = pair(sock, False, confirm)
    metrics = Metrics()
    durations = {"direct": [], "relay": []}
    with ExitStack() as stack:
        proxy = listen(stack, partial(splice, host=peer, port=PORT))
        relay = Relay(*proxy.address, direct_tcp_s=.25)
        reserved = stack.enter_context(socket.socket())
        reserved.bind((HOST, 0))
        for _ in range(COUNT):
            for name, addr in (("direct", target), ("relay", reserved.getsockname())):
                started = perf_counter()
                link = connect_agent(route, *addr, 5, route.profile, metrics.connection, relay=relay)
                with closing(link):
                    durations[name].append((perf_counter()-started)*1000)
                    link.send_raw(PAYLOAD)
                    if read(link.sock, len(PAYLOAD)) != PAYLOAD:
                        raise RuntimeError("écho différent")
    info = metrics.export()["connections"]
    if any(info["attempts"][name].get("ok") != COUNT for name in durations):
        raise RuntimeError("chemin inattendu")
    return dict(scope="LAN Windows, proxy on client, no NAT, forced direct failure on loopback",
                direct_budget_ms=250, echo_bytes=len(PAYLOAD), connections=info,
                connect_ms={name: summary(values) for name, values in durations.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["principal", "ryzen"])
    parser.add_argument("peer", type=address)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    host = address(local_ip(args.peer))
    if host == args.peer or host.split(".")[:3] != args.peer.split(".")[:3]:
        parser.error("LAN privé requis")
    if args.role == "ryzen":
        with socket.create_server((host, PORT)) as listener:
            serve(listener, args.peer)
    else:
        report = measure(args.peer)
        if args.report:
            args.report.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        print(report["connect_ms"])
