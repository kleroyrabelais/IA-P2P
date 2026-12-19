"""T-070 / T-324. Écho Noise réel, CPU et boucle locale exclusivement."""
import json
import socket
import time
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path

from bench.t047_loopback import HOST, _routes
from p2pinfer.diagnostics import Metrics, summary
from p2pinfer.lan import AgentServer, _Channel, connect_agent
from p2pinfer.relay import Relay, splice


def echo(route, sock):
    sock.settimeout(5)
    channel = _Channel(sock, route, False)
    channel.sendall(channel.recv(4096))


def listen(stack, handler):
    server = AgentServer(socket.create_server((HOST, 0)), handler, allowed=[HOST])
    stack.callback(server.close)
    return server


def run(n=30):
    client, server = _routes()
    results = {}
    payload = bytes(range(256)) * 16
    with ExitStack() as stack:
        target = listen(stack, partial(echo, server))
        proxy = listen(stack, partial(splice, host=HOST, port=target.address[1]))
        relay = Relay(*proxy.address, direct_tcp_s=0.05)
        reserved = stack.enter_context(socket.socket())
        reserved.bind((HOST, 0))
        for name, addr in (("direct", target.address), ("relay", reserved.getsockname())):
            metrics = Metrics()
            elapsed = []
            for i in range(n + 2):
                start = time.perf_counter()
                link = connect_agent(client, *addr, 5, client.profile,
                                     metrics.connection if i >= 2 else None, relay=relay)
                with closing(link):
                    if i >= 2:
                        elapsed.append(1000 * (time.perf_counter() - start))
                    link.send_raw(payload)
                    if link.sock.recv(len(payload)) != payload:
                        raise RuntimeError("écho incorrect")
            info = metrics.export()["connections"]
            if info["attempts"][name].get("ok") != n:
                raise RuntimeError("chemin inattendu")
            results[name] = dict(connect_ms=summary(elapsed), connections=info)
    return dict(scope="CPU TCP IPv4 loopback Noise KK, no NAT", warmup_per_path=2,
                echo_bytes=len(payload), direct_tcp_budget_ms=50, cases=results)


if __name__ == "__main__":
    report = run()
    Path(__file__).with_name("results").joinpath("t070_paths.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for path, case in report["cases"].items():
        print(path, case["connect_ms"], case["connections"]["attempts"])
