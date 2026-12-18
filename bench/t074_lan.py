"""T-074. Deux plans CPU complets sous baux, choix puis vérification indépendante."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import socket
import struct
from time import perf_counter

from bench.e7_lan_cpu import require
from p2pinfer.devmodel import dev_manifest
from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.host_quota import QuotaSpec
from p2pinfer.lan import _Channel, serve_agent
from p2pinfer.launch_plan import build_plan, launch_ranges
from p2pinfer.pipeline_client import PipelineClient, PipelineConfig
from p2pinfer.plan_route import Allocation, RouteCursor, admitted_route
from p2pinfer.protocol import PrivacyProfile
from p2pinfer.ready import PartitionState, ReadyEstimate
from p2pinfer.route_choice import RouteEstimate
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import launch_worker, local_fingerprint, numeric_class
from p2pinfer.worker_lease import WorkerSlot
from scripts.test_lan_cpu import MODEL, PORT, accept, address, confirm, local_ip, pair, read

RAM = 2 << 30
COUNT = 64
STATUS = struct.Struct("!QQ")


@dataclass(frozen=True)
class CpuHost:
    host_id: str
    budget: int = RAM
    overhead_bytes: int = 0


def plan(host):
    return build_plan(dev_manifest(MODEL, 7), [CpuHost(host)], context=128)


def config(port, **kw):
    return PipelineConfig.for_local_model(MODEL, 7, port, privacy=PrivacyProfile.TRUSTED,
                                          timeout_s=60, **kw)


def probe(worker):
    with PipelineClient(config(worker.port)) as pipe:
        result = pipe.generate([1, 2], 2, SamplingParams(temperature=0.))
        require(not result.cancelled and len(result.tokens) == 2, "échec de la sonde")


@contextmanager
def admitted(host):
    (span,) = launch_ranges(plan(host))
    slot = WorkerSlot(RAM)
    start = perf_counter()

    def launch():
        return launch_worker(7, *span, timeout_s=40, quota=QuotaSpec(cpu_percent=50, ram_bytes=RAM))

    with slot.transaction(host, ttl=60, launch=launch, open_session=probe,
                          checkpoint=lambda _: None) as worker:
        yield worker.port, (slot.used, ceil((perf_counter()-start)*1e6))
    require(slot.used == 0, "bail non libéré")


def measure(pipes, leases, network):
    fingerprint = local_fingerprint(MODEL, 7)
    compatibility = sha256((fingerprint + numeric_class(MODEL, 1)).encode()).hexdigest()
    scope = network.hex()
    estimates, rows = [], {}
    prompt, params = list(range(1, 17)), SamplingParams(temperature=0.)
    sid = os.urandom(16)
    reference = None

    def run(host, session, callback=None):
        nonlocal reference
        result = pipes[host].generate(prompt, COUNT, params, session_id=session, on_token=callback)
        require(not result.cancelled and len(result.tokens) == COUNT
                and len(result.metrics.itl_s) == COUNT-1, "génération incomplète")
        if reference is None:
            reference = result.tokens
        require(reference == result.tokens, "divergence avec le témoin local")
        return ceil(result.metrics.summary()["itl_p95_s"] * 1e6)

    for host in pipes:
        reserved, startup = leases[host]
        require(reserved == RAM and 0 < startup <= 60_000_000, "bail invalide")
        cost = run(host, sid)
        candidate = plan(host)
        total = candidate["slices"][0]["total_bytes"]
        ready = ReadyEstimate(PartitionState.ACTIF, total, 0, 0, 0, 0, 0)
        estimate = RouteEstimate(host, scope, compatibility, cost, 0, 0, 0, 0)
        estimates.append(admitted_route(candidate, {host: Allocation(host, reserved, ready, True)},
                                        estimate, fingerprint=fingerprint, layers=MODEL.n_layers,
                                        context=len(prompt)+COUNT, ready_limit_us=0))
        rows[host] = dict(startup_us=startup, planned_bytes=total, reserved_bytes=reserved,
                          predicted_p95_us=cost)

    cursor = RouteCursor(estimates, trust_scope=scope, compatibility_id=compatibility,
                         expected_steps=COUNT-1)
    chosen = cursor.begin()

    def confirmed(index, _):
        cursor.confirmed()
        if index < COUNT-1:
            require(cursor.begin() == chosen, "migration inattendue")

    sid = os.urandom(16)
    for name in (chosen, next(k for k in pipes if k != chosen)):
        observed = run(name, sid, confirmed if name == chosen else None)
        row = rows[name]
        row.update(observed_p95_us=observed, relative_error=abs(row["predicted_p95_us"]/observed-1))
    return dict(chosen=chosen, fastest_observed=min(rows, key=lambda k: rows[k]["observed_p95_us"]),
                generated_per_pass=COUNT, identical=True, routes=rows)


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
                sock.settimeout(90)
                monitor = _Channel(sock, route, False)
                listener.settimeout(80)
                with admitted("ryzen") as (port, status):
                    monitor.sendall(STATUS.pack(*status))
                    with accept(listener, args.peer) as conn:
                        try:
                            serve_agent(conn, route, port, timeout=90)
                        except P2PError as exc:
                            if exc.code != ErrorCode.E_PEER_LOST:
                                raise
                monitor.sendall(b"F")
        print("Bail libéré")
    else:
        with socket.create_connection((args.peer, PORT), timeout=10) as sock:
            route = pair(sock, False, confirm)
            sock.settimeout(90)
            monitor = _Channel(sock, route, True)
            with admitted("principal") as (port, local), ExitStack() as stack:
                remote = STATUS.unpack(read(monitor, STATUS.size))
                pipes = {"principal": stack.enter_context(PipelineClient(config(port))),
                         "ryzen": stack.enter_context(PipelineClient(config(PORT, host=args.peer, route=route)))}
                report = measure(pipes, dict(principal=local, ryzen=remote), route.network)
            require(read(monitor, 1) == b"F", "libération distante non confirmée")
        report["leases_released"] = True
        output = json.dumps(report, indent=2)
        if args.report:
            args.report.write_text(output + "\n", encoding="utf-8")
        print(output)


if __name__ == "__main__":
    main()
