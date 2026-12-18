"""T-071. Charge synthétique LAN CPU sur quatre connexions TCP/Noise."""
import argparse
import json
import math
import socket
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median

from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.lan import _Channel
from p2pinfer.pacing import FairPacer
from scripts.test_lan_cpu import PORT, accept, address, confirm, local_ip, pair, read

BLOCK = 16_384
DATA = b"D" + bytes(BLOCK)
ORDER = (0, 0, 0, 0, 1, 1, 2)
SECONDS = 2
SAMPLES = 40
MAX_BLOCKS = 320
COUNT = struct.Struct("!I")
RESULT = struct.Struct("!3IdI40d")
MODES = ("fifo", "equitable", "equitable", "fifo", "fifo", "equitable")


def require(ok):
    if not ok:
        raise ProtocolError(ErrorCode.E_UNTRUSTED, "mesure T-071 invalide")


def stats(values):
    if not values or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                         for x in values):
        raise ValueError("mesure manquante ou invalide")
    return {"n": len(values), "median": median(values),
            "p95": sorted(values)[math.ceil(.95 * len(values)) - 1]}


def jain(rates):
    stats(rates)
    if not any(rates):
        raise ValueError("équité indéfinie")
    return sum(rates)**2 / (len(rates) * sum(x*x for x in rates))


def sample(counts, elapsed, rtts, idle):
    require(counts is not None and len(counts) == 3
            and all(type(n) is int and n >= 0 for n in counts)
            and 0 < sum(counts) <= MAX_BLOCKS
            and type(elapsed) in (float, int) and SECONDS <= elapsed <= 30
            and rtts is not None and 1 <= len(rtts) <= SAMPLES
            and all(type(x) in (float, int) and 0 < x <= 10000 for x in rtts))
    rates = [n * BLOCK * 8 / elapsed / 1e6 for n in counts]
    latency = stats(rtts)
    return dict(blocks=counts, seconds=elapsed, flow_mbps=rates, total_mbps=sum(rates),
                jain=jain(rates), rtt_ms=latency,
                delta_median_ms=latency["median"] - idle["median"],
                delta_p95_ms=latency["p95"] - idle["p95"])


def echo(channel):
    for _ in range(SAMPLES + 1):
        command = read(channel, 1)
        if command == b"E":
            channel.sendall(command)
            return
        require(command == b"P")
        channel.sendall(command)
    require(False)


def probe(channel, deadline):
    values = []
    while len(values) < SAMPLES and time.monotonic() < deadline:
        start = time.monotonic()
        channel.sendall(b"P")
        require(read(channel, 1) == b"P")
        values.append((time.monotonic() - start) * 1000)
        time.sleep(max(0, min(deadline, start + SECONDS / SAMPLES) - time.monotonic()))
    channel.sendall(b"E")
    require(read(channel, 1) == b"E")
    return values


def drain(channel):
    for count in range(MAX_BLOCKS + 1):
        command = read(channel, 1)
        if command == b"E":
            channel.sendall(COUNT.pack(count))
            return count
        require(command == b"D" and count < MAX_BLOCKS)
        require(read(channel, BLOCK) == DATA[1:])


def load(channels, control, pool, fair):
    # En FIFO seul le budget de sécurité s'applique à la file commune.
    batch = 1 if fair else len(ORDER)
    limiter = FairPacer(25, manual=True, burst_bytes=max(2, batch) * BLOCK)
    for i in range(3 if fair else 1):
        limiter.request(i, batch * BLOCK)
    counts = [0, 0, 0]
    start = time.monotonic()
    deadline = start + SECONDS
    probes = pool.submit(probe, control, deadline)
    sent = 0
    while sent + batch <= MAX_BLOCKS:
        now = time.monotonic()
        if now >= deadline:
            break
        ticket, delay = limiter.poll(now)
        if ticket is None:
            time.sleep(min(delay, deadline - now))
            continue
        for flow in ((ticket,) if fair else ORDER):
            channels[flow].sendall(DATA)
            counts[flow] += 1
            sent += 1
        limiter.request(ticket, batch * BLOCK)
    for channel in channels:
        channel.sendall(b"E")
    for channel, count in zip(channels, counts):
        require(COUNT.unpack(read(channel, COUNT.size))[0] == count)
    elapsed = time.monotonic() - start
    return counts, elapsed, probes.result()


def direction(channels, control, pool, sender):
    if sender:
        idle = probe(control, time.monotonic() + SECONDS)
        control.sendall(RESULT.pack(0, 0, 0, 0, len(idle), *idle, *([0] * (SAMPLES-len(idle)))))
    else:
        echo(control)
        record = RESULT.unpack(read(control, RESULT.size))
        require(1 <= record[4] <= SAMPLES)
        idle = record[5:5+record[4]]
    require(idle and all(0 < x <= 10000 for x in idle))
    baseline = stats(idle)
    report = {"idle_rtt_ms": baseline}
    latencies = {mode: [] for mode in MODES}
    for mode in MODES:
        if sender:
            counts, elapsed, rtts = load(channels, control, pool, mode == "equitable")
            control.sendall(RESULT.pack(*counts, elapsed, len(rtts), *rtts,
                                        *([0] * (SAMPLES-len(rtts)))))
        else:
            workers = [pool.submit(drain, ch) for ch in channels]
            echo(control)
            counts = [worker.result() for worker in workers]
            record = RESULT.unpack(read(control, RESULT.size))
            require(list(record[:3]) == counts and 1 <= record[4] <= SAMPLES)
            elapsed, rtts = record[3], record[5:5+record[4]]
        run = sample(counts, elapsed, rtts, baseline)
        latencies[mode].extend(rtts)
        report.setdefault(mode, {"runs": []})["runs"].append(run)
    for mode in set(MODES):
        group = report[mode]
        runs = group["runs"]
        group["rtt_ms"] = stats(latencies[mode])
        for key in ("median", "p95"):
            group[f"delta_{key}_ms"] = group["rtt_ms"][key] - baseline[key]
        for key in ("total_mbps", "jain"):
            group[key] = stats([run[key] for run in runs])
        group["flow_mbps"] = [stats([run["flow_mbps"][i] for run in runs]) for i in range(3)]
    return report


def run(server, peer):
    host = address(local_ip(peer))
    if host == peer or host.split(".")[:3] != peer.split(".")[:3]:
        raise ValueError("deux machines distinctes sur le même LAN privé /24 requises")
    with ExitStack() as stack:
        if server:
            listener = stack.enter_context(socket.create_server((host, PORT), backlog=4))
            listener.settimeout(180)
            print("Worker CPU prêt", flush=True)

        def connect():
            return (accept(listener, peer) if server else
                    socket.create_connection((peer, PORT), timeout=10, source_address=(host, 0)))

        with connect() as sock:
            route = pair(sock, server, confirm)
        if server:
            listener.settimeout(15)
        links = []
        for i in range(4):
            sock = stack.enter_context(connect())
            sock.settimeout(10)
            channel = _Channel(sock, route, not server)
            tag = b"T071-v1" + bytes([i])
            channel.sendall(tag)
            require(read(channel, len(tag)) == tag)
            links.append(channel)
        with ThreadPoolExecutor(4) as pool:
            report = {"payload_cap_mbps": 20, "block_bytes": BLOCK, "order": MODES}
            for name, sender in (("principal_ryzen", not server), ("ryzen_principal", server)):
                report[name] = direction(links[:3], links[3], pool, sender)
            links[3].sendall(b"F")
            require(read(links[3], 1) == b"F")
            return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("ryzen", "principal"))
    parser.add_argument("peer", type=address)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = run(args.role == "ryzen", args.peer)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output + "\n", encoding="utf-8")
    print(output if args.role == "principal" and not args.report else "Mesures terminées", flush=True)


if __name__ == "__main__":
    main()
