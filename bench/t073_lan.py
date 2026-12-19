"""T-073. Comparaison BF16 et mode négocié sur LAN privé CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
from statistics import median
from time import perf_counter_ns

import torch

from p2pinfer.calibration import CUT, ROWS, SEED, corpus, residual, stage, verify_dev
from p2pinfer.codec_negotiation import OFFER, negotiate, offer
from p2pinfer.devmodel import tensor_bytes
from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.lan import _Channel
from p2pinfer.model import PartitionSpec
from p2pinfer.prefill_codec import _size, decode_prefill, encode_prefill
from p2pinfer.protocol import Compression, Phase
from scripts.test_lan_cpu import PORT, accept, address, confirm, local_ip, pair, read

PROFILE = Path(__file__).with_name("results") / "t072_calibration.json"
BPS = 20_000_000


def measure(action):
    action()
    samples = []
    for _ in range(7):
        start = perf_counter_ns()
        action()
        samples.append(perf_counter_ns() - start)
    return median(samples)


def require(ok):
    if not ok:
        raise ProtocolError(ErrorCode.E_MALFORMED, "transfert T-073 non conforme")


def exercise(channel, server):
    verified = verify_dev(json.loads(PROFILE.read_text(encoding="utf-8")))
    profile = verified.profile
    first = stage(SEED, PartitionSpec(0, CUT, has_embedding=True))
    x = residual(first, corpus(2)[0])

    def encode(matrix):
        return encode_prefill(matrix, profile, phase=Phase.PREFILL)

    def decode(payload):
        return decode_prefill(payload, profile, rows=ROWS, phase=Phase.PREFILL)

    packed = encode(x)
    cost = measure(lambda: decode(packed)) if server else measure(lambda: encode(x))
    mine = offer(verified, ROWS, Phase.PREFILL, BPS, cost)
    channel.sendall(mine)
    other = read(channel, OFFER.size)
    mode = negotiate(verified, mine, other)
    sender, receiver = (other, mine) if server else (mine, other)
    agreement = hashlib.sha256(sender + receiver + bytes([mode])).digest()
    channel.sendall(agreement)
    require(read(channel, len(agreement)) == agreement)

    raw_size, packed_size = _size(profile, ROWS)
    mixed = mode is Compression.INT8_MIXED
    size = packed_size if mixed else raw_size
    if server:
        raw = read(channel, raw_size)
        matrix = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(ROWS, profile.width)
        require(bool(torch.isfinite(matrix).all()))
        payload = read(channel, size)
        require(payload == (encode(matrix) if mixed else raw))
        restored = tensor_bytes(decode(payload)) if mixed else raw
        channel.sendall(hashlib.sha256(restored).digest())
    else:
        raw = tensor_bytes(x)
        payload = packed if mixed else raw
        channel.sendall(raw)
        channel.sendall(payload)
        restored = tensor_bytes(decode(payload)) if mixed else raw
        require(read(channel, 32) == hashlib.sha256(restored).digest())
        channel.sendall(b"OK")
    if server:
        require(read(channel, 2) == b"OK")
    return dict(mode=mode.name, profile_sha256=verified.digest.hex(), quality_passed=verified.passed,
                modeled_bps=BPS, encode_ns=OFFER.unpack(sender)[-1], decode_ns=OFFER.unpack(receiver)[-1],
                baseline_bytes=raw_size, negotiated_bytes=len(payload), saved_bytes=raw_size-len(payload),
                both_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["principal", "ryzen"])
    parser.add_argument("peer", type=address)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    host = address(local_ip(args.peer))
    require(host != args.peer and host.split(".")[:3] == args.peer.split(".")[:3])
    server = args.role == "ryzen"

    def run(sock):
        route = pair(sock, server, confirm)
        sock.settimeout(30)
        return exercise(_Channel(sock, route, not server), server)

    if server:
        with socket.create_server((host, PORT)) as listener:
            listener.settimeout(180)
            print("Worker CPU prêt", flush=True)
            with accept(listener, args.peer) as sock:
                result = run(sock)
    else:
        with socket.create_connection((args.peer, PORT), timeout=10) as sock:
            result = run(sock)
    output = json.dumps(result, indent=2)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
