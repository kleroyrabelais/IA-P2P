"""T-070. Relais privé à destination fixe, sans terminaison Noise."""
import ipaddress
import math
import select
import socket
import time
from dataclasses import dataclass, field

from .errors import ErrorCode, ProtocolError


def endpoint(host, port):
    try:
        if (type(host) is str and len(host) <= 45 and "%" not in host
                and type(port) is int and 1 <= port <= 65535):
            return str(ipaddress.ip_address(host)), port
    except ValueError:
        pass
    raise ProtocolError(ErrorCode.E_MALFORMED, "adresse numérique ou port invalide")


def duration(seconds):
    if type(seconds) not in (int, float) or not 0 < seconds <= 86400 or not math.isfinite(seconds):
        raise ProtocolError(ErrorCode.E_LIMIT, "temporisation invalide")
    return seconds


@dataclass(frozen=True)
class Relay:
    host: str = field(repr=False)
    port: int = field(repr=False)
    direct_tcp_s: float = 1.0
    relay_tcp_s: float = 2.0

    def __post_init__(self):
        endpoint(self.host, self.port)
        duration(self.direct_tcp_s)
        duration(self.relay_tcp_s)


def splice(sock, host, port, *, seconds=60, max_bytes=64 << 20):
    """Callback AgentServer sur overlay privé filtré. Quota cumulé dans les deux sens."""
    target = endpoint(host, port)
    if type(max_bytes) is not int or not 0 < max_bytes <= 1 << 40:
        raise ProtocolError(ErrorCode.E_LIMIT, "quota de relais invalide")
    deadline = time.monotonic() + duration(seconds)

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        return left

    try:
        with socket.create_connection(target, timeout=min(5, remaining())) as peer:
            destinations = {sock: peer, peer: sock}
            while True:
                ready, _, _ = select.select(list(destinations), [], [], remaining())
                for source in ready:
                    source.settimeout(remaining())
                    data = source.recv(min(65536, max_bytes + 1))
                    if not data:
                        return
                    if len(data) > max_bytes:
                        raise ProtocolError(ErrorCode.E_LIMIT, "quota de relais atteint")
                    dest = destinations[source]
                    dest.settimeout(remaining())
                    dest.sendall(data)
                    max_bytes -= len(data)
    except TimeoutError:
        raise ProtocolError(ErrorCode.E_PEER_LOST, "délai de relais dépassé") from None
