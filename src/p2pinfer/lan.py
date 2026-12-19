"""T-038. Route privée préprovisionnée entre deux agents, TCP + Noise KK.

Les certificats et révocations sont provisionnés hors bande. Aucun identifiant
déclaré par le réseau ne sert à choisir une clé ou une politique locale.
"""
from __future__ import annotations

import socket
import errno
import struct
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from p2pinfer.errors import ErrorCode, P2PError, ProtocolError
from p2pinfer.protocol import MessageType, PrivacyProfile
from p2pinfer.worker import Link, LOOPBACK
from p2pinfer.relay import Relay, duration, endpoint

DAY = 86400
NEGOTIATION_S = 5.0  # borne de la connexion, puis de toute la négociation Noise
_MAX_CLEAR = 65535 - 16
_CERT = struct.Struct("!32s32s32sBQQ")  # réseau, identité, transport, rôle, début, fin
_LIST = struct.Struct("!32sQQQ")  # réseau, génération, début, fin
MEMBER, CONTRIBUTOR, ADMIN = 1, 2, 3


def _deny(reason):
    raise ProtocolError(ErrorCode.E_UNTRUSTED, reason)


def _verify(key, domain, signed, size):
    if (type(key) is not bytes or len(key) != 32 or type(signed) is not bytes
            or len(signed) != size + 64):
        _deny("document de confiance mal formé")
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(signed[size:], domain + signed[:size])
    except (InvalidSignature, ValueError):
        _deny("signature de l’autorité invalide")
    return signed[:size]


def issue(ca, network, identity, transport, role, start, end):
    """Opération hors ligne. Les clés fournies sont les clés publiques brutes."""
    if any(type(k) is not bytes or len(k) != 32 for k in (network, identity, transport)):
        _deny("clé ou réseau invalide")
    if role not in (MEMBER, CONTRIBUTOR, ADMIN) or not 7 * DAY <= end - start <= 30 * DAY:
        _deny("rôle ou durée invalide")
    body = _CERT.pack(network, identity, transport, role, start, end)
    return body + ca.sign(b"p2pinfer/peer/v1" + body)


def revoke_list(ca, network, generation, start, end, revoked=()):
    """Instantané signé des identités Ed25519 révoquées."""
    if (type(network) is not bytes or len(network) != 32 or not 0 < end - start <= DAY
            or len(revoked) > 4096 or any(type(k) is not bytes or len(k) != 32 for k in revoked)):
        _deny("liste de révocation invalide")
    body = _LIST.pack(network, generation, start, end) + b"".join(sorted(set(revoked)))
    return body + ca.sign(b"p2pinfer/revocations/v1" + body)


@dataclass(frozen=True)
class Route:
    network: bytes
    authority: bytes
    certificate: bytes
    peer: bytes
    identity: Ed25519PrivateKey = field(repr=False)
    transport: X25519PrivateKey = field(repr=False)
    revocations: Callable[[], bytes] = field(repr=False)
    profile: PrivacyProfile
    approved: frozenset[bytes] = frozenset()
    minimum_generation: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)
    _latest: tuple[int, bytes] = field(default=(-1, b""), init=False, repr=False, compare=False)

    def check(self, initiator):
        with self._lock:
            return self._validate(initiator)

    def _validate(self, initiator):
        if self.profile is not PrivacyProfile.PRIVATE and self.profile is not PrivacyProfile.TRUSTED:
            _deny("profil incompatible avec un lien LAN privé")
        now = time.time()
        try:
            listing = self.revocations()
        except OSError:
            _deny("liste de révocation inaccessible")
        if type(listing) is not bytes or not 0 <= len(listing) - 64 - _LIST.size <= 4096 * 32:
            _deny("liste de révocation hors limites")
        data = _verify(self.authority, b"p2pinfer/revocations/v1", listing, len(listing) - 64)
        network, generation, start, end = _LIST.unpack_from(data)
        floor, previous = self._latest
        if (network != self.network or generation < max(self.minimum_generation, floor)
                or (generation == floor and listing != previous)
                or not start <= now < end or end - start > DAY or (len(data) - _LIST.size) % 32):
            _deny("liste de révocation périmée ou hors réseau")
        # Mémoriser aussi une nouvelle liste qui révoque le pair courant.
        object.__setattr__(self, "_latest", (generation, listing))
        revoked = {data[i:i+32] for i in range(_LIST.size, len(data), 32)}

        def parse(cert, server):
            body = _verify(self.authority, b"p2pinfer/peer/v1", cert, _CERT.size)
            net, ident, transport, role, begin, expiry = _CERT.unpack(body)
            if (net != network or ident in revoked or role not in (MEMBER, CONTRIBUTOR, ADMIN)
                    or (server and role == MEMBER) or not begin - 300 <= now < expiry + 300
                    or not 7 * DAY <= expiry - begin <= 30 * DAY):
                _deny("certificat révoqué, périmé ou non autorisé")
            return ident, transport

        local, key = parse(self.certificate, not initiator)
        remote, other = parse(self.peer, initiator)
        if (local == remote or key == other or local != self.identity.public_key().public_bytes_raw()
                or key != self.transport.public_key().public_bytes_raw()):
            _deny("clés de route incohérentes")
        if self.profile is PrivacyProfile.TRUSTED and remote not in self.approved:
            _deny("pair hors du périmètre approuvé")
        return remote, other


def _exact(sock, n, deadline=None):
    """``deadline`` : échéance absolue, qu'un envoi octet par octet ne prolonge pas."""
    buf = bytearray(n)
    view = memoryview(buf)
    while view:
        if deadline is not None:
            sock.settimeout(max(0.001, deadline - time.monotonic()))
        count = sock.recv_into(view)
        if not count:
            raise ProtocolError(ErrorCode.E_PEER_LOST, "lien agent fermé")
        view = view[count:]
    return bytes(buf)


class _Channel:
    """Flux adapté à Link. Les enregistrements Noise sont limités à 65 535 octets."""

    def __init__(self, sock, route, initiator, attempt=None):
        try:
            from noise.connection import NoiseConnection, Keypair
            from noise.exceptions import NoiseInvalidMessage
        except ImportError:
            raise ProtocolError(ErrorCode.E_UNSUPPORTED, "installer p2pinfer[lan]") from None
        self.sock, self.route, self.initiator = sock, route, initiator
        # Les crédits et les réponses sont de petites trames consécutives.
        # Même politique d'envoi immédiat que les liens TCP des workers.
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.invalid = NoiseInvalidMessage
        self.pending = b""
        remote, other = route.check(initiator)
        noise = self.noise = NoiseConnection.from_name(b"Noise_KK_25519_ChaChaPoly_SHA256")
        pair = (route.certificate, route.peer) if initiator else (route.peer, route.certificate)
        noise.set_prologue(b"p2pinfer/lan/v1" + bytes([route.profile]) + b"".join(pair))
        noise.set_keypair_from_private_bytes(Keypair.STATIC, route.transport.private_bytes_raw())
        noise.set_keypair_from_public_bytes(Keypair.REMOTE_STATIC, other)
        if initiator:
            noise.set_as_initiator()
        else:
            noise.set_as_responder()
        if attempt is not None:
            attempt.enter("handshake")  # contrôles locaux terminés, rien n'a encore été envoyé
        noise.start_handshake()
        previous = sock.gettimeout()
        deadline = time.monotonic() + min(NEGOTIATION_S, NEGOTIATION_S if previous is None else previous)
        sock.settimeout(max(0.001, deadline - time.monotonic()))
        try:
            if initiator:
                sock.sendall(noise.write_message())
            if noise.read_message(_exact(sock, 48, deadline)):
                _deny("données précoces interdites")
            if not initiator:
                sock.sendall(noise.write_message())
            transcript = b"p2pinfer/proof/v1" + noise.get_handshake_hash()
            mine, theirs = (b"I", b"R") if initiator else (b"R", b"I")
            proof = route.identity.sign(mine + transcript)
            if initiator:
                sock.sendall(noise.encrypt(proof))
            Ed25519PublicKey.from_public_bytes(remote).verify(noise.decrypt(_exact(sock, 80, deadline)), theirs + transcript)
            if not initiator:
                sock.sendall(noise.encrypt(proof))
        except (InvalidSignature, InvalidTag, NoiseInvalidMessage, ValueError):
            _deny("authentification mutuelle refusée")
        sock.settimeout(previous)

    def check(self):
        self.route.check(self.initiator)

    def sendall(self, data):
        try:
            self.check()
        except P2PError:
            self.sock.close()
            raise
        for i in range(0, len(data), _MAX_CLEAR):
            record = self.noise.encrypt(data[i:i + _MAX_CLEAR])
            self.sock.sendall(struct.pack("!H", len(record)) + record)

    def recv(self, n):
        if not self.pending:
            size, = struct.unpack("!H", _exact(self.sock, 2))
            if size <= 16:
                _deny("enregistrement Noise trop court")
            try:
                self.pending = self.noise.decrypt(_exact(self.sock, size))
            except self.invalid:
                _deny("intégrité du flux invalide")
        data, self.pending = self.pending[:n], self.pending[n:]
        return data

    def settimeout(self, timeout):
        self.sock.settimeout(timeout)

    def shutdown(self, how):
        self.sock.shutdown(how)

    def close(self):
        self.sock.close()


class _Attempt:
    """Relevé d'une tentative sortante : phase atteinte et durées, jamais d'adresse ni de message (T-324)."""

    def __init__(self):
        self.phase, self.ms, self._since = "local", {}, 0.0

    def enter(self, phase):
        now = time.perf_counter()
        if self.phase != "local":
            self.ms[self.phase] = 1000 * (now - self._since)
        self.phase, self._since = phase, now

    def outcome(self, exc):
        """Classe l'exception d'origine, avant que sa cause ne soit perdue dans ``E_PEER_LOST``."""
        code = exc.code if isinstance(exc, P2PError) else None
        if self.phase == "tcp":
            if isinstance(exc, TimeoutError):
                return "tcp_timeout"
            if isinstance(exc, ConnectionRefusedError):
                return "tcp_refused"
            return "tcp_unreachable" if isinstance(exc, OSError) else "other"
        # Un pair qui refuse l'identité ferme le lien. Selon les octets en attente, le client voit
        # une fermeture propre ou une réinitialisation TCP : même issue, cause inconnue.
        if isinstance(exc, ConnectionError) or code is ErrorCode.E_PEER_LOST:
            return "handshake_closed"
        if self.phase == "local":
            return {ErrorCode.E_UNTRUSTED: "local_refused", ErrorCode.E_UNSUPPORTED: "unsupported"}.get(code, "other")
        if isinstance(exc, TimeoutError):
            return "handshake_timeout"
        return "identity_refused" if code is ErrorCode.E_UNTRUSTED else "other"


def connect_agent(route, host, port, timeout, profile, observer=None, *, relay: Relay | None = None):
    """Direct puis au plus un repli TCP explicite, avant toute négociation.

    ``observer(chemin, issue, tcp_ms, handshake_ms)`` est appelé exactement une fois par tentative,
    avec ``None`` pour une phase non atteinte. Il ne reçoit ni adresse ni exception, et sa propre
    défaillance ne change pas le résultat de la connexion. Pour le relais seul,
    un cinquième argument indique le motif TCP. Les deux adresses sont numériques en mode repli.
    """
    if relay is not None:
        if not isinstance(relay, Relay):
            raise ProtocolError(ErrorCode.E_MALFORMED, "configuration de relais invalide")
        host, port = endpoint(host, port)
        duration(timeout)
        if (host, port) == endpoint(relay.host, relay.port):
            raise ProtocolError(ErrorCode.E_MALFORMED, "chemins identiques")
    reason = None
    for path in ("direct", "relay"):
        attempt = _Attempt()
        budget = timeout
        if relay is not None:
            budget = min(timeout, relay.direct_tcp_s if path == "direct" else relay.relay_tcp_s)
        try:
            return _connect_once(route, host, port, timeout, profile, observer, attempt, path, reason, budget)
        except ProtocolError as exc:
            if relay is None or reason is not None or exc.code != ErrorCode.E_PEER_LOST or not attempt.retry:
                raise
            reason = attempt.retry
            host, port = relay.host, relay.port


def _connect_once(route, host, port, timeout, profile, observer, attempt, path, reason, budget):
    outcome, attempt.retry = "other", None
    try:
        link = _dial(route, host, port, timeout, profile, attempt, budget)
        outcome = "ok"
        return link
    except BaseException as exc:
        outcome = attempt.outcome(exc)
        if isinstance(exc, OSError):
            if attempt.phase == "tcp" and (isinstance(exc, (TimeoutError, ConnectionRefusedError))
                    or exc.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH)):
                attempt.retry = outcome
            raise ProtocolError(ErrorCode.E_PEER_LOST, "agent inaccessible") from None
        raise
    finally:
        attempt.enter("local")  # arrête le chronomètre de la phase interrompue
        if observer is not None:
            try:
                args = (path, outcome, attempt.ms.get("tcp"), attempt.ms.get("handshake"))
                observer(*args) if reason is None else observer(*args, reason)
            except Exception:
                pass


def _dial(route, host, port, timeout, profile, attempt, budget):
    if not isinstance(route, Route) or profile is not route.profile:
        _deny("profil de route inattendu")
    route.check(True)
    attempt.enter("tcp")
    sock = socket.create_connection((host, port), timeout=min(budget, NEGOTIATION_S))
    attempt.enter("local")  # _Channel revérifie la route avant d'envoyer quoi que ce soit
    try:
        sock.settimeout(timeout)
        link = Link(_Channel(sock, route, True, attempt))
        attempt.enter("local")
        return link
    except BaseException:
        sock.close()
        raise


def serve_agent(sock, route, worker_port, timeout=30.0):
    """Traite une connexion acceptée. L'agent fixe la destination locale."""
    with sock:
        sock.settimeout(timeout)
        try:
            channel = _Channel(sock, route, False)
        except OSError:
            raise ProtocolError(ErrorCode.E_PEER_LOST, "négociation interrompue") from None
        remote = Link(channel)
        local = Link.connect(LOOPBACK, worker_port, timeout)
        _relay(remote, local, route, timeout)


def forward_agent(sock, route, host, port, timeout=30.0, observer=None, *, relay=None):
    """Entrée locale d'un étage amont, destination fixée par l'agent."""
    with sock:
        if sock.getsockname()[0] != LOOPBACK or sock.getpeername()[0] != LOOPBACK:
            _deny("entrée de worker non locale")
        remote = connect_agent(route, host, port, timeout, route.profile, observer, relay=relay)
        _relay(Link(sock), remote, route, timeout)


class AgentServer:
    """Écoute persistante et bornée : chaque connexion acceptée est confiée à ``relay(sock)``.

    ``outcomes`` compte les fins de relais par code d'erreur, sans adresse ni contenu.
    Une fermeture ordinaire du lien est comptée ``E_PEER_LOST``.
    ``allowed`` : adresses IP admises, filtrées avant de prendre une place. Sans ce filtre, un
    hôte non authentifié peut encore occuper une place pendant ``NEGOTIATION_S``.
    """

    def __init__(self, listener, relay, max_links=4, allowed=None):
        self.allowed = None if allowed is None else frozenset(allowed)
        self.listener, self.relay, self.max_links = listener, relay, max_links
        self.address = listener.getsockname()[:2]
        self.outcomes = Counter()
        self._lock = threading.Lock()
        self._links = {}
        self._closed = False
        listener.settimeout(None)
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def _accept(self):
        while True:
            try:
                sock, peer = self.listener.accept()
            except OSError:
                if self._closed:
                    return
                time.sleep(0.05)  # connexion abandonnée avant accept ou manque de descripteurs
                continue
            with self._lock:
                if self.allowed is not None and peer[0] not in self.allowed:
                    self.outcomes["E_UNTRUSTED"] += 1
                    sock.close()
                    continue
                if self._closed or len(self._links) >= self.max_links:
                    self.outcomes["E_NO_CAPACITY"] += 1
                    sock.close()
                    continue
                thread = threading.Thread(target=self._run, args=(sock,), daemon=True)
                self._links[sock] = thread
                thread.start()

    def _run(self, sock):
        outcome = "E_INTERNAL"
        try:
            self.relay(sock)
            outcome = "OK"
        except P2PError as exc:
            outcome = exc.code.value
        except OSError:
            outcome = "E_PEER_LOST"
        finally:
            sock.close()
            with self._lock:
                self.outcomes[outcome] += 1
                del self._links[sock]

    def close(self, timeout=3 * NEGOTIATION_S):
        """Délai commun à tous les fils ; un relais encore en négociation se termine de lui-même."""
        deadline = time.monotonic() + timeout
        with self._lock:
            self._closed = True
            links = list(self._links.items())
        for sock in (self.listener, *(s for s, _ in links)):
            try:
                sock.shutdown(socket.SHUT_RDWR)  # réveille accept et recv sous Linux
            except OSError:
                pass
            sock.close()
        for thread in (self._thread, *(t for _, t in links)):
            thread.join(max(0.0, deadline - time.monotonic()))


def _relay(up, down, route, timeout):
    failures = []

    def reply():
        try:
            while True:
                up.send(down.recv())
        except P2PError as exc:
            failures.append(exc)
        finally:
            up.close()

    thread = threading.Thread(target=reply, daemon=True)
    try:
        up.settimeout(timeout)
        down.settimeout(timeout)
        thread.start()
        while True:
            frame = up.recv()
            if isinstance(up.sock, _Channel):
                up.sock.check()
            if frame.message_type is MessageType.SESSION_OPEN and frame.control.privacy is not route.profile:
                _deny("profil de session incompatible avec la route")
            down.send(frame)
    finally:
        up.close()
        down.close()
        if thread.ident is not None:
            thread.join(timeout)
        # Un défaut d'intégrité du sens retour ne doit pas passer pour une fermeture ordinaire.
        if failures and failures[0].code is not ErrorCode.E_PEER_LOST:
            raise failures[0]
