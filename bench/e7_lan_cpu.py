"""T-043 : perte réelle du dernier worker CPU, après calcul et avant livraison.

Banc à une session, un pas en vol, 2 étages de développement et secours local
chaud. L'arrêt ne peut être armé que sur le portable via son option --panne.
"""
import json
import os
from contextlib import ExitStack, closing
from queue import Queue, Empty
from time import perf_counter

from p2pinfer.errors import ErrorCode, P2PError, ProtocolError
from p2pinfer.journal import BoundaryJournal, ReplayIdentity
from p2pinfer.lan import _Channel, connect_agent
from p2pinfer.model import PartitionSpec
from p2pinfer.pipeline_client import reference_generate
from p2pinfer.protocol import MessageType as T, decode_frame, encode_frame
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import (Link, decode_token_reply, handshake_initiator, handshake_responder,
                             launch_worker, local_fingerprint, make_hello, numeric_class)
from scripts.test_lan_cpu import CUT, MODEL

LOSS = 16
COUNT = 64
PROMPT_LEN = 16


def require(condition, reason):
    if not condition:
        raise ProtocolError(ErrorCode.E_INVALID_STATE, reason)


def receive(link, kind):
    frame = link.recv()
    if frame.message_type == T.ERROR:
        raise frame.control.to_exception()
    require(frame.message_type == kind, "type de trame inattendu")
    return frame


def hello():
    return make_hello(MODEL, local_fingerprint(MODEL, 7), numeric_class(MODEL, 1), 1)


def exchange(link, frame, vocab_size=MODEL.vocab_size):
    link.send(frame)
    opening = frame.message_type == T.SESSION_OPEN
    reply = receive(link, T.SESSION_ACK if opening else T.ACTIVATION)
    require((reply.session_id, reply.operation_id) == (frame.session_id, frame.operation_id),
            "réponse hors opération")
    if opening:
        require(reply.control.max_context == frame.control.max_context, "réservation différente")
        return reply
    decode_token_reply(reply, frame.sequence_id, vocab_size, 1)
    credit = receive(link, T.CREDIT)
    require(credit.control.credits == 1, "crédit inattendu")
    return reply, credit


def interrupt(sock, route, worker, *, greeting=None, vocab_size=MODEL.vocab_size):
    """Le dernier résultat est délibérément retenu avant l'arrêt du processus."""
    sock.settimeout(60)
    channel = _Channel(sock, route, False)
    with closing(Link(channel)) as up, closing(Link.connect(worker.host, worker.port, 10)) as down:
        down.settimeout(30)
        greeting = greeting or hello()
        handshake_responder(up, greeting, lambda: handshake_initiator(down, greeting))
        opening = receive(up, T.SESSION_OPEN)
        channel.check()
        require(opening.control.privacy is route.profile, "profil incompatible")
        up.send(exchange(down, opening))
        for seq in range(LOSS + 1):
            frame = receive(up, T.ACTIVATION)
            channel.check()
            require(frame.session_id == opening.session_id and frame.sequence_id == seq, "pas hors session")
            reply, credit = exchange(down, frame, vocab_size)
            if seq == LOSS:
                worker.stop()
                require(worker.proc.poll() is not None, "worker toujours actif")
                print(json.dumps({"worker_stopped": True, "delivered": seq, "withheld_index": seq}), flush=True)
                return
            up.send(reply)
            up.send(credit)


class Recovery:
    def __init__(self, model=MODEL):
        self.model = model
        self.events = Queue(maxsize=1)
        self.report = {}

    def generate(self, pipe, reference=None):
        sid = os.urandom(16)
        prompt = list(range(1, PROMPT_LEN + 1))
        params = SamplingParams(temperature=0.0)
        expected = reference if reference is not None else reference_generate(self.model, 7, prompt, COUNT, params, sid)
        seen = []

        def confirm(index, token):
            require(index == len(seen) and token == expected[index], "confirmation divergente")
            seen.append(token)
            self.events.put_nowait((index, token, perf_counter()))

        result = pipe.generate(prompt, COUNT, params, session_id=sid, on_token=confirm)
        require(not result.cancelled and result.tokens == seen == expected and len(seen) == COUNT,
                "suite incomplète ou divergente")
        self.report.update(generated_count=len(seen), same_as_reference=True, contiguous_indices=True)
        return self.report

    def bridge(self, conn, route, peer, port, timeout):
        with ExitStack() as stack:
            up = stack.enter_context(closing(Link(conn)))
            up.settimeout(timeout)
            remote = stack.enter_context(closing(connect_agent(route, peer, port, timeout, route.profile)))
            handshake_responder(up, hello(), lambda: handshake_initiator(remote, hello()))
            spare = launch_worker(7, CUT, MODEL.n_layers)
            stack.callback(spare.stop)
            local = stack.enter_context(closing(Link.connect(spare.host, spare.port, timeout)))
            local.settimeout(timeout)
            handshake_initiator(local, hello())
            opening = receive(up, T.SESSION_OPEN)
            require(opening.control.privacy is route.profile, "profil incompatible")
            identity = ReplayIdentity(MODEL, PartitionSpec(CUT, MODEL.n_layers, False, True),
                                      local_fingerprint(MODEL, 7), numeric_class(MODEL, 1))
            require(opening.control.manifest_sha256 == identity.model_fingerprint and
                    opening.control.numeric_class == identity.numeric_class, "identité incompatible")
            journal = stack.enter_context(BoundaryJournal(identity, opening.session_id,
                                                          opening.control.max_context, 1 << 20))
            up.send(exchange(remote, opening))
            self._run(up, remote, local, opening, journal)
        self.report["journal_zeroed"] = not any(journal._data)
        require(self.report["journal_zeroed"], "journal non effacé")

    def _run(self, up, remote, local, opening, journal):
        confirmed = []
        active = remote
        previous = None
        for seq in range(COUNT):
            frame = receive(up, T.ACTIVATION)
            require(frame.sequence_id == seq, "séquence amont incorrecte")
            journal.append(encode_frame(frame))
            try:
                reply, credit = exchange(active, frame, self.model.vocab_size)
            except P2PError as exc:
                if exc.code != ErrorCode.E_PEER_LOST or active is not remote or not confirmed:
                    raise
                lost = perf_counter()
                remote.close()
                self._restore(local, opening, journal, confirmed)
                restored = perf_counter()
                active = local
                reply, credit = exchange(active, frame, self.model.vocab_size)
                self.report.update(resume_index=seq, replay_ms=(restored-lost)*1000,
                                   replayed_entries=len(confirmed), restored_positions=journal.confirmed_position)
            up.send(reply)
            up.send(credit)
            try:
                index, token, when = self.events.get(timeout=15)
            except Empty:
                raise ProtocolError(ErrorCode.E_PEER_LOST, "confirmation client absente") from None
            require(index == seq, "confirmation client hors séquence")
            journal.confirm(index)
            confirmed.append(token)
            if self.report.get("resume_index") == seq:
                self.report.update(loss_to_confirmation_ms=(when-lost)*1000,
                                   confirmation_gap_ms=(when-previous)*1000)
            previous = when
        require(active is local and self.report["resume_index"] == LOSS, "panne attendue non observée")

    def _restore(self, local, opening, journal, confirmed):
        exchange(local, opening)
        count = size = 0

        def replay(packet):
            nonlocal count, size
            frame = decode_frame(packet)
            require(frame.sequence_id == count and count < len(confirmed), "suffixe non confirmé")
            reply, _ = exchange(local, frame, self.model.vocab_size)
            token, _ = decode_token_reply(reply, count, self.model.vocab_size, 1)
            require(token == confirmed[count], "rejeu divergent")
            count += 1
            size += len(packet)
            return packet

        with journal.copy_confirmed(replay):
            require(count == len(confirmed), "rejeu tronqué")
        self.report["replayed_bytes"] = size
