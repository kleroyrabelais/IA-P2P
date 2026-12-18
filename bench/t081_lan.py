"""T-081. Avec scripts.test_lan_cpu ryzen, ajouter --panne pour mirror, dual, journal."""
import argparse
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, sleep

from bench.e7_lan_cpu import COUNT, LOSS, Recovery, exchange, hello, receive, require
from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.hedging import StageIdentity
from p2pinfer.protocol import MessageType as T, encode_frame
from p2pinfer.session import Session, SessionState
from p2pinfer.supervisor import Supervisor
from p2pinfer.worker import Link, decode_token_reply, handshake_initiator, launch_worker
from scripts.test_lan_cpu import CUT, MODEL, address, principal


def value(reply, seq):
    return decode_token_reply(reply, seq, MODEL.vocab_size, 1)[0]


class Trial(Recovery):
    def __init__(self, case):
        super().__init__()
        self.case = case

    def _run(self, up, remote, local, opening, journal):
        with ExitStack() as stack:
            self.run_steps(stack, up, remote, local, opening, journal)

    def run_steps(self, stack, up, remote, local, opening, journal):
        sid = journal.session_id.hex()
        session = Session(sid, 0, {}, 1, max_tokens=COUNT)
        for state in ("ADMITTING", "LOADING", "READY", "PREFILL", "DECODE"):
            session.transition(SessionState[state], "lan", 0)
        control = Supervisor(session, "remote")
        links = {"remote": remote, "local": local}
        warm = self.case != "journal"
        if warm:
            exchange(local, opening)
        confirmed = []
        prefix, mirror = sha256(), sha256()
        self.report.update(case=self.case, replayed_entries=0, cancel=[], mirror_steps=0)

        def identity(digest):
            return StageIdentity(sid, CUT, MODEL.n_layers, journal.identity.model_fingerprint,
                                 journal.identity.numeric_class, journal.confirmed_position,
                                 digest.hexdigest())

        def switch():
            nonlocal warm
            started = perf_counter()
            targets = control.drain()
            self.report["cancel"].extend(targets)
            remote.close()
            if self.case == "dual":
                local.close()
                warm = False
                spare = launch_worker(7, CUT, MODEL.n_layers)
                stack.callback(spare.stop)
                link = stack.enter_context(closing(Link.connect(spare.host, spare.port, 10)))
                link.settimeout(30)
                handshake_initiator(link, hello())
                links["local"] = link

            def restore():
                self._restore(links["local"], opening, journal, confirmed)
                self.report["replayed_entries"] = len(confirmed)
                return identity(prefix)

            mode = control.recover(identity(prefix), "local",
                                   mirror=identity(mirror) if warm else None, restore=restore)
            self.report.update(mode=mode, resume_index=len(confirmed))
            return started

        for seq in range(COUNT):
            frame = receive(up, T.ACTIVATION)
            require(frame.sequence_id == seq, "pas hors séquence")
            packet = encode_frame(frame)
            journal.append(packet)
            started = None
            if seq == LOSS and self.case == "planned":
                started = switch()
            step = control.begin(identity(prefix))
            try:
                reply, credit = exchange(links[control.active], frame)
            except P2PError as exc:
                if (exc.code != ErrorCode.E_PEER_LOST or seq != LOSS
                        or self.case not in ("mirror", "journal", "dual")):
                    raise
                started = switch()
                step = control.begin(identity(prefix))
                reply, credit = exchange(links[control.active], frame)

            if self.case == "late" and seq == 24:
                delayed = reply
                started = perf_counter()
                budget = control.health.timing(step.operation_id).budget
                delay = max(budget, control.hedges.p95_ms(step.identity) / 1000) + .005
                sleep(delay)
                require(control.hedge("local", identity(mirror)), "copie refusée")
                reply, credit = exchange(local, frame)
                require(value(delayed, seq) == value(reply, seq), "réponses divergentes")
                winner = control.accept(step, "local", value(reply, seq))
                require(winner.cancel == "remote", "annulation incorrecte")
                links[winner.cancel].close()
                require(control.accept(step, "remote", value(delayed, seq)) is None, "double livraison")
                self.report.update(mode="hedge", resume_index=seq, cancel=[winner.cancel],
                                   injected_ms=delay*1000, late_ignored=True)
            else:
                if warm and not control.switched:
                    other, _ = exchange(local, frame)
                    require(value(other, seq) == value(reply, seq), "miroir divergent")
                    mirror.update(packet)
                    self.report["mirror_steps"] += 1
                winner = control.accept(step, control.active, value(reply, seq))
                require(winner.cancel is None, "annulation inattendue")

            up.send(reply)
            up.send(credit)
            index, token, when = self.events.get(timeout=15)
            require(index == seq and token == value(reply, seq), "confirmation incorrecte")
            journal.confirm(index)
            prefix.update(packet)
            confirmed.append(token)
            if started is not None:
                self.report.update(switch_to_confirmation_ms=(when-started)*1000)
        require(control.switched and not control.drain() and session.ledger.next_index == COUNT,
                "reprise ou drainage incomplet")
        self.report["hedges"] = control.hedges.work[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["principal"])
    parser.add_argument("peer", type=address)
    parser.add_argument("--case", choices=["mirror", "journal", "dual", "late", "planned"], required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    trial = Trial(args.case)
    report = principal(args.peer, experiment=trial.generate, bridge=trial.bridge)
    output = json.dumps(report, allow_nan=False)
    args.report.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
