"""Supervision sérialisée du dernier étage. Un seul pas en vol par session."""
import re

from .errors import ErrorCode, SessionError
from .health import HealthDetector
from .hedging import DecodeStep, HedgeController, StageIdentity
from .session import Session


def check(ok):
    if not ok:
        raise SessionError(ErrorCode.E_INVALID_STATE, "transition de reprise invalide")


class Supervisor:
    """Le transport fournit les identités vérifiées et exécute les annulations."""

    def __init__(self, session: Session, primary: str, *, health=None):
        self.session = session
        self.active = primary
        self.health = health or HealthDetector()
        self.hedges = HedgeController(session)
        self.pending = None
        self._resume_identity = None
        self.switched = False
        self.drained = False

    def begin(self, identity: StageIdentity):
        check(not self.drained and self.pending is None)
        check(self._resume_identity is None or self._resume_identity == identity)
        index = self.session.ledger.next_index
        op = f"step-{index}-{int(self.switched)}"
        step = DecodeStep(op, index, self.active, identity, 1, True)
        check(self.hedges.begin(step))
        self.health.start(op, self.active, "decode" if index else "prefill")
        self.pending = step
        self._resume_identity = None
        return step

    def hedge(self, peer, replica):
        step = self.pending
        if self.switched or step is None:
            return False
        timing = self.health.timing(step.operation_id)
        return timing.overdue and self.hedges.try_hedge(
            step, peer, replica, replica="mirror", elapsed_ms=int(timing.elapsed * 1000))

    def accept(self, step, peer, token):
        if self.pending != step:
            return None
        op = step.operation_id
        elapsed = self.health.timing(op).elapsed
        winner = self.hedges.accept(step, peer, valid=True, token_id=token,
                                    elapsed_ms=int(elapsed * 1000))
        check(winner is not None)
        primary_won = peer == self.active
        self.health.finish(op, success=primary_won)
        if primary_won:
            self.health.received()
        else:
            self.active, self.switched = peer, True
        self.pending = None
        return winner

    def drain(self):
        self.drained = True
        if self.pending is None:
            return ()
        op = self.pending.operation_id
        self._resume_identity = self.pending.identity
        self.health.finish(op, success=False)
        self.pending = None
        return self.hedges.abort(op)

    def recover(self, expected, peer, *, mirror=None, restore=None):
        """Après drainage, exiger un miroir exact ou vérifier le résultat du rejeu."""
        check(self.drained and not self.switched and peer != self.active)
        check(type(expected) is StageIdentity and expected.session_id == self.session.session_id)
        check(self._resume_identity is None or self._resume_identity == expected)
        check(type(peer) is str and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", peer))
        if mirror is not None:
            check(type(mirror) is StageIdentity and mirror == expected)
            mode = "mirror"
        else:
            check(restore is not None)
            rebuilt = restore()
            check(type(rebuilt) is StageIdentity and rebuilt == expected)
            mode = "journal"
        self.active, self.switched, self.drained = peer, True, False
        self._resume_identity = expected
        return mode
