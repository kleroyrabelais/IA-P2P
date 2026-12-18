"""Admission distante d'un worker exclusif, bornée par la vie du canal."""
from contextlib import contextmanager
from threading import Lock
from time import monotonic

from .admission import ResourceBudget
from .errors import AdmissionError, ErrorCode


class WorkerSlot:
    """Un emplacement de capacité locale fixe. Les callbacks sont locaux et bornés.

    Le transport authentifié doit signaler toute rupture en levant une exception.
    Le demandeur ne fixe ni le quota, ni la commande de lancement, ni le TTL.
    """

    def __init__(self, capacity, *, clock=monotonic):
        self._budget = ResourceBudget(capacity)
        self._clock = clock
        self._busy = Lock()
        self._blocked = False

    @property
    def used(self):
        return self._budget.used()

    @contextmanager
    def transaction(self, session_id, *, ttl, launch, open_session, checkpoint):
        """N'exposer le worker qu'après l'ACK réel et la validation du coordinateur."""
        if not self._busy.acquire(blocking=False):
            raise AdmissionError(ErrorCode.E_BACKPRESSURE, "emplacement occupé")
        try:
            if self._blocked:
                raise AdmissionError(ErrorCode.E_NO_CAPACITY, "arrêt du worker non vérifié")
            lease = self._budget.reserve(session_id, self._budget.capacity, ttl, self._clock())
            worker = None
            try:
                def alive():
                    now = self._clock()
                    if now >= lease.expires_at:
                        raise AdmissionError(ErrorCode.E_INVALID_STATE, "bail échu")
                    if worker is not None and worker.proc.poll() is not None:
                        raise AdmissionError(ErrorCode.E_PEER_LOST, "worker arrêté")
                    return now

                checkpoint("reserved")
                alive()
                worker = launch()
                alive()
                checkpoint("started")
                alive()
                open_session(worker)
                alive()
                checkpoint("opened")
                self._budget.confirm(lease.lease_id, alive())
                checkpoint("confirmed")
                if worker.proc.poll() is not None:
                    raise AdmissionError(ErrorCode.E_PEER_LOST, "worker arrêté")
                yield worker
            finally:
                # Ne rendre le budget qu'après destruction, y compris si l'ACK est perdu.
                if worker is not None:
                    self._blocked = True
                    worker.stop()
                    if worker.proc.poll() is None:
                        raise AdmissionError(ErrorCode.E_INTERNAL, "worker encore actif")
                    self._blocked = False
                if lease.active:
                    self._budget.release(lease.lease_id)
        finally:
            self._busy.release()
