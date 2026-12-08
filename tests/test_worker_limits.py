"""Plafonds par session et par type de message, dtypes négociés, sur un worker réel (CDC §7.5)."""

from __future__ import annotations

import threading

import numpy as np
import pytest
import torch

from p2pinfer.errors import ErrorCode, ProtocolError
from p2pinfer.model import ModelConfig
from p2pinfer.protocol import HEADER_SIZE, Frame, FrameHeader, MessageType, Phase, SamplingState, tensor_from_array
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import (
    LINK_MESSAGE_TYPES, SAMPLED_TOKEN, TOKEN_IDS, Link, SessionBudget, StageWorker, handshake_initiator,
    local_fingerprint, make_hello, numeric_class, session_open_from_params,
)

CFG = ModelConfig()
SEED = 7
TIMEOUT = 20.0
PROMPT = list(range(1, 41))


def _sid(i: int) -> bytes:
    return bytes([i]) * 16


# --------------------------------------------------------------------------- SessionBudget


def test_budget_session_and_type_caps():
    b = SessionBudget(max_session_bytes=1000, max_type_bytes={MessageType.SESSION_OPEN: 300})
    b.charge(_sid(1), MessageType.SESSION_OPEN, 300)
    with pytest.raises(ProtocolError) as ei:
        b.charge(_sid(1), MessageType.SESSION_OPEN, 1)
    assert ei.value.code is ErrorCode.E_LIMIT
    b.charge(_sid(1), MessageType.ACTIVATION, 700)
    with pytest.raises(ProtocolError):
        b.charge(_sid(1), MessageType.ACTIVATION, 1)
    assert b.used(_sid(1)) == 1000 and b.used(_sid(1), MessageType.SESSION_OPEN) == 300  # refus non imputé
    b.charge(_sid(2), MessageType.ACTIVATION, 1000)  # plafond indépendant par session
    b.release(_sid(1))
    assert b.used(_sid(1)) == 0 and b.used(_sid(1), MessageType.ACTIVATION) == 0
    b.charge(_sid(1), MessageType.ACTIVATION, 10)


def test_budget_ignores_link_messages_and_bounds_sessions():
    b = SessionBudget(max_session_bytes=10, max_sessions=2)
    for mt in LINK_MESSAGE_TYPES:
        b.charge(_sid(1), mt, 1 << 30)
    assert len(b) == 0
    b.charge(_sid(1), MessageType.ACTIVATION, 1)
    b.charge(_sid(2), MessageType.ACTIVATION, 1)
    with pytest.raises(ProtocolError) as ei:
        b.charge(_sid(3), MessageType.ACTIVATION, 1)
    assert ei.value.code is ErrorCode.E_LIMIT
    hdr = FrameHeader(1, MessageType.ACTIVATION, 0, _sid(1), 0, 0, 0, Phase.DECODE, 1, 9)
    with pytest.raises(ProtocolError):
        b.charge_header(hdr)  # 60 + 9 octets > 10
    with pytest.raises(ValueError):
        SessionBudget(max_session_bytes=0)


# --------------------------------------------------------------------------- worker réel


@pytest.fixture
def serve():
    threads, det = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    workers = []

    def start(**kw):
        w = StageWorker(CFG, SEED, 0, CFG.n_layers, **kw)
        host, port = w.bind()
        threading.Thread(target=w.serve_forever, daemon=True).start()
        workers.append(w)
        link = Link.connect(host, port, TIMEOUT)
        link.settimeout(TIMEOUT)
        handshake_initiator(link, make_hello(CFG, local_fingerprint(CFG, SEED), w.numeric_class, 4))
        return w, link

    yield start
    for w in workers:
        w.close()
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(det)


def _open(link, op, sid, n=2):
    body = session_open_from_params(SamplingParams(temperature=0.0), len(PROMPT) + n - 1,
                                    numeric_class(CFG, 1), local_fingerprint(CFG, SEED))
    link.send(Frame(MessageType.SESSION_OPEN, sid, op, control=body))


def _prefill(op, sid):
    return Frame(MessageType.ACTIVATION, sid, op, 0, 0, Phase.PREFILL,
                 (tensor_from_array(TOKEN_IDS, torch.tensor(PROMPT, dtype=torch.int64)),), SamplingState(0, 0, 0))


def _until(link, pred):
    frames = []
    while not any(pred(f) for f in frames):
        frames.append(link.recv())
    return frames


def _is(mt):
    return lambda f: f.message_type is mt


def test_session_byte_cap_refuses_frame_and_keeps_link(serve):
    prefill_bytes = HEADER_SIZE + 200 + 8 * len(PROMPT)
    _, link = serve(budget_factory=lambda: SessionBudget(max_session_bytes=prefill_bytes))
    _open(link, 1, _sid(1))
    _until(link, _is(MessageType.SESSION_ACK))
    link.send(_prefill(2, _sid(1)))  # ouverture + prefill > plafond de session
    frames = _until(link, _is(MessageType.ERROR))
    err = [f for f in frames if f.message_type is MessageType.ERROR][0].control
    assert err.code is ErrorCode.E_LIMIT and err.ref_operation_id == 2
    frames = _until(link, _is(MessageType.CREDIT))  # crédit consommé par la trame refusée rendu
    # flux toujours aligné : une nouvelle session est acquittée, son prefill est refusé à son tour
    _open(link, 3, _sid(2))
    _until(link, _is(MessageType.SESSION_ACK))
    link.send(_prefill(4, _sid(2)))
    frames = _until(link, lambda f: f.message_type in (MessageType.ACTIVATION, MessageType.ERROR))
    last = frames[-1]
    assert last.message_type is MessageType.ERROR and last.control.code is ErrorCode.E_LIMIT
    # avec un plafond large, la même séquence aboutit
    _, link2 = serve()
    _open(link2, 1, _sid(1))
    _until(link2, _is(MessageType.SESSION_ACK))
    link2.send(_prefill(2, _sid(1)))
    frames = _until(link2, _is(MessageType.ACTIVATION))
    rep = [f for f in frames if f.message_type is MessageType.ACTIVATION][0]
    assert {t.name_id for t in rep.tensors} >= {SAMPLED_TOKEN}
    link.close()
    link2.close()


def test_per_type_cap_on_session_open(serve):
    _, link = serve(budget_factory=lambda: SessionBudget(max_type_bytes={MessageType.SESSION_OPEN: 100}))
    _open(link, 1, _sid(1))
    frames = _until(link, _is(MessageType.ERROR))
    err = [f for f in frames if f.message_type is MessageType.ERROR][0].control
    assert err.code is ErrorCode.E_LIMIT and err.ref_operation_id == 1
    link.send(Frame(MessageType.HEARTBEAT, _sid(1)))  # le lien reste ouvert
    link.send(_prefill(2, _sid(1)))
    frames = _until(link, _is(MessageType.ERROR))
    assert [f for f in frames if f.message_type is MessageType.ERROR][0].control.code is ErrorCode.E_INVALID_STATE
    link.close()


def test_worker_rejects_non_negotiated_dtype(serve):
    _, link = serve()
    f16 = Frame(MessageType.ACTIVATION, _sid(1), 1, 0, 0, Phase.PREFILL,
                (tensor_from_array(TOKEN_IDS, np.ones(4, dtype=np.float16)),), SamplingState(0, 0, 0))
    link.send(f16)
    frames = _until(link, _is(MessageType.ERROR))
    assert [f for f in frames if f.message_type is MessageType.ERROR][0].control.code is ErrorCode.E_NUMERIC_CLASS
    link.close()


# --------------------------------------------------------------------------- plafonds globaux (revue T-022)


def test_global_kv_budget_refuses_open_before_allocation(serve):
    w, link = serve(kv_budget_bytes=1)
    _open(link, 1, _sid(1))
    frames = _until(link, lambda f: f.message_type in (MessageType.SESSION_ACK, MessageType.ERROR))
    err = frames[-1]
    assert err.message_type is MessageType.ERROR and err.control.code is ErrorCode.E_NO_CAPACITY
    assert err.control.ref_operation_id == 1
    assert not w.engine._sessions  # rien n'est resté alloué
    link.close()


def test_connection_cap_is_global_and_explicit(serve):
    import time

    from p2pinfer.errors import P2PError

    w, link = serve(max_connections=1)
    host, port = w._server.getsockname()[:2]
    second = Link.connect(host, port, TIMEOUT)
    second.settimeout(TIMEOUT)
    with pytest.raises(P2PError) as ei:
        handshake_initiator(second, make_hello(CFG, local_fingerprint(CFG, SEED), w.numeric_class, 4))
    assert ei.value.code is ErrorCode.E_NO_CAPACITY
    second.close()
    link.close()  # la place est rendue
    deadline = time.monotonic() + TIMEOUT
    while w._active and time.monotonic() < deadline:
        time.sleep(0.01)
    third = Link.connect(host, port, TIMEOUT)
    third.settimeout(TIMEOUT)
    handshake_initiator(third, make_hello(CFG, local_fingerprint(CFG, SEED), w.numeric_class, 4))
    third.close()
    with pytest.raises(ProtocolError):
        StageWorker(CFG, SEED, 0, CFG.n_layers, max_connections=0)
