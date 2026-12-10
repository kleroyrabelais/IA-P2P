"""Pipeline à deux processus sur 127.0.0.1 (CDC §16.5 critères 1, 3, 4, 7, 8 ; profil 0 du §1.6).

Les workers sont de vrais sous-processus sur ports éphémères ; tous les liens ont des délais.
"""

from __future__ import annotations

import socket
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace

import pytest
import torch

from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.memory import kv_bytes_per_token
from p2pinfer.model import ModelConfig
from p2pinfer.pipeline_client import PipelineClient, PipelineConfig, reference_generate
from p2pinfer.protocol import (
    Frame, MessageType, Phase, SamplingState, encode_frame, tensor_from_array, tensor_to_numpy,
)
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import (
    HOP_STATS, PROMPT_HISTORY,
    SAMPLED_TOKEN, TOKEN_IDS, Link, StageWorker, handshake_initiator, launch_worker, local_fingerprint, make_hello,
    numeric_class, session_open_from_params,
)

SEED = 7
CUT = 3
CFG = ModelConfig()
PROMPT = [1, 2, 3, 4, 5]
TIMEOUT = 20.0
SID = bytes(range(16))


def _pair(seed0=SEED, seed1=SEED, credit0=4):
    w1 = launch_worker(seed1, CUT, CFG.n_layers)
    try:
        w0 = launch_worker(seed0, 0, CUT, next_hop=(w1.host, w1.port), credit=credit0)
    except BaseException:
        w1.stop()
        raise
    return w0, w1


@pytest.fixture(scope="module")
def pipeline():
    w0, w1 = _pair()
    yield w0, w1
    w0.stop()
    w1.stop()


def _client(port, seed=SEED, **kw):
    return PipelineClient(PipelineConfig.for_local_model(CFG, seed, port, timeout_s=TIMEOUT, **kw))


def _raw_link(port):
    link = Link.connect("127.0.0.1", port, TIMEOUT)
    link.settimeout(TIMEOUT)
    hello = make_hello(CFG, local_fingerprint(CFG, SEED), numeric_class(CFG, 1), 4)
    neg = handshake_initiator(link, hello)
    return link, neg


def _open_frame(op, sid=SID, params=None, n=4, **kw):
    params = params or SamplingParams(temperature=0.0)
    body = session_open_from_params(params, len(PROMPT) + n - 1, numeric_class(CFG, 1),
                                    local_fingerprint(CFG, SEED), **kw)
    return Frame(MessageType.SESSION_OPEN, sid, op, control=body)


def _open(link, op, sid=SID, params=None, n=4):
    link.send(_open_frame(op, sid, params, n))
    frames = _collect(link, lambda fr: any(x.message_type in (MessageType.SESSION_ACK, MessageType.ERROR)
                                           for x in fr))
    ack = [x for x in frames if x.message_type in (MessageType.SESSION_ACK, MessageType.ERROR)][0]
    assert ack.message_type is MessageType.SESSION_ACK, ack.control
    assert ack.operation_id == op and ack.control.max_context == len(PROMPT) + n - 1


def _prefill_frame(op, sid=SID, params=None):
    params = params or SamplingParams(temperature=0.0)
    return Frame(MessageType.ACTIVATION, sid, op, 0, 0, Phase.PREFILL,
                 (tensor_from_array(TOKEN_IDS, torch.tensor(PROMPT, dtype=torch.int64)),),
                 SamplingState(params.seed, 0, 0))


def _token(frame):
    t = {x.name_id: x for x in frame.tensors}[SAMPLED_TOKEN]
    return int(tensor_to_numpy(t)[0])


def _collect(link, until):
    """Lit des trames jusqu'à ce que ``until(frames)`` soit vrai."""
    frames = []
    while not until(frames):
        frames.append(link.recv())
    return frames


# --------------------------------------------------------------------------- écoute / handshake


def test_workers_listen_on_loopback_only(pipeline):
    w0, w1 = pipeline
    assert w0.host == "127.0.0.1" and w1.host == "127.0.0.1"
    lan_ip = socket.gethostbyname(socket.gethostname())
    if not lan_ip.startswith("127."):
        with pytest.raises(OSError):
            socket.create_connection((lan_ip, w0.port), timeout=2).close()


def test_non_loopback_bind_refused():
    with pytest.raises(P2PError) as ei:
        launch_worker(SEED, 0, CFG.n_layers, host="0.0.0.0")
    assert ei.value.code is ErrorCode.E_UNSUPPORTED


def test_handshake_rejects_mismatched_manifest(pipeline):
    w0, _ = pipeline
    c = _client(w0.port, seed=SEED + 1)
    with pytest.raises(P2PError) as ei:
        c.connect()
    assert ei.value.code is ErrorCode.E_MANIFEST_MISMATCH
    assert c.link is None


def test_handshake_rejects_numeric_class_mismatch(pipeline):
    w0, _ = pipeline
    cfg = PipelineConfig(CFG, local_fingerprint(CFG, SEED), numeric_class(CFG, 3), w0.port, timeout_s=TIMEOUT)
    with pytest.raises(P2PError) as ei:
        PipelineClient(cfg).connect()
    assert ei.value.code is ErrorCode.E_NUMERIC_CLASS


def test_downstream_manifest_mismatch_propagates():
    w0, w1 = _pair(seed0=SEED, seed1=SEED + 1)
    try:
        with pytest.raises(P2PError) as ei:
            _client(w0.port).connect()
        assert ei.value.code is ErrorCode.E_MANIFEST_MISMATCH
    finally:
        w0.stop()
        w1.stop()


def test_garbage_before_hello_is_refused(pipeline):
    w0, _ = pipeline
    link = Link.connect("127.0.0.1", w0.port, TIMEOUT)
    link.settimeout(TIMEOUT)
    try:
        link.send_raw(b"GARBAGE!" * 16)
        f = link.recv()
        assert f.message_type is MessageType.ERROR and f.control.code is ErrorCode.E_MALFORMED
    finally:
        link.close()


# --------------------------------------------------------------------------- équivalence de coupure


PARAMS = {
    "greedy": SamplingParams(temperature=0.0),
    "t0.8": SamplingParams(temperature=0.8, seed=1234),
    "t0.8_topk_topp": SamplingParams(temperature=0.8, top_k=40, top_p=0.9, seed=99),
    "t0.8_penalties_bias_mask": SamplingParams(
        temperature=0.8, repetition_penalty=1.3, presence_penalty=0.5, frequency_penalty=0.2,
        logit_bias={7: 3.0, 9: -50.0}, seed=5,
        allowed_mask=torch.arange(CFG.vocab_size) % 3 != 0),
}


@pytest.mark.parametrize("name", list(PARAMS))
def test_distributed_equals_monolithic(pipeline, name):
    w0, _ = pipeline
    params, n = PARAMS[name], 24
    ref = reference_generate(CFG, SEED, PROMPT, n, params, SID)
    with _client(w0.port) as c:
        res = c.generate(PROMPT, n, params, session_id=SID)
        # deuxième session sur le même lien : KV libéré puis réservé à neuf
        res2 = c.generate(PROMPT, n, params, session_id=SID)
    assert res.tokens == ref
    assert res2.tokens == ref
    assert res.state["state"] == "CLOSED" and res.state["confirmed_tokens"] == ref
    if name == "t0.8_penalties_bias_mask":
        assert all(t % 3 != 0 for t in ref)


def test_metrics_recorded(pipeline):
    w0, _ = pipeline
    n = 12
    with _client(w0.port) as c:
        res = c.generate(PROMPT, n, SamplingParams(temperature=0.8, seed=3), session_id=SID)
    s = res.metrics.summary()
    assert s["generated_tokens"] == n and s["prompt_tokens"] == len(PROMPT)
    assert s["ttft_s"] > 0 and len(res.metrics.itl_s) == n - 1
    assert 0 < s["itl_p50_s"] <= s["itl_p95_s"]
    assert s["decode_tokens_per_s"] > 0
    assert len(s["bytes_sent_per_hop"]) == 2 and all(b > 0 for b in s["bytes_sent_per_hop"])
    # le saut 1 transporte le flux résiduel float32 : bien plus lourd que les ids du saut 0
    assert s["bytes_sent_per_hop"][1] > s["bytes_sent_per_hop"][0]
    assert len(s["overhead_p50_s_per_hop"]) == 2
    assert all(o is not None and o >= 0 for o in s["overhead_p50_s_per_hop"])
    assert s["bytes_received"] > 0


def test_request_validation_before_sending(pipeline):
    w0, _ = pipeline
    with _client(w0.port) as c:
        with pytest.raises(P2PError) as ei:
            c.generate(PROMPT, CFG.max_context, SamplingParams(temperature=0.0))
        assert ei.value.code is ErrorCode.E_LIMIT
        with pytest.raises(P2PError):
            c.generate([CFG.vocab_size], 2, SamplingParams(temperature=0.0))
        with pytest.raises(P2PError) as ei:
            c.generate(PROMPT, 2, SamplingParams(temperature=0.5, n=2))
        assert ei.value.code is ErrorCode.E_UNSUPPORTED
        # le lien reste utilisable
        assert c.generate(PROMPT, 3, SamplingParams(temperature=0.0), session_id=SID).tokens == \
            reference_generate(CFG, SEED, PROMPT, 3, SamplingParams(temperature=0.0), SID)


# --------------------------------------------------------------------------- annulation, idempotence, crédits


def test_session_open_and_prefill_precede_first_read(pipeline, monkeypatch):
    w0, _ = pipeline
    params = SamplingParams(temperature=0.0)
    with _client(w0.port) as c:
        sent = []
        send, recv = c.link.send, c.link.recv

        def record_send(frame):
            sent.append(frame)
            return send(frame)

        def first_recv():
            assert [f.message_type for f in sent] == [MessageType.SESSION_OPEN, MessageType.ACTIVATION]
            assert sent[0].session_id == sent[1].session_id == SID
            assert sent[1].phase is Phase.PREFILL
            monkeypatch.setattr(c.link, "recv", recv)
            return recv()

        monkeypatch.setattr(c.link, "send", record_send)
        monkeypatch.setattr(c.link, "recv", first_recv)
        assert c.generate(PROMPT, 1, params, session_id=SID).tokens == \
            reference_generate(CFG, SEED, PROMPT, 1, params, SID)


def test_downstream_open_refusal_cancels_prefill_and_link_can_retry(monkeypatch):
    params = SamplingParams(temperature=0.0)
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    bytes_per_token = kv_bytes_per_token(CFG.n_layers - CUT, CFG.n_kv_heads, CFG.head_dim, 4)
    w1 = StageWorker(CFG, SEED, CUT, CFG.n_layers, credit=1, kv_budget_bytes=bytes_per_token * len(PROMPT))
    try:
        address = w1.bind()
        threading.Thread(target=w1.serve_forever, daemon=True).start()
        w0 = launch_worker(SEED, 0, CUT, next_hop=address, credit=1)
        try:
            seen = []
            with _client(w0.port) as c:
                cancel = c._send_cancel
                recv = c.link.recv

                def cancel_after_pending_error(sid):
                    # Décale la livraison de l'erreur du PREFILL jusqu'au prochain appel.
                    pending = _collect(c.link, lambda frames: any(f.message_type is MessageType.ERROR for f in frames))
                    assert pending[-1].control.code is ErrorCode.E_INVALID_STATE
                    replies = iter(pending)
                    monkeypatch.setattr(c.link, "recv", lambda: next(replies, None) or recv())
                    monkeypatch.setattr(c, "_send_cancel", cancel)
                    cancel(sid)

                monkeypatch.setattr(c, "_send_cancel", cancel_after_pending_error)
                # Deux tokens exigent une case KV supplémentaire, refusée par le dernier étage.
                with pytest.raises(P2PError) as ei:
                    c.generate(PROMPT, 2, params, session_id=SID, on_token=lambda i, t: seen.append(t))
                assert ei.value.code is ErrorCode.E_NO_CAPACITY
                assert c.export_state()["state"] == "REJECTED"
                assert c.export_state()["confirmed_tokens"] == seen == []
                # La reprise sur le même lien avec le même id vérifie la libération du KV et du crédit.
                result = c.generate(PROMPT, 1, params, session_id=SID)
                assert result.tokens == reference_generate(CFG, SEED, PROMPT, 1, params, SID)
        finally:
            w0.stop()
    finally:
        w1.close()
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


def test_cancel_stops_and_releases_kv(pipeline):
    w0, _ = pipeline
    params = SamplingParams(temperature=0.8, seed=11)
    ref = reference_generate(CFG, SEED, PROMPT, 10, params, SID)
    with _client(w0.port) as c:
        res = c.generate(PROMPT, 10, params, session_id=SID,
                         on_token=lambda i, t: c.request_cancel() if i == 2 else None)
        assert res.cancelled and res.tokens == ref[:3]
        assert res.state["state"] == "CLOSED"
        assert c.session.journal[-2].kind == "cancel"
        # même session_id réutilisable : les deux étages ont libéré le KV
        assert c.generate(PROMPT, 10, params, session_id=SID).tokens == ref


def test_stream_close_releases_both_workers(pipeline):
    first, _ = pipeline
    params = SamplingParams(seed=11)
    with _client(first.port) as client:
        stream = client.iter_tokens(PROMPT, 10, params, session_id=SID)
        first_token = next(stream)
        stream.close()
        assert client.session.journal[-2].kind == "cancel"
        assert client.generate(PROMPT, 1, params, session_id=SID).tokens == [first_token]


def test_duplicate_operation_id_is_not_reapplied(pipeline):
    w0, _ = pipeline
    ref = reference_generate(CFG, SEED, PROMPT, 2, SamplingParams(temperature=0.0), SID)
    link, _ = _raw_link(w0.port)
    try:
        _open(link, 100, n=2)
        f = _prefill_frame(op=1)
        link.send(f)
        link.send(f)  # doublon (retry)

        def done(fr):
            return (sum(x.message_type is MessageType.CREDIT for x in fr) >= 2
                    and any(x.message_type is MessageType.ACTIVATION for x in fr))
        frames = _collect(link, done)
        replies = [x for x in frames if x.message_type is MessageType.ACTIVATION]
        assert len(replies) == 1 and not any(x.message_type is MessageType.ERROR for x in frames)
        tok0 = _token(replies[0])
        assert tok0 == ref[0]
        # le KV n'a avancé qu'une fois : le pas DECODE suivant à la position 5 est accepté
        dec = Frame(MessageType.ACTIVATION, SID, 2, 1, len(PROMPT), Phase.DECODE,
                    (tensor_from_array(TOKEN_IDS, torch.tensor([tok0], dtype=torch.int64)),),
                    SamplingState(0, 1, 0))
        link.send(dec)
        frames = _collect(link, lambda fr: any(x.message_type in (MessageType.ACTIVATION, MessageType.ERROR)
                                               for x in fr))
        rep = [x for x in frames if x.message_type in (MessageType.ACTIVATION, MessageType.ERROR)][0]
        assert rep.message_type is MessageType.ACTIVATION and rep.operation_id == 2
        assert _token(rep) == ref[1]
    finally:
        link.close()


def _first_error(link):
    frames = _collect(link, lambda fr: any(x.message_type is MessageType.ERROR for x in fr))
    return [x for x in frames if x.message_type is MessageType.ERROR][0].control


@contextmanager
def planned_chain(*, tail_context=16, timeout=5.0, tail_timeout=None):
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        with ExitStack() as stack:
            tail = StageWorker(CFG, SEED, CUT, CFG.n_layers, plan_context=tail_context,
                               timeout_s=timeout if tail_timeout is None else tail_timeout)
            address = tail.bind()
            stack.callback(tail.close)
            threading.Thread(target=tail.serve_forever, daemon=True).start()
            head = StageWorker(CFG, SEED, 0, CUT, next_hop=address, plan_context=16, timeout_s=timeout)
            port = head.bind()[1]
            stack.callback(head.close)
            threading.Thread(target=head.serve_forever, daemon=True).start()
            yield head, tail, port
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


def assert_budget_recovered(*nodes):
    deadline = time.monotonic() + 5
    while any(node.plan_budget.used() for node in nodes) and time.monotonic() < deadline:
        time.sleep(0.01)
    for node in nodes:
        assert node.plan_budget.available() == node.plan_budget.capacity
        assert node.engine.health()["sessions"] == 0


def test_plan_slot_is_shared_across_links_and_returns_after_disconnect():
    with planned_chain() as (head, tail, port), ExitStack() as stack:
        first, _ = _raw_link(port)
        stack.callback(first.close)
        other, _ = _raw_link(port)
        stack.callback(other.close)
        _open(first, 1)
        for node in (head, tail):
            assert node.plan_budget.available() == 0
        other.send(_open_frame(1))
        assert _first_error(other).code is ErrorCode.E_NO_CAPACITY
        first.close()  # le coordinateur abandonne sans CANCEL
        assert_budget_recovered(head, tail)
        _open(other, 2)


def test_planned_downstream_refusal_rolls_back_without_client_cancel():
    with planned_chain(tail_context=5) as (head, tail, port), ExitStack() as stack:
        link, _ = _raw_link(port)
        stack.callback(link.close)
        link.send(_open_frame(1))
        assert _first_error(link).code is ErrorCode.E_NO_CAPACITY
        assert_budget_recovered(head, tail)
        _open(link, 2, n=1)


def test_lost_open_ack_expires_plan_even_with_upstream_heartbeats(monkeypatch):
    sent = threading.Event()
    original = Link.send

    def drop_ack(link, frame):
        if frame.message_type is MessageType.SESSION_ACK:
            sent.set()
            return 0
        return original(link, frame)

    monkeypatch.setattr(Link, "send", drop_ack)
    with planned_chain(timeout=0.5, tail_timeout=10) as (head, tail, port), ExitStack() as stack:
        link, _ = _raw_link(port)
        stack.callback(link.close)
        link.send(_open_frame(1))
        assert sent.wait(3)
        deadline = time.monotonic() + 3
        while head.plan_budget.used() and time.monotonic() < deadline:
            try:
                link.send(Frame(MessageType.HEARTBEAT))
            except P2PError:
                break
            time.sleep(0.05)
        assert_budget_recovered(head, tail)


def test_confirmed_idle_plan_releases_slots_with_link_still_open():
    with planned_chain(timeout=0.5) as (head, tail, port), ExitStack() as stack:
        link, _ = _raw_link(port)
        stack.callback(link.close)
        _open(link, 1)
        err = _first_error(link)
        assert err.code is ErrorCode.E_CANCELLED
        assert_budget_recovered(head, tail)


@pytest.mark.parametrize("fault", ["seed", "token_index", "draw_index", "missing", "short", "different"])
def test_worker_checks_sampling_before_forward(pipeline, fault):
    params = SamplingParams(seed=42, presence_penalty=1)
    link, _ = _raw_link(pipeline[0].port)
    try:
        _open(link, 1, params=params)
        frame = _prefill_frame(2, params=params)
        ids = PROMPT[:-1] if fault == "short" else list(PROMPT)
        if fault == "different":
            ids[0] += 1
        if fault != "missing":
            history = tensor_from_array(PROMPT_HISTORY, torch.tensor(ids))
            frame = replace(frame, tensors=frame.tensors + (history,))
        if fault in ("seed", "token_index", "draw_index"):
            frame = replace(frame, sampling=replace(frame.sampling, **{fault: 1}))
        link.send(frame)
        err = _first_error(link)
        assert err.code is ErrorCode.E_MALFORMED and err.ref_operation_id == 2
    finally:
        link.close()


@pytest.mark.parametrize("fault", ["phase", "sequence", "index", "stats", "hops", "token", "sampling"])
def test_invalid_decode_reply_preserves_confirmed_prefix(pipeline, monkeypatch, fault):
    with _client(pipeline[0].port) as client:
        recv = client.link.recv

        def altered_reply():
            frame = recv()
            if frame.message_type is not MessageType.ACTIVATION or frame.sequence_id != 1:
                return frame
            changes = {"phase": {"phase": Phase.PREFILL}, "sequence": {"sequence_id": 0},
                       "index": {"index": 0}, "sampling": {"sampling": SamplingState(0, 0, 0)}}
            if fault in changes:
                return replace(frame, **changes[fault])
            tensors = {t.name_id: t for t in frame.tensors}
            if fault == "token":
                tensors[SAMPLED_TOKEN] = tensor_from_array(SAMPLED_TOKEN, torch.tensor([CFG.vocab_size]))
            else:
                stats = torch.zeros((1, 3), dtype=torch.int64)
                if fault == "stats":
                    stats[0, 0] = -1
                tensors[HOP_STATS] = tensor_from_array(HOP_STATS, stats)
            return replace(frame, tensors=tuple(tensors.values()))

        monkeypatch.setattr(client.link, "recv", altered_reply)
        with pytest.raises(P2PError) as err:
            client.generate(PROMPT, 3, SamplingParams(seed=42), session_id=SID)
        assert err.value.code is ErrorCode.E_MALFORMED
        assert client.export_state()["next_token_index"] == 1


def test_worker_rejects_invalid_session_params(pipeline):
    w0, _ = pipeline
    link, _ = _raw_link(w0.port)
    try:
        link.send(_open_frame(1, params=SamplingParams(temperature=500.0)))  # fini mais hors bornes
        err = _first_error(link)
        assert err.code is ErrorCode.E_MALFORMED and err.ref_operation_id == 1
        link.send(_open_frame(2, params=SamplingParams(logit_bias={CFG.vocab_size: 1.0})))
        err = _first_error(link)
        assert err.code is ErrorCode.E_MALFORMED and err.ref_operation_id == 2
        # PREFILL sans SESSION_OPEN : refus d'état explicite
        link.send(_prefill_frame(3))
        err = _first_error(link)
        assert err.code is ErrorCode.E_INVALID_STATE and err.ref_operation_id == 3
        # un pas DECODE sans session ouverte est refusé (état explicite)
        link.send(Frame(MessageType.ACTIVATION, SID, 4, 1, 5, Phase.DECODE,
                        (tensor_from_array(TOKEN_IDS, torch.tensor([1], dtype=torch.int64)),),
                        SamplingState(0, 1, 0)))
        assert _first_error(link).code is ErrorCode.E_INVALID_STATE
    finally:
        link.close()


@pytest.mark.parametrize("change, code", [
    ({"fp": "00" * 32}, ErrorCode.E_MANIFEST_MISMATCH),
    ({"ncls": "autre-classe"}, ErrorCode.E_NUMERIC_CLASS),
    ({"option": "B"}, ErrorCode.E_UNSUPPORTED),
])
def test_session_open_mismatch_is_refused(pipeline, change, code):
    from dataclasses import replace

    from p2pinfer.protocol import OutputOption
    w0, _ = pipeline
    link, _ = _raw_link(w0.port)
    try:
        f = _open_frame(1)
        body = f.control
        if "fp" in change:
            body = replace(body, manifest_sha256=change["fp"])
        if "ncls" in change:
            body = replace(body, numeric_class=change["ncls"])
        if "option" in change:
            body = replace(body, output_option=OutputOption[change["option"]])
        link.send(replace(f, control=body))
        err = _first_error(link)
        assert err.code is code and err.ref_operation_id == 1
        # le lien reste utilisable : ouverture correcte acquittée par toute la chaîne
        _open(link, 2)
    finally:
        link.close()


def test_session_open_twice_is_invalid_state(pipeline):
    w0, _ = pipeline
    link, _ = _raw_link(w0.port)
    try:
        _open(link, 1)
        link.send(_open_frame(2))
        assert _first_error(link).code is ErrorCode.E_INVALID_STATE
        link.send(_prefill_frame(3))
        frames = _collect(link, lambda items: any(x.message_type in (MessageType.ERROR, MessageType.ACTIVATION)
                                                  for x in items))
        assert frames[-1].message_type is MessageType.ACTIVATION
    finally:
        link.close()


def test_credit_window_overflow_is_refused(pipeline):
    _, w1 = pipeline
    w0 = launch_worker(SEED, 0, CUT, next_hop=(w1.host, w1.port), credit=1)
    try:
        link, neg = _raw_link(w0.port)
        assert neg.send_credit == 1
        _open(link, 10, sid=b"\x01" * 16)
        _open(link, 11, sid=b"\x02" * 16)
        a = _prefill_frame(op=1, sid=b"\x01" * 16)
        b = _prefill_frame(op=2, sid=b"\x02" * 16)
        link.send_raw(encode_frame(a) + encode_frame(b))  # 2 trames pour 1 crédit
        frames = _collect(link, lambda fr: any(x.message_type is MessageType.ERROR for x in fr)
                          and any(x.message_type is MessageType.ACTIVATION for x in fr))
        err = [x for x in frames if x.message_type is MessageType.ERROR][0]
        assert err.control.code is ErrorCode.E_BACKPRESSURE and err.control.ref_operation_id == 2
        assert [x.operation_id for x in frames if x.message_type is MessageType.ACTIVATION] == [1]
        link.close()
    finally:
        w0.stop()


# --------------------------------------------------------------------------- perte d'un nœud


def test_killing_second_worker_yields_controlled_error():
    w0, w1 = _pair()
    params = SamplingParams(temperature=0.8, seed=21)
    n = 20
    ref = reference_generate(CFG, SEED, PROMPT, n, params, SID)
    seen = []
    try:
        c = _client(w0.port)
        c.connect()

        def on_token(i, t):
            seen.append(t)
            if i == 3:
                w1.proc.kill()
                w1.proc.wait(timeout=10)

        with pytest.raises(P2PError) as ei:
            c.generate(PROMPT, n, params, session_id=SID, on_token=on_token)
        assert ei.value.code is ErrorCode.E_PEER_LOST
        assert not ei.value.fatal and ei.value.recovery == "select_other_node"
        st = c.export_state()
        assert st["state"] == "FAILED"
        confirmed = st["confirmed_tokens"]
        assert 4 <= len(confirmed) < n
        assert confirmed == ref[:len(confirmed)] == seen  # pas de doublon, historique contigu
        assert st["next_token_index"] == len(confirmed)
        assert c.session.journal[-1].kind == "fatal"
        assert c.session.ledger.active_claim(len(confirmed)) is None  # claim révoqué
        c.close()
    finally:
        w0.stop()
        w1.stop()
