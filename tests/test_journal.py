from dataclasses import replace

import pytest
import torch

from p2pinfer.engine import Phase as EnginePhase, TorchReferenceEngine
from p2pinfer.errors import P2PError
from p2pinfer.journal import BoundaryJournal, MAX_JOURNAL_BYTES
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict
from p2pinfer.protocol import Frame, MessageType, Phase, SamplingState, encode_frame, tensor_from_array

SID = bytes(range(16))
CFG = ModelConfig(n_layers=2, d_model=16, n_heads=2, n_kv_heads=1, ffn_dim=24)


def make_engine(seed=7, spec=None):
    engine = TorchReferenceEngine(1 << 20)
    engine.load_partition(CFG, spec or PartitionSpec(0, 2, True, True), init_state_dict(CFG, seed))
    return engine


def frame(seq=0, pos=0, ids=(1, 2, 3), **kw):
    fields = dict(message_type=MessageType.ACTIVATION, session_id=SID, operation_id=seq + 1,
                  sequence_id=seq, index=pos, phase=Phase.DECODE if seq else Phase.PREFILL,
                  tensors=(tensor_from_array(1, torch.tensor(ids, dtype=torch.int64)),),
                  sampling=SamplingState(42, seq, 0))
    fields.update(kw)
    return encode_frame(Frame(**fields))


@pytest.fixture
def engine():
    return make_engine()


def journal(engine, budget=4096):
    return BoundaryJournal(engine.replay_identity(), SID, 16, budget)


def test_replay_preserves_prefill_decode_shapes_and_continuation(engine):
    j = journal(engine)
    engine.kv_reserve("original", 16)
    packets = [(0, 0, (1, 2, 3)), (1, 3, (4,)), (2, 4, (5,))]
    for seq, pos, ids in packets:
        j.append(frame(seq, pos, ids))
        engine.forward("original", {"token_ids": torch.tensor(ids)}, pos,
                       EnginePhase.DECODE if seq else EnginePhase.PREFILL)
        j.confirm(seq)
    replacement = make_engine()
    seen = []
    original_forward = replacement.forward

    def track(sid, boundary, pos, phase):
        seen.append((pos, phase, boundary["token_ids"].shape))
        return original_forward(sid, boundary, pos, phase)

    replacement.forward = track
    j.replay(replacement, "restored")
    assert seen == [(0, EnginePhase.PREFILL, (3,)), (3, EnginePhase.DECODE, (1,)),
                    (4, EnginePhase.DECODE, (1,))]
    expected = engine.forward("original", {"token_ids": torch.tensor([6])}, 5, EnginePhase.DECODE)
    actual = replacement.forward("restored", {"token_ids": torch.tensor([6])}, 5, EnginePhase.DECODE)
    assert torch.equal(actual["logits"], expected["logits"])


def test_unconfirmed_suffix_is_never_replayed(engine):
    j = journal(engine)
    j.append(frame())
    j.confirm(0)
    j.append(frame(1, 3, (4,)))
    j.replay(engine, "restored")
    assert engine.kv_snapshot("restored").length == 3
    before = j.used_bytes
    j.discard_pending()
    assert not any(j._data[j.used_bytes:before])
    j.append(frame(1, 3, (5,)))
    j.confirm(1)
    assert j.confirmed_position == 4


def test_budget_overflow_disables_and_zeroes_instead_of_truncating(engine):
    j = journal(engine, len(frame()) + 32)
    j.append(frame())
    j.confirm(0)
    with pytest.raises(P2PError, match="recalcul depuis tokens"):
        j.append(frame(1, 3, (4,)))
    assert not j.available and not any(j._data)
    with pytest.raises(P2PError, match="E_INVALID_STATE"):
        j.replay(engine, "no")


def test_close_erases_and_is_idempotent(engine):
    with journal(engine) as j:
        j.append(frame())
        assert any(j._data)
    j.close()
    assert not any(j._data) and j.used_bytes == 0
    with pytest.raises(P2PError):
        j.append(frame())


@pytest.mark.parametrize("changes", [
    {"session_id": b"x" * 16}, {"sequence_id": 1}, {"index": 1},
    {"phase": Phase.DECODE}, {"sampling": SamplingState(42, 0, 1)},
    {"sampling": None}, {"ids": (-1,)}, {"ids": (CFG.vocab_size,)},
    {"ids": tuple(range(17))},
    {"tensors": (tensor_from_array(1, torch.tensor([1.0])),)},
    {"tensors": (tensor_from_array(1, torch.tensor([1])), tensor_from_array(4, torch.tensor([2])))},
])
def test_invalid_packet_does_not_change_journal(engine, changes):
    j = journal(engine)
    with pytest.raises(P2PError):
        j.append(frame(**changes))
    assert j.used_bytes == 0 and not any(j._data)


def test_pending_step_and_wrong_confirmation_rejected(engine):
    j = journal(engine)
    j.append(frame())
    with pytest.raises(P2PError):
        j.append(frame(1, 3, (4,)))
    with pytest.raises(P2PError):
        j.confirm(1)
    j.confirm(0)
    j.confirm(0)  # même confirmation : idempotente
    with pytest.raises(P2PError):
        j.append(frame(1, 3, (4,), sampling=SamplingState(43, 1, 0)))


@pytest.mark.parametrize("kind", ["weights", "range", "class"])
def test_incompatible_replacement_rejected_before_reserve(engine, kind):
    j = journal(engine)
    j.append(frame())
    j.confirm(0)
    other = make_engine(seed=8 if kind == "weights" else 7,
                        spec=PartitionSpec(0, 1, True, False) if kind == "range" else None)
    if kind == "class":
        identity = other.replay_identity()
        other.replay_identity = lambda: replace(identity, numeric_class="different")
    with pytest.raises(P2PError, match="E_NUMERIC_CLASS"):
        j.replay(other, "no")
    with pytest.raises(P2PError):
        other.kv_snapshot("no")


def test_failed_replay_releases_only_new_session(engine):
    j = journal(engine)
    j.append(frame())
    j.confirm(0)
    engine.kv_reserve("existing", 16)
    with pytest.raises(P2PError):
        j.replay(engine, "existing")
    assert engine.kv_snapshot("existing").length == 0
    original = engine.forward

    def broken(*a):
        original(*a)
        raise RuntimeError("rejeu interrompu")

    engine.forward = broken
    with pytest.raises(RuntimeError):
        j.replay(engine, "new")
    with pytest.raises(P2PError):
        engine.kv_snapshot("new")
    assert engine.kv_snapshot("existing").length == 0


@pytest.mark.parametrize("budget", [True, 0, 32, MAX_JOURNAL_BYTES + 1])
def test_budget_validated_before_allocation(engine, budget):
    with pytest.raises(P2PError):
        journal(engine, budget)


def test_residual_journal_replays_last_partition():
    engine = make_engine(spec=PartitionSpec(1, 2, False, True))
    j = journal(engine)
    x = torch.randn((3, CFG.d_model), generator=torch.Generator().manual_seed(7))
    packet = frame(tensors=(tensor_from_array(2, x),))
    j.append(packet)
    j.confirm(0)
    engine.kv_reserve("original", 16)
    expected = engine.forward("original", {"residual_stream": x}, 0, EnginePhase.PREFILL)
    actual = j.replay(engine, "replacement")
    assert torch.equal(actual["logits"], expected["logits"])


def test_close_during_replay_cancels_and_cleans_up(engine):
    j = journal(engine)
    j.append(frame())
    j.confirm(0)
    original = engine.forward

    def close(*a):
        result = original(*a)
        j.close()
        return result

    engine.forward = close
    with pytest.raises(P2PError, match="E_CANCELLED"):
        j.replay(engine, "cancelled")
    assert not any(j._data)
    with pytest.raises(P2PError):
        engine.kv_snapshot("cancelled")


def test_corrupt_index_rejected_and_new_kv_released(engine):
    j = journal(engine)
    j.append(frame())
    j.confirm(0)
    j._data[:8] = b"\xff" * 8
    with pytest.raises(P2PError, match="E_MALFORMED"):
        j.replay(engine, "bad")
    with pytest.raises(P2PError):
        engine.kv_snapshot("bad")


def test_transfer_only_confirmed_then_resume_once(engine):
    from bench.e7_recovery import transfer
    with journal(engine) as source:
        source.append(frame())
        source.confirm(0)
        pending = frame(1, 3, (4,))
        source.append(pending)
        replica, size = transfer(source)
        with replica:
            assert size == len(frame())
            assert replica.confirmed_position == 3
            replica.replay(engine, "new")
            try:
                assert engine.kv_snapshot("new").length == 3
                replica.append(pending)
                engine.forward("new", {"token_ids": torch.tensor([4])}, 3, EnginePhase.DECODE)
                replica.confirm(1)
                with pytest.raises(P2PError):
                    replica.append(pending)
                assert replica.confirmed_position == 4
            finally:
                engine.kv_release("new")
        assert not any(replica._data)
        assert source.confirmed_position == 3


@pytest.mark.parametrize("failure", ["corrupt", "lost", "close"])
def test_failed_transfer_wipes_partial_copy(engine, monkeypatch, failure):
    with journal(engine) as source:
        source.append(frame())
        source.confirm(0)
        second = frame(1, 3, (4,))
        source.append(second)
        source.confirm(1)
        closed = []
        close = BoundaryJournal.close

        def observe(j):
            close(j)
            if j is not source:
                closed.append(not any(j._data))

        def exchange(packet):
            if packet == second:
                if failure == "lost":
                    raise ConnectionError
                if failure == "close":
                    source.close()
                else:
                    return packet[:-1]
            return packet

        monkeypatch.setattr(BoundaryJournal, "close", observe)
        with pytest.raises(ConnectionError if failure == "lost" else P2PError):
            source.copy_confirmed(exchange)
        assert closed == [True]
        if failure != "close":
            with source.copy_confirmed(bytes) as retry:
                assert retry.confirmed_position == 4


@pytest.mark.parametrize("mirror", [True, False])
def test_e7_continuation_deduplicates_late_reply(mirror):
    from bench.e7_recovery import trial
    first = make_engine(spec=PartitionSpec(0, 1, True, False))
    last = PartitionSpec(1, 2, False, True)
    original, standby = make_engine(spec=last), make_engine(spec=last)
    result = trial(first, original, standby, 8, mirror)
    assert result["confirmed_position"] == 9
    assert result["confirmed_index"] == 2 and result["next_index"] == 3
    assert result["bit_exact"] and result["duplicate_ignored"]
    assert result["prefix_bytes"] > 0
    assert result["recovery_bytes"] == (0 if mirror else result["prefix_bytes"])
    assert not any(e._sessions for e in (first, original, standby))


@pytest.mark.parametrize("filename,lengths", [
    ("e7_reference_cpu.json", (1000, 4000, 8000)),
    ("e7_qwen_rtx5090.json", (1000, 4000)),
])
def test_e7_published_series(filename, lengths):
    import json
    from pathlib import Path
    from statistics import median

    raw = (Path(__file__).resolve().parents[1] / "bench" / "results" / filename).read_bytes()
    assert len(raw) < 50_000
    report = json.loads(raw)
    cases = {(row["n"], row["mirror"]): row for row in report["results"]}
    assert set(cases) == {(n, mirror) for n in lengths for mirror in (True, False)}
    for (n, mirror), row in cases.items():
        calibration = cases[n, False]["calibration"]
        assert len(calibration) == 3 and len(row["samples"]) == 5
        predicted = median(r["replay_s"] for r in calibration)
        predicted += median(r["switch_s"] + r["continuation_s"] for r in calibration)
        if not mirror:
            predicted += median(r["transfer_s"] for r in calibration)
        observed = median(r["recovery_s"] for r in row["samples"])
        assert predicted == pytest.approx(row["predicted_s"])
        assert observed == row["median_s"]
        assert row["relative_error"] == pytest.approx(abs(observed / predicted - 1))
        assert row["within_25pct"] == (row["relative_error"] <= .25)
        for sample in row["samples"]:
            assert sample["confirmed_position"] == n + 1
            assert sample["confirmed_index"] == 2 and sample["next_index"] == 3
            assert sample["duplicate_ignored"] and sample["bit_exact"]
            assert sample["recovery_bytes"] == (0 if mirror else sample["prefix_bytes"])
            assert 0 < sample["replay_s"] <= sample["recovery_s"]
