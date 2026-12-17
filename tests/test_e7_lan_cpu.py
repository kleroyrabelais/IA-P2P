"""T-043 : la perte de lien est récupérable, les refus et divergences ne le sont pas."""
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from types import SimpleNamespace

import pytest

from bench import e7_lan_cpu as e7
from p2pinfer.errors import ErrorCode, ProtocolError
from scripts import test_lan_cpu as lan


def test_signed_worker_report():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "bench/results"
    report = json.loads((root / "e7_signed_worker_rtx5090.json").read_bytes())
    assert report["manifest_sha256"] == json.loads((root / "signed_qwen_cuda.json").read_bytes())["manifest_sha256"]
    assert report["worker_stopped"] and report["journal_zeroed"]
    assert report["same_as_reference"] and report["contiguous_indices"]
    assert report["generated_count"] == 64
    assert report["resume_index"] == report["withheld_index"] == 16
    assert report["restored_positions"] == report["prompt_length"] + 15
    assert 0 < report["replay_ms"] <= report["loss_to_confirmation_ms"] <= report["confirmation_gap_ms"]


def test_recover_after_worker_exit(monkeypatch):
    # Le test de portabilité n'exige pas de cgroup délégué sur le runner Linux.
    def worker(seed, start, end, *, quota=None, **options):
        if start == e7.CUT:
            assert quota.cpu_percent == 50 and quota.ram_bytes == 2 << 30
        return e7.launch_worker(seed, start, end, **options)

    monkeypatch.setattr(lan, "launch_worker", worker)
    ready = Queue()
    codes = []

    def agree(code):
        codes.append(code)
        return True

    test = e7.Recovery()
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(lan.ryzen, "127.0.0.1", 0, agree, ready.put, failure=True)
        port = ready.get(timeout=60)
        report = lan.principal("127.0.0.1", port, agree, test.generate, bridge=test.bridge)
        future.result(15)
    assert len(codes) == 2 and codes[0] == codes[1]
    assert report["replayed_entries"] == report["resume_index"] == 16
    assert report["restored_positions"] == 31 and report["replayed_bytes"] > 0
    assert report["generated_count"] == 64 and report["same_as_reference"]
    assert report["contiguous_indices"] and report["journal_zeroed"]
    assert 0 < report["replay_ms"] <= report["loss_to_confirmation_ms"] <= report["confirmation_gap_ms"]


def test_divergence_is_not_ignored(monkeypatch):
    test = e7.Recovery()
    frame = SimpleNamespace(sequence_id=0)
    monkeypatch.setattr(e7, "decode_frame", lambda packet: frame)
    monkeypatch.setattr(e7, "exchange", lambda link, frame, *args: (None, None))
    monkeypatch.setattr(e7, "decode_token_reply", lambda *args: (3, None))
    journal = SimpleNamespace(copy_confirmed=lambda replay: replay(b"packet"))
    with pytest.raises(ProtocolError, match="rejeu divergent"):
        test._restore(None, None, journal, [4])


@pytest.mark.parametrize("code", [ErrorCode.E_UNTRUSTED, ErrorCode.E_MALFORMED, ErrorCode.E_NUMERIC_CLASS])
def test_protocol_refusal_does_not_trigger_replay(monkeypatch, code):
    test = e7.Recovery()
    test.events.put((0, 4, 1.0))
    frames = iter([SimpleNamespace(sequence_id=i) for i in range(2)])
    monkeypatch.setattr(e7, "receive", lambda *args: next(frames))
    monkeypatch.setattr(e7, "encode_frame", lambda frame: b"packet")
    def fail(link, frame, *args):
        if frame.sequence_id:
            raise ProtocolError(code, "refus")
        return None, None
    monkeypatch.setattr(e7, "exchange", fail)
    journal = SimpleNamespace(append=lambda packet: None, confirm=lambda index: None)
    with pytest.raises(ProtocolError) as err:
        test._run(SimpleNamespace(send=lambda frame: None), object(), object(), None, journal)
    assert err.value.code == code
    assert test.report == {}


def test_published_recovery_agrees_with_remote_console():
    import json
    from pathlib import Path
    raw = (Path(__file__).resolve().parents[1] / "bench/results/e7_lan_cpu_windows.json").read_bytes()
    report = json.loads(raw)
    server = report["remote_console_user_confirmed"]
    client = report["principal"]
    assert server["worker_stopped"] is True
    assert server["delivered"] == server["withheld_index"] == client["resume_index"] == 16
    assert client["replayed_entries"] == server["delivered"]
    assert client["restored_positions"] == 16 + server["delivered"] - 1
    assert client["generated_count"] == 64 and client["same_as_reference"]
    assert client["contiguous_indices"] and client["journal_zeroed"]
    assert 0 < client["replay_ms"] <= client["loss_to_confirmation_ms"] <= client["confirmation_gap_ms"]
