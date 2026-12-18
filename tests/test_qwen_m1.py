"""Contrats M1 sans poids externes ni GPU ; la recette réelle est dans bench/."""
import hashlib
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from p2pinfer import qwen_m1 as q
from p2pinfer.engine import Phase
from p2pinfer.errors import EngineError, P2PError
from p2pinfer.model import ModelConfig


def test_profile_is_distinct_and_closed():
    cfg = q.QwenM1Config().validate()
    assert cfg.head_dim == 128 and cfg.dtype == "bfloat16"
    with pytest.raises(EngineError):
        replace(cfg, n_layers=14).validate()
    with pytest.raises(EngineError):
        ModelConfig(architecture=cfg.architecture).validate()


def test_snapshot_verifies_bytes_actually_loaded(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"authentic")
    with q.verified_snapshot(source, 9, hashlib.sha256(b"authentic").hexdigest()) as copy:
        source.write_bytes(b"modified!")
        assert copy.read_bytes() == b"authentic"
    assert not copy.exists()
    with pytest.raises(EngineError, match="E_MANIFEST_MISMATCH"):
        with q.verified_snapshot(source, 9, hashlib.sha256(b"authentic").hexdigest()):
            pytest.fail("une empreinte différente ne doit jamais être exposée")


@pytest.mark.parametrize("size", [0, 3, 5])
def test_snapshot_rejects_wrong_size(tmp_path, size):
    source = tmp_path / "source"
    source.write_bytes(b"1234")
    with pytest.raises(EngineError, match="E_MANIFEST_MISMATCH"):
        with q.verified_snapshot(source, size, hashlib.sha256(b"1234").hexdigest()):
            pytest.fail("taille incorrecte acceptée")


def test_bad_configuration_rejected_before_cuda(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(q, "numerical_class", lambda: pytest.fail("CUDA consulté avant le hash"))
    with pytest.raises(EngineError, match="E_MANIFEST_MISMATCH"):
        q.load_stage(tmp_path, 0, 14)


def test_cache_reserves_contiguous_math_and_zeros_suffix():
    pytest.importorskip("transformers")
    cache = q._cache(2, 8, "cpu")
    x = torch.ones((1, 4, 3, 128), dtype=torch.bfloat16)
    for i in range(2):
        k, v = cache.update(x, x * 2, i)
        assert k.is_contiguous() and v.is_contiguous()
        assert torch.equal(k, x) and torch.equal(v, x * 2)
    storage = [l.storage for l in cache.layers]
    cache.crop(1)
    assert cache.get_seq_length() == 1
    assert all(not t[:, :, :, 1:].count_nonzero() for t in storage)
    assert all(t[:, :, :, :1].count_nonzero() for t in storage)
    cache.reset()
    assert all(not t.count_nonzero() for t in storage)


@pytest.fixture
def engine(monkeypatch):
    pytest.importorskip("transformers")
    original_cache = q._cache
    monkeypatch.setattr(q, "_cache", lambda n, c, d: original_cache(n, c, "cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x)

    def model(*, past_key_values, input_ids=None, inputs_embeds=None, use_cache):
        length = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]
        x = torch.ones((1, 4, length, 128), dtype=torch.bfloat16)
        for i in range(len(past_key_values.layers)):
            past_key_values.update(x, x, i)
        return SimpleNamespace(last_hidden_state=torch.ones((1, length, 3584), dtype=torch.bfloat16))

    monkeypatch.setattr(q, "load_stage", lambda *a: SimpleNamespace(model=model, lm_head=lambda x: x))
    e = q.QwenM1Engine("unused", 0, 2, 2 * 8 * 4 * 128 * 4)
    e.kv_reserve("s", 8)
    return e


def test_truncate_and_resume(engine, monkeypatch):
    monkeypatch.setattr(engine, "numerical_class", lambda: "test")
    engine.model.parameters = lambda: iter([torch.empty(5, dtype=torch.bfloat16)])
    assert engine.capabilities()["kv_truncate"] and not engine.capabilities()["kv_snapshot"]
    before = engine.telemetry_report()
    assert before["weights_bytes"] == 10 and before["sessions"] == 1
    inputs = {"token_ids": torch.tensor([1, 2, 3])}
    engine.forward("s", inputs, 0, Phase.PREFILL)
    engine.kv_truncate("s", 2)
    assert engine.telemetry_report() == dict(before, kv_used_tokens=2)
    for layer in engine._sessions["s"].cache.layers:
        assert layer.length == 2 and layer.storage[:, :, :, :2].all()
        assert not layer.storage[:, :, :, 2:].any()
    engine.forward("s", {"token_ids": torch.tensor([4])}, 2, Phase.DECODE)
    engine.kv_truncate("s", 0)
    engine.forward("s", inputs, 0, Phase.PREFILL)


@pytest.mark.parametrize("sid,pos", [("missing", 0), ("s", -1), ("s", 2), ("s", True), ([], 0)])
def test_invalid_truncate_preserves_state(engine, sid, pos):
    engine.forward("s", {"token_ids": torch.tensor([1])}, 0, Phase.PREFILL)
    with pytest.raises(EngineError):
        engine.kv_truncate(sid, pos)
    assert all(l.length == 1 for l in engine._sessions["s"].cache.layers)


def test_failed_truncate_disables_session(engine, monkeypatch):
    def fail():
        raise RuntimeError("sync")
    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    with pytest.raises(RuntimeError, match="sync"):
        engine.kv_truncate("s", 0)
    with pytest.raises(EngineError, match="E_CANCELLED"):
        engine.kv_truncate("s", 0)


def test_capacity_is_global_and_release_zeroes(engine):
    with pytest.raises(EngineError, match="E_NO_CAPACITY"):
        engine.kv_reserve("other", 1)
    engine.forward("s", {"token_ids": torch.tensor([1, 2, 3])}, 0, Phase.PREFILL)
    buffers = [l.storage for l in engine._sessions["s"].cache.layers]
    assert all(t.count_nonzero() for t in buffers)
    engine.kv_release("s")
    assert all(not t.count_nonzero() for t in buffers)
    engine.kv_reserve("other", 8)


@pytest.mark.parametrize("tokens,pos,phase", [
    (torch.tensor([-1]), 0, Phase.PREFILL),
    (torch.tensor([152064]), 0, Phase.PREFILL),
    (torch.tensor([1.0]), 0, Phase.PREFILL),
    (torch.tensor([], dtype=torch.int64), 0, Phase.PREFILL),
    (torch.ones(9, dtype=torch.int64), 0, Phase.PREFILL),
    (torch.tensor([1]), True, Phase.PREFILL),
    (torch.tensor([1]), 1, Phase.PREFILL),
    (torch.tensor([1]), 0, Phase.DECODE),
])
def test_invalid_boundary_never_advances_cache(engine, tokens, pos, phase):
    with pytest.raises(EngineError):
        engine.forward("s", {"token_ids": tokens}, pos, phase)
    assert engine._sessions["s"].cache.get_seq_length() == 0


def test_failure_rolls_back_partial_kv(engine):
    engine.forward("s", {"token_ids": torch.tensor([1, 2])}, 0, Phase.PREFILL)
    s = engine._sessions["s"]
    before = [l.storage.clone() for l in s.cache.layers]
    original = engine.model.model

    def broken(**kwargs):
        original(**kwargs)
        raise RuntimeError("calcul interrompu")

    engine.model.model = broken
    with pytest.raises(RuntimeError):
        engine.forward("s", {"token_ids": torch.tensor([3])}, 2, Phase.DECODE)
    assert s.length == 2
    assert all(torch.equal(l.storage, b) for l, b in zip(s.cache.layers, before))
    engine.model.model = original
    engine.forward("s", {"token_ids": torch.tensor([3])}, 2, Phase.DECODE)
    assert s.length == 3


def test_cancel_during_forward_discards_and_rolls_back(engine):
    original = engine.model.model

    def cancel(**kwargs):
        result = original(**kwargs)
        engine.cancel("s")
        return result

    engine.model.model = cancel
    with pytest.raises(EngineError, match="E_CANCELLED"):
        engine.forward("s", {"token_ids": torch.tensor([1])}, 0, Phase.PREFILL)
    assert engine._sessions["s"].length == 0
    assert all(not l.storage.count_nonzero() for l in engine._sessions["s"].cache.layers)


def test_worker_rejects_profile_override_before_loading(monkeypatch):
    from p2pinfer.worker import StageWorker
    monkeypatch.setattr(q, "load_stage", lambda *a: pytest.fail("chargement interdit"))
    with pytest.raises(P2PError, match="E_UNSUPPORTED"):
        StageWorker(q.QwenM1Config(), 0, 0, 28, qwen_folder="unused", weights={})
