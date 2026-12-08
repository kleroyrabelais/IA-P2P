"""Tests du moteur de référence : six capacités du §9.2, contrat §9.1, effacement KV §10.3."""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Mapping

import pytest
import torch

from p2pinfer.engine import EngineAdapter, KVSnapshot, Phase, TorchReferenceEngine
from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.model import ModelConfig, PartitionSpec, full_tensor_shapes, init_state_dict

CFG = ModelConfig(n_layers=4, d_model=64, max_context=32)
SD = init_state_dict(CFG, 3)
IDS = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64)


def code_of(exc_info) -> ErrorCode:
    return exc_info.value.code


def make(spec=PartitionSpec(0, 4, True, True), cfg=CFG, sd=SD, reserve=16, **kw):
    e = TorchReferenceEngine(**kw)
    e.load_partition(cfg, spec, sd)
    if reserve:
        e.kv_reserve("s", reserve)
    return e


class RecordingMapping(Mapping):
    """state_dict paresseux : enregistre les noms effectivement lus."""

    def __init__(self, d):
        self.d, self.read = d, set()

    def __getitem__(self, k):
        self.read.add(k)
        return self.d[k]

    def __iter__(self):
        raise AssertionError("le moteur ne doit pas parcourir tout le modèle")

    def __len__(self):
        return len(self.d)


# --- capacité 1 : chargement partiel -------------------------------------------------------------

def test_partition_holds_only_its_layers():
    src = RecordingMapping(SD)
    e = TorchReferenceEngine()
    e.load_partition(CFG, PartitionSpec(1, 3), src)
    names = e.partition.tensor_names
    assert all(n.startswith(("layers.1.", "layers.2.")) for n in names)
    assert len(names) == 18 and src.read == set(names)
    total = sum(t.numel() * t.element_size() for t in SD.values())
    assert e.partition.weights_bytes < total
    # copie indépendante de la source
    assert e.partition.tensors["layers.1.input_norm.weight"].data_ptr() != SD["layers.1.input_norm.weight"].data_ptr()


def test_head_partition_takes_tied_embedding_and_norm():
    e = make(PartitionSpec(3, 4, False, True), reserve=0)
    assert "embed_tokens.weight" in e.partition.tensor_names and "norm.weight" in e.partition.tensor_names
    cfg = dataclasses.replace(CFG, tie_embeddings=False)
    e2 = make(PartitionSpec(3, 4, False, True), cfg=cfg, sd=init_state_dict(cfg, 3), reserve=0)
    assert "lm_head.weight" in e2.partition.tensor_names
    assert "embed_tokens.weight" not in e2.partition.tensor_names


def test_head_only_partition():
    e = make(PartitionSpec(4, 4, False, True))
    x = torch.randn(2, 64)
    out = e.forward("s", {"residual_stream": x}, 0, "PREFILL")
    assert out["logits"].shape == (2, CFG.vocab_size)


@pytest.mark.parametrize("mutate,code", [
    (lambda d: d.pop("layers.0.mlp.up_proj.weight"), ErrorCode.E_MANIFEST_MISMATCH),
    (lambda d: d.__setitem__("layers.0.mlp.up_proj.weight", torch.zeros(3, 3)), ErrorCode.E_MANIFEST_MISMATCH),
    (lambda d: d.__setitem__("norm.weight", d["norm.weight"].double()), ErrorCode.E_NUMERIC_CLASS),
    (lambda d: d["norm.weight"].__setitem__(0, float("nan")), ErrorCode.E_MANIFEST_MISMATCH),
])
def test_load_rejects_bad_weights(mutate, code):
    d = {k: v.clone() for k, v in SD.items()}
    mutate(d)
    e = TorchReferenceEngine()
    with pytest.raises(EngineError) as ei:
        e.load_partition(CFG, PartitionSpec(0, 4, True, True), d)
    assert code_of(ei) == code and e.partition is None


@pytest.mark.parametrize("cfg,spec,device,code", [
    (dataclasses.replace(CFG, architecture="evil"), PartitionSpec(0, 4), "cpu", ErrorCode.E_UNSUPPORTED),
    (dataclasses.replace(CFG, dtype="float16"), PartitionSpec(0, 4), "cpu", ErrorCode.E_UNSUPPORTED),
    (dataclasses.replace(CFG, n_heads=3), PartitionSpec(0, 4), "cpu", ErrorCode.E_MALFORMED),
    (dataclasses.replace(CFG, vocab_size=0), PartitionSpec(0, 4), "cpu", ErrorCode.E_LIMIT),
    (CFG, PartitionSpec(0, 4), "cuda", ErrorCode.E_UNSUPPORTED),
    (CFG, PartitionSpec(2, 5), "cpu", ErrorCode.E_MALFORMED),
    (CFG, PartitionSpec(3, 2), "cpu", ErrorCode.E_MALFORMED),
    (CFG, PartitionSpec(2, 2), "cpu", ErrorCode.E_MALFORMED),
    (CFG, PartitionSpec(1, 4, has_embedding=True), "cpu", ErrorCode.E_MALFORMED),
    (CFG, PartitionSpec(0, 3, has_head=True), "cpu", ErrorCode.E_MALFORMED),
])
def test_load_rejects_bad_config(cfg, spec, device, code):
    with pytest.raises(EngineError) as ei:
        TorchReferenceEngine().load_partition(cfg, spec, SD, device)
    assert code_of(ei) == code


def test_double_load_and_unload():
    e = make()
    with pytest.raises(EngineError) as ei:
        e.load_partition(CFG, PartitionSpec(0, 4, True, True), SD)
    assert code_of(ei) == ErrorCode.E_INVALID_STATE
    k = e._sessions["s"].k
    e.forward("s", {"token_ids": IDS}, 0, Phase.PREFILL)
    e.unload_partition()
    assert e.partition is None and e.health()["status"] == "unloaded"
    assert not k.any()
    with pytest.raises(EngineError) as ei:
        e.kv_reserve("s", 4)
    assert code_of(ei) == ErrorCode.E_INVALID_STATE


# --- capacités 2 et 3 : forward et dtype natif ---------------------------------------------------

def test_forward_returns_native_boundary():
    for dt in ("float32", "bfloat16"):
        cfg = dataclasses.replace(CFG, dtype=dt)
        e = make(PartitionSpec(0, 2, True), cfg=cfg, sd=init_state_dict(cfg, 3))
        out = e.forward("s", {"token_ids": IDS}, 0, Phase.PREFILL)
        assert set(out) == {"residual_stream"}
        assert out["residual_stream"].shape == (5, 64) and out["residual_stream"].dtype == cfg.torch_dtype
        assert e.capabilities()["native_boundary_dtype"] == dt


def _mid(cfg=CFG):
    return make(PartitionSpec(2, 4, False, True), cfg=cfg, sd=init_state_dict(cfg, 3) if cfg is not CFG else SD)


@pytest.mark.parametrize("boundary,pos,phase,code", [
    ({"residual_stream": torch.zeros(2, 64, dtype=torch.float64)}, 0, "PREFILL", ErrorCode.E_NUMERIC_CLASS),
    ({"residual_stream": torch.zeros(2, 64, dtype=torch.bfloat16)}, 0, "PREFILL", ErrorCode.E_NUMERIC_CLASS),
    ({"residual_stream": torch.full((2, 64), float("nan"))}, 0, "PREFILL", ErrorCode.E_MALFORMED),
    ({"residual_stream": torch.full((2, 64), float("inf"))}, 0, "PREFILL", ErrorCode.E_MALFORMED),
    ({"residual_stream": torch.zeros(2, 63)}, 0, "PREFILL", ErrorCode.E_MALFORMED),
    ({"residual_stream": torch.zeros(64)}, 0, "PREFILL", ErrorCode.E_MALFORMED),
    ({"residual_stream": torch.zeros(0, 64)}, 0, "PREFILL", ErrorCode.E_MALFORMED),
    ({"token_ids": IDS}, 0, "PREFILL", ErrorCode.E_MALFORMED),
    ({"residual_stream": torch.zeros(2, 64), "extra": torch.zeros(1)}, 0, "PREFILL", ErrorCode.E_MALFORMED),
    ([torch.zeros(2, 64)], 0, "PREFILL", ErrorCode.E_MALFORMED),
    ({"residual_stream": [[0.0] * 64]}, 0, "PREFILL", ErrorCode.E_MALFORMED),
    ({"residual_stream": torch.zeros(2, 64)}, 0, "DECODE", ErrorCode.E_MALFORMED),
    ({"residual_stream": torch.zeros(2, 64)}, 0, "BOGUS", ErrorCode.E_MALFORMED),
    ({"residual_stream": torch.zeros(2, 64)}, 3, "PREFILL", ErrorCode.E_INVALID_STATE),
    ({"residual_stream": torch.zeros(2, 64)}, True, "PREFILL", ErrorCode.E_MALFORMED),
    ({"residual_stream": torch.zeros(17, 64)}, 0, "PREFILL", ErrorCode.E_NO_CAPACITY),
])
def test_forward_rejects_bad_boundary(boundary, pos, phase, code):
    e = _mid()
    with pytest.raises(EngineError) as ei:
        e.forward("s", boundary, pos, phase)
    assert code_of(ei) == code
    assert e._sessions["s"].length == 0 and not e._sessions["s"].k.any()


@pytest.mark.parametrize("ids,code", [
    (torch.tensor([0, 256]), ErrorCode.E_MALFORMED),
    (torch.tensor([-1]), ErrorCode.E_MALFORMED),
    (torch.tensor([1, 2], dtype=torch.int32), ErrorCode.E_MALFORMED),
    (torch.tensor([[1, 2]]), ErrorCode.E_MALFORMED),
])
def test_forward_rejects_bad_token_ids(ids, code):
    e = make()
    with pytest.raises(EngineError) as ei:
        e.forward("s", {"token_ids": ids}, 0, "PREFILL")
    assert code_of(ei) == code


def test_forward_unknown_session_and_bad_id():
    e = make()
    with pytest.raises(EngineError) as ei:
        e.forward("x", {"token_ids": IDS}, 0, "PREFILL")
    assert code_of(ei) == ErrorCode.E_INVALID_STATE
    with pytest.raises(EngineError) as ei:
        e.kv_reserve("", 4)
    assert code_of(ei) == ErrorCode.E_MALFORMED
    with pytest.raises(EngineError) as ei:
        e.kv_reserve("a" * 129, 4)
    assert code_of(ei) == ErrorCode.E_MALFORMED


def test_context_full_refused_cleanly():
    e = make(reserve=6)
    e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    e.forward("s", {"token_ids": IDS[:1]}, 5, "DECODE")
    with pytest.raises(EngineError) as ei:
        e.forward("s", {"token_ids": IDS[:1]}, 6, "DECODE")
    assert code_of(ei) == ErrorCode.E_NO_CAPACITY and not ei.value.fatal


# --- capacité 4 : KV -----------------------------------------------------------------------------

def test_kv_reserve_limits():
    e = make(reserve=0)
    with pytest.raises(EngineError) as ei:
        e.kv_reserve("s", CFG.max_context + 1)
    assert code_of(ei) == ErrorCode.E_NO_CAPACITY
    with pytest.raises(EngineError) as ei:
        e.kv_reserve("s", 0)
    assert code_of(ei) == ErrorCode.E_NO_CAPACITY
    with pytest.raises(EngineError) as ei:
        e.kv_reserve("s", 2.0)
    assert code_of(ei) == ErrorCode.E_MALFORMED
    e.kv_reserve("s", 4)
    with pytest.raises(EngineError) as ei:
        e.kv_reserve("s", 4)
    assert code_of(ei) == ErrorCode.E_INVALID_STATE


def test_kv_budget():
    one = 2 * 4 * 8 * CFG.n_kv_heads * CFG.head_dim * 4  # 2 × couches × ctx × Hkv × hd × octets
    e = make(reserve=0, kv_budget_bytes=one)
    e.kv_reserve("a", 8)
    with pytest.raises(EngineError) as ei:
        e.kv_reserve("b", 8)
    assert code_of(ei) == ErrorCode.E_NO_CAPACITY and "b" not in e._sessions
    e.kv_release("a")
    e.kv_reserve("b", 8)
    assert e.telemetry_report()["kv_reserved_bytes"] == one


def test_kv_release_zeroes_pages():
    e = make()
    e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    k, v = e._sessions["s"].k, e._sessions["s"].v
    assert k.any() and v.any()
    e.kv_release("s")
    assert not k.any() and not v.any() and "s" not in e._sessions
    with pytest.raises(EngineError):
        e.kv_release("s")


def test_kv_truncate():
    e = make()
    e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    st = e._sessions["s"]
    e.kv_truncate("s", 2)
    assert st.length == 2 and not st.k[:, 2:].any() and st.k[:, :2].any()
    for bad, code in ((3, ErrorCode.E_INVALID_STATE), (-1, ErrorCode.E_INVALID_STATE), ("1", ErrorCode.E_MALFORMED)):
        with pytest.raises(EngineError) as ei:
            e.kv_truncate("s", bad)
        assert code_of(ei) == code
    with pytest.raises(EngineError):
        e.forward("s", {"token_ids": IDS[:1]}, 5, "DECODE")
    e.forward("s", {"token_ids": IDS[2:3]}, 2, "DECODE")


def test_kv_snapshot_restore_deep_copy():
    e = make()
    e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    snap = e.kv_snapshot("s")
    ref = e.forward("s", {"token_ids": IDS[:1]}, 5, "DECODE")["logits"]
    assert snap.length == 5 and not torch.equal(snap.k, e._sessions["s"].k)
    e.kv_restore("s", snap)
    again = e.forward("s", {"token_ids": IDS[:1]}, 5, "DECODE")["logits"]
    assert torch.equal(ref, again)
    assert snap.length == 5  # le snapshot n'est pas modifié par la restauration
    e.kv_restore("t", snap)  # restauration dans une nouvelle session
    assert torch.equal(e.forward("t", {"token_ids": IDS[:1]}, 5, "DECODE")["logits"], ref)


def test_kv_restore_rejects_foreign_snapshot():
    e = make()
    e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    snap = e.kv_snapshot("s")
    other = make(PartitionSpec(0, 2, True))
    with pytest.raises(EngineError) as ei:
        other.kv_restore("s", snap)
    assert code_of(ei) == ErrorCode.E_MANIFEST_MISMATCH
    cases = [
        (dataclasses.replace(snap, numerical_class="x"), ErrorCode.E_NUMERIC_CLASS),
        (dataclasses.replace(snap, length=99), ErrorCode.E_MALFORMED),
        (dataclasses.replace(snap, k=snap.k.double()), ErrorCode.E_MALFORMED),
        (dataclasses.replace(snap, k=snap.k[:, :3]), ErrorCode.E_MALFORMED),
        (dataclasses.replace(snap, v=torch.full_like(snap.v, float("nan"))), ErrorCode.E_MALFORMED),
        (dataclasses.replace(snap, max_context=1000), ErrorCode.E_MALFORMED),
        ("pas un snapshot", ErrorCode.E_MALFORMED),
    ]
    for bad, code in cases:
        with pytest.raises(EngineError) as ei:
            e.kv_restore("s", bad)
        assert code_of(ei) == code
    assert e._sessions["s"].length == 5  # état inchangé après refus


# --- capacité 6 : annulation ---------------------------------------------------------------------

def test_cancel_between_layers_leaves_consistent_state():
    e = make()
    e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    before = e.kv_snapshot("s")
    ref = make()
    ref.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    expected = ref.forward("s", {"token_ids": IDS[:1]}, 5, "DECODE")["logits"]

    e._between_layers_hook = lambda sid, i: e.cancel(sid) if i == 2 else None
    with pytest.raises(EngineError) as ei:
        e.forward("s", {"token_ids": IDS[:1]}, 5, "DECODE")
    assert code_of(ei) == ErrorCode.E_CANCELLED and not ei.value.fatal
    st = e._sessions["s"]
    assert st.length == 5 and torch.equal(st.k, before.k) and torch.equal(st.v, before.v)
    e._between_layers_hook = None
    assert torch.equal(e.forward("s", {"token_ids": IDS[:1]}, 5, "DECODE")["logits"], expected)
    assert e.health()["status"] == "ready"


def test_cancel_from_other_thread():
    e = make()
    reached, go = threading.Event(), threading.Event()

    def hook(sid, i):
        if i == 1:
            reached.set()
            go.wait(5)

    e._between_layers_hook = hook
    result = {}

    def run():
        try:
            e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
            result["ok"] = True
        except EngineError as exc:
            result["code"] = exc.code

    t = threading.Thread(target=run)
    t.start()
    assert reached.wait(5)
    e.cancel("s")
    go.set()
    t.join(5)
    assert result == {"code": ErrorCode.E_CANCELLED}
    assert e._sessions["s"].length == 0 and not e._sessions["s"].k.any()


def test_cancel_unknown_session():
    with pytest.raises(EngineError) as ei:
        make().cancel("nope")
    assert code_of(ei) == ErrorCode.E_INVALID_STATE


def test_internal_error_is_wrapped_and_rolled_back():
    e = make()

    def boom(sid, i):
        if i == 1:
            raise RuntimeError("panne")

    e._between_layers_hook = boom
    with pytest.raises(EngineError) as ei:
        e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    assert code_of(ei) == ErrorCode.E_INTERNAL
    assert e.health()["status"] == "error" and e._sessions["s"].length == 0


# --- tête de sortie -----------------------------------------------------------------------------

def test_output_head_modes():
    e = make()
    out = e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    x = out["residual_stream"]
    assert torch.equal(e.output_head(x)["logits"], out["logits"])
    assert torch.equal(e.output_head(x, "greedy")["token_ids"], out["logits"].argmax(-1))
    tk = e.output_head(x, "topk", top_k=5)
    assert tk["token_ids"].shape == (5, 5) and torch.equal(tk["token_ids"][:, 0], out["logits"].argmax(-1))
    assert torch.allclose(tk["logsumexp"], torch.logsumexp(out["logits"], -1))
    for args, kw, code in [
        ((x, "sample"), {}, ErrorCode.E_UNSUPPORTED),
        ((x, "topk"), {"top_k": 0}, ErrorCode.E_MALFORMED),
        ((x, "logits"), {"top_k": 3}, ErrorCode.E_UNSUPPORTED),
        ((x.double(),), {}, ErrorCode.E_NUMERIC_CLASS),
        ((torch.full_like(x, float("nan")),), {}, ErrorCode.E_MALFORMED),
        ((x[:, :10],), {}, ErrorCode.E_MALFORMED),
    ]:
        with pytest.raises(EngineError) as ei:
            e.output_head(*args, **kw)
        assert code_of(ei) == code
    with pytest.raises(EngineError) as ei:
        make(PartitionSpec(0, 2, True)).output_head(x)
    assert code_of(ei) == ErrorCode.E_UNSUPPORTED


# --- KAT, capacité 5 : capacités, télémétrie, santé ----------------------------------------------

@pytest.mark.parametrize("spec", [PartitionSpec(0, 4, True, True), PartitionSpec(1, 3)])
def test_self_test_kat(spec):
    a = make(spec)
    a.forward("s", {"token_ids": IDS} if spec.has_embedding else {"residual_stream": torch.ones(2, 64)}, 0, "PREFILL")
    ref = make(spec, reserve=0).self_test()
    r = a.self_test(ref.sha256)
    assert r.passed is True and len(r.sha256) == 64 and r.numerical_class == ref.numerical_class
    assert a._sessions["s"].length in (2, 5)  # aucune session touchée
    assert a.self_test("0" * 64).passed is False
    other = make(spec, sd=init_state_dict(CFG, 4), reserve=0).self_test()
    assert other.sha256 != ref.sha256
    bf = dataclasses.replace(CFG, dtype="bfloat16")
    assert make(spec, cfg=bf, sd=init_state_dict(bf, 3), reserve=0).self_test().sha256 != ref.sha256


def test_capabilities_and_numerical_class():
    e = make()
    caps = e.capabilities()
    nc = caps["numerical_class"]
    assert "float32" in nc and torch.__version__ in nc and "batch1" in nc and "cpu" in nc
    assert caps["architectures"] == ["p2p-tiny-llama"]
    assert set(caps["dtypes"]) == {"float32", "bfloat16"}
    assert caps["boundary_tensors"][0]["name"] == "residual_stream"
    assert TorchReferenceEngine().capabilities()["native_boundary_dtype"] is None
    assert isinstance(e, EngineAdapter)


def test_telemetry_has_no_content():
    e = make()
    e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    t = e.telemetry_report()
    assert t["forward_count"] == 1 and t["kv_used_tokens"] == 5 and t["sessions"] == 1
    assert t["partition"] == [0, 4] and t["weights_bytes"] > 0
    assert all(isinstance(v, (int, float, str, list, type(None))) for v in t.values())
    assert not any(isinstance(v, torch.Tensor) for v in t.values())
    assert e.health() == {"status": "ready", "loaded": True, "sessions": 1}


def test_full_shapes_cover_state_dict():
    assert set(full_tensor_shapes(CFG)) == set(SD)
    assert isinstance(make().kv_snapshot("s"), KVSnapshot)


# --- régressions (revue adverse) ----------------------------------------------------------------

def test_load_rejects_non_mapping_and_non_dense_weights():
    with pytest.raises(EngineError) as ei:
        TorchReferenceEngine().load_partition(CFG, PartitionSpec(1, 3), list(SD.items()))
    assert code_of(ei) == ErrorCode.E_MALFORMED
    d = dict(SD)
    d["layers.1.input_norm.weight"] = torch.empty(64, device="meta")
    with pytest.raises(EngineError) as ei:
        TorchReferenceEngine().load_partition(CFG, PartitionSpec(1, 3), d)
    assert code_of(ei) == ErrorCode.E_UNSUPPORTED


def test_forward_rejects_sparse_and_meta_boundary():
    e = _mid()
    for t in (torch.zeros(2, 64).to_sparse(), torch.empty(2, 64, device="meta")):
        with pytest.raises(EngineError) as ei:
            e.forward("s", {"residual_stream": t}, 0, "PREFILL")
        assert code_of(ei) == ErrorCode.E_UNSUPPORTED
    with pytest.raises(EngineError) as ei:
        make().output_head(torch.zeros(2, 64).to_sparse())
    assert code_of(ei) == ErrorCode.E_MALFORMED


def test_head_only_output_does_not_alias_input():
    e = make(PartitionSpec(4, 4, False, True))
    x = torch.randn(2, 64)
    out = e.forward("s", {"residual_stream": x}, 0, "PREFILL")
    assert out["residual_stream"].data_ptr() != x.data_ptr()
    assert torch.equal(out["residual_stream"], x)


def test_snapshot_refused_for_other_weights():
    e = make()
    e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    snap = e.kv_snapshot("s")
    other = make(sd=init_state_dict(CFG, 99), reserve=0)
    with pytest.raises(EngineError) as ei:
        other.kv_restore("s", snap)
    assert code_of(ei) == ErrorCode.E_MANIFEST_MISMATCH
    with pytest.raises(EngineError) as ei:
        e.kv_restore("s", dataclasses.replace(snap, k=torch.empty_like(snap.k, device="meta")))
    assert code_of(ei) == ErrorCode.E_MALFORMED


def test_late_cancel_does_not_leak_to_next_step():
    e = make()
    orig = e._head_logits

    def late(p, x):  # annulation reçue après le dernier point de contrôle
        e.cancel("s")
        return orig(p, x)

    e._head_logits = late
    e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    e._head_logits = orig
    e.forward("s", {"token_ids": IDS[:1]}, 5, "DECODE")
    assert e._sessions["s"].length == 6


def test_pending_cancel_hits_next_step():
    e = make()
    e.cancel("s")
    with pytest.raises(EngineError) as ei:
        e.forward("s", {"token_ids": IDS}, 0, "PREFILL")
    assert code_of(ei) == ErrorCode.E_CANCELLED
    e.forward("s", {"token_ids": IDS}, 0, "PREFILL")


def test_config_rope_table_cap():
    with pytest.raises(EngineError) as ei:
        dataclasses.replace(CFG, n_heads=1, n_kv_heads=1, d_model=16384, max_context=1 << 20).validate()
    assert code_of(ei) == ErrorCode.E_LIMIT


def test_kv_allocation_failure_is_no_capacity(monkeypatch):
    e = make(reserve=0)

    def oom(*a, **k):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(torch, "zeros", oom)
    with pytest.raises(EngineError) as ei:
        e.kv_reserve("s", 8)
    assert code_of(ei) == ErrorCode.E_NO_CAPACITY and "s" not in e._sessions


def test_tensor_sha256_scalar():
    from p2pinfer.engine import tensor_sha256
    assert len(tensor_sha256({"a": torch.tensor(1.0)})) == 64
