"""Cas synthétiques, sans chargement de poids ni accès au matériel."""

import json
from pathlib import Path

import pytest

from bench.e10_memory import evaluate_pair, evaluate_sml, require_same_profile
from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.manifest import merkle_root
from p2pinfer.memory import GIB, MIB


def model(left=4, right=4):
    """Gabarit non signé en mémoire, tailles des deux blocs en Gio."""
    path = Path(__file__).resolve().parents[1] / "conformance/manifests/valid_full.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    m["architecture"]["max_context"] = 4096
    for p, size in zip(m["partitions"][1:3], (left, right)):
        p["size_bytes"] = size * GIB
        p["chunk_size"] = 256 * MIB
        p["chunk_hashes"] = [p["chunk_hashes"][0]] * (4 * size)
        p["merkle_root"] = merkle_root(p["chunk_hashes"])
    m["memory"]["weights_bytes"] = sum(p["size_bytes"] for p in m["partitions"])
    return m


def pair(total=8 * GIB, **extra):
    return {"hosts": [{"id": name, "vram_total_bytes": total, **extra} for name in "ab"]}


@pytest.mark.parametrize("block,expected", [
    (4, [True, False, False]), (6, [True, True, False]),
    (9, [False, True, True]), (11, [False, False, True]),
])
def test_sml_same_profile(block, expected):
    reports = evaluate_sml(model(block, block), kv_dtype="bf16", overhead_bytes=MIB,
                           concurrency=2)
    assert list(reports) == ["S", "M", "L"]
    assert [r["memory_candidate"] for r in reports.values()] == expected
    for r in reports.values():
        assert r["execution"] == "not_evaluated"
        assert r["profile"] == reports["S"]["profile"]
        assert r["profile"]["offload"] == "none"
        assert r["profile"]["context"] == 4096
        assert r["single_hosts"][0]["kv_bytes"] == 512 * 4096 * 2
        if r["memory_candidate"]:
            assert [s["layer_range"] for s in r["plan"]["slices"]] == [[0, 2], [2, 4]]
            assert all(s["total_bytes"] <= s["budget_bytes"] for s in r["plan"]["slices"])
    json.dumps(reports)


def test_sum_is_not_a_cut():
    r = evaluate_pair(model(7, 1), pair(), kv_dtype="f16")
    assert r["single_impossible"]
    assert r["single_hosts"][0]["required_bytes"] < 14 * GIB
    assert not r["plan"]["feasible"] and not r["memory_candidate"]


def test_exact_fit_on_only_one_host_and_one_byte_short():
    m = model(2, 2)
    base = m["memory"]["weights_bytes"] + 512 * 4096 + 4096
    required = base + (base + 9) // 10
    hosts = pair(GIB + required)
    hosts["hosts"][0]["vram_total_bytes"] -= 1
    r = evaluate_pair(m, hosts, kv_dtype="bf16")
    assert [h["shortfall_bytes"] for h in r["single_hosts"]] == [1, 0]
    assert r["plan"]["m2"]["single_hosts"] == ["b"]
    assert not r["single_impossible"] and not r["memory_candidate"]
    hosts["hosts"][1]["vram_total_bytes"] -= 1
    assert evaluate_pair(m, hosts, kv_dtype="bf16")["memory_candidate"]


def test_quota_alone_is_not_proof():
    r = evaluate_pair(model(), pair(16 * GIB, quota_bytes=7 * GIB), kv_dtype="bf16")
    assert r["plan"]["m2"]["valid"]
    assert not any(h["fits_budget"] for h in r["single_hosts"])
    assert not r["single_impossible"] and not r["memory_candidate"]


@pytest.mark.parametrize("field,value", [
    ("model_revision", "other"), ("manifest_sha256", "0" * 64), ("weight_formats", []),
    ("kv_dtype", "f16"), ("context", 2048), ("concurrency", True), ("concurrency", 2),
    ("margin", "1/5"), ("offload", "cpu"),
])
def test_profile_drift(field, value):
    r = evaluate_pair(model(), pair(), kv_dtype="bf16")
    profile = json.loads(json.dumps(r["profile"], sort_keys=True))
    require_same_profile(r, profile)
    profile[field] = value
    with pytest.raises(AdmissionError) as err:
        require_same_profile(r, profile)
    assert err.value.code == ErrorCode.E_MANIFEST_MISMATCH


def test_tied_copy_only_on_split_can_invalidate_cut():
    m = model()
    hosts = pair()
    before = evaluate_pair(m, hosts, kv_dtype="f16")
    hosts["hosts"][1]["quota_bytes"] = before["plan"]["slices"][1]["total_bytes"]
    assert evaluate_pair(m, hosts, kv_dtype="f16")["memory_candidate"]
    m["partitions"][-1]["depends_on"] = ["embedding"]
    after = evaluate_pair(m, hosts, kv_dtype="f16")
    assert after["tied_copy_if_split_bytes"] == 2048
    assert after["single_hosts"][0] == before["single_hosts"][0]
    assert not after["memory_candidate"]


@pytest.mark.parametrize("change", ["context", "weights", "kv", "hosts", "margin", "dtype"])
def test_refuse_inconsistent_inputs(change):
    m, hosts = model(), pair()
    if change == "context":
        m["architecture"]["max_context"] = 4095
    if change == "weights":
        m["memory"]["weights_bytes"] += 1
    if change == "kv":
        m["partitions"][1]["kv_bytes_per_token"] += 1
        m["partitions"][2]["kv_bytes_per_token"] -= 1
    if change == "hosts":
        hosts["hosts"].pop()
    with pytest.raises(AdmissionError) as err:
        evaluate_pair(m, hosts, kv_dtype="f32" if change == "dtype" else "bf16",
                      margin="0.09" if change == "margin" else "0.1")
    expected = ErrorCode.E_MANIFEST_MISMATCH if change in {"kv", "weights", "dtype"} else ErrorCode.E_LIMIT
    assert err.value.code == expected


def test_container_headers_do_not_inflate_single_host_cost():
    m = model()
    before = evaluate_pair(m, pair(), kv_dtype="bf16")
    embedding = m["partitions"][0]
    embedding["size_bytes"] += 4096
    count = -(-embedding["size_bytes"] // embedding["chunk_size"])
    embedding["chunk_hashes"] = [embedding["chunk_hashes"][0]] * count
    embedding["merkle_root"] = merkle_root(embedding["chunk_hashes"])
    after = evaluate_pair(m, pair(), kv_dtype="bf16")
    assert before["single_hosts"] == after["single_hosts"]
    assert after["stored_bytes"] == before["stored_bytes"] + 4096
