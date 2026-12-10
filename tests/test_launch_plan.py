"""T-031 : CLI de plan de lancement (manifeste vérifié + budgets -> coupure contiguë, v9 §1.6, §10.1)."""

from __future__ import annotations

import copy
import json

import pytest

from p2pinfer.devmodel import dev_manifest
from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.launch_plan import build_plan, launch_ranges, main, manifest_groups, parse_hosts
from p2pinfer.memory import GIB, MAX_HOSTS, host_budget, kv_bytes
from p2pinfer.model import ModelConfig

SEED = 7
CTX = 128
BIG = 8 * GIB  # VRAM totale : le budget effectif est fixé par le quota


@pytest.fixture(scope="module")
def manifest():
    return dev_manifest(ModelConfig(n_layers=6), SEED)


def hosts(*quotas, **extra):
    return parse_hosts({"hosts": [{"id": f"h{i}", "vram_total_bytes": BIG, "quota_bytes": q, **extra}
                                  for i, q in enumerate(quotas)]})


def synthetic(manifest, sizes, kv=0, buffers=0, tied=False):
    """Manifeste (non signé, pour build_plan seul) à 2 couches dont on impose les tailles."""
    m = copy.deepcopy(manifest)
    m["architecture"]["layers"] = len(sizes) - 2
    keep = {"embedding", "output-head"} | {f"layer-{i:04d}" for i in range(len(sizes) - 2)}
    m["partitions"] = [p for p in m["partitions"] if p["partition_id"] in keep]
    for p, s in zip(m["partitions"], sizes):
        p["size_bytes"] = s
        p["kv_bytes_per_token"] = kv if p["role"] == "layers" else 0
        if p["role"] == "output_head" and not tied:
            p.pop("depends_on", None)
    m["memory"]["buffers_bytes"] = buffers
    return m


# --------------------------------------------------------------------------- plan


def test_groups_follow_chain_order_and_tied_copy(manifest):
    groups, tied = manifest_groups(manifest)
    assert [g.partition_id for g in groups][0] == "embedding"
    assert [g.partition_id for g in groups][-1] == "output-head"
    assert [g.layer_range for g in groups[1:-1]] == [(i, i + 1) for i in range(6)]
    assert tied == groups[0].size_bytes > 0  # tête liée à l'embedding (depends_on)


def test_feasible_plan_covers_every_partition_within_budget(manifest):
    plan = build_plan(manifest, hosts(1_000_000, 1_000_000), context=CTX, m2=True)
    assert plan["feasible"] and plan["m2"]["valid"], plan
    flat = [pid for s in plan["slices"] for pid in s["partitions"]]
    assert flat == [p.partition_id for p in manifest_groups(manifest)[0]]
    assert [s["layer_range"] for s in plan["slices"]] == [[0, 3], [3, 6]]
    assert plan["slices"][0]["has_embedding"] and plan["slices"][-1]["has_head"]
    for s in plan["slices"]:
        assert s["total_bytes"] == s["subtotal_bytes"] + s["margin_bytes"] <= s["budget_bytes"]
        assert s["margin_bytes"] * 10 >= s["subtotal_bytes"]  # marge ≥ 10 %


def test_subtotal_matches_manifest_arithmetic(manifest):
    plan = build_plan(manifest, hosts(1_000_000, 1_000_000), context=CTX, concurrency=1)
    parts = {p["partition_id"]: p for p in manifest["partitions"]}
    buffers = manifest["memory"]["buffers_bytes"]
    for s in plan["slices"]:
        want = buffers + sum(parts[pid]["size_bytes"] + kv_bytes(parts[pid]["kv_bytes_per_token"], CTX)
                             for pid in s["partitions"])
        if s["tied_copy"]:
            want += parts["embedding"]["size_bytes"]
        assert s["subtotal_bytes"] == want
    assert plan["slices"][-1]["tied_copy"] and not plan["slices"][0]["tied_copy"]


def test_context_and_concurrency_scale_kv(manifest):
    small = build_plan(manifest, hosts(10**8), context=16)
    big = build_plan(manifest, hosts(10**8), context=CTX, concurrency=2)
    kv = sum(p["kv_bytes_per_token"] for p in manifest["partitions"])
    assert big["slices"][0]["subtotal_bytes"] - small["slices"][0]["subtotal_bytes"] == kv * (2 * CTX - 16)


def test_counterexample_sum_of_budgets_is_only_a_first_filter(manifest):
    """§1.6 : budgets 7 + 7 Gio, groupes indivisibles 7,5 + 2,5 Gio -> aucun plan."""
    m = synthetic(manifest, [0, 15 * GIB // 2, 5 * GIB // 2, 0])
    hs = hosts(7 * GIB, 7 * GIB)
    assert sum(h.budget for h in hs) >= 10 * GIB  # le premier filtre passerait
    plan = build_plan(m, hs, context=1, m2=True)
    assert not plan["feasible"] and plan["slices"] == [] and plan["reasons"]
    assert not plan["m2"]["valid"]
    with pytest.raises(AdmissionError) as e:
        launch_ranges(plan)
    assert e.value.code is ErrorCode.E_NO_CAPACITY


def test_m2_rejects_a_host_able_to_run_the_model_alone(manifest):
    plan = build_plan(manifest, hosts(10**8, 1_000_000), context=CTX, m2=True)
    assert plan["feasible"] and not plan["m2"]["valid"]
    assert plan["m2"]["single_hosts"] == ["h0"]


def test_overhead_and_committed_reduce_capacity(manifest):
    ok = build_plan(manifest, hosts(1_000_000, 1_000_000), context=CTX)
    assert ok["feasible"]
    loaded = parse_hosts({"hosts": [
        {"id": "a", "vram_total_bytes": BIG, "quota_bytes": 1_000_000, "overhead_bytes": 200_000},
        {"id": "b", "vram_total_bytes": BIG, "quota_bytes": 1_000_000, "committed_bytes": 900_000}]})
    assert not build_plan(manifest, loaded, context=CTX)["feasible"]


def test_plan_is_deterministic_and_json_serialisable(manifest):
    a = build_plan(manifest, hosts(1_000_000, 1_000_000), context=CTX, m2=True)
    b = build_plan(manifest, hosts(1_000_000, 1_000_000), context=CTX, m2=True)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


@pytest.mark.parametrize("kw,code", [
    ({"context": CTX + 1}, ErrorCode.E_LIMIT),     # au-delà de max_context du manifeste
    ({"context": 0}, ErrorCode.E_LIMIT),
    ({"context": True}, ErrorCode.E_LIMIT),
    ({"context": CTX, "concurrency": 0}, ErrorCode.E_LIMIT),
    ({"context": CTX, "margin": "0.05"}, ErrorCode.E_LIMIT),  # marge < 10 %
    ({"context": CTX, "margin": "abc"}, ErrorCode.E_MALFORMED),
])
def test_plan_parameters_are_bounded(manifest, kw, code):
    with pytest.raises(AdmissionError) as e:
        build_plan(manifest, hosts(1_000_000), **kw)
    assert e.value.code is code


# --------------------------------------------------------------------------- budgets


def test_budget_uses_host_budget_rule():
    (h,) = parse_hosts({"hosts": [{"id": "a", "vram_total_bytes": BIG, "quota_bytes": 3 * GIB,
                                   "committed_bytes": GIB}]})
    assert h.budget == host_budget(BIG, 3 * GIB, GIB) == 2 * GIB


def inventory(devices, status="ok"):
    return {"schema_version": 1, "cpu": {}, "ram": {},
            "gpu": {"source": "nvml", "status": status, "devices": devices}}


def test_budget_from_agent_inventory():
    inv = inventory([{"index": 0, "status": "detected", "vram_total_bytes": 4 * GIB},
                     {"index": 1, "status": "detected", "vram_total_bytes": 16 * GIB}])
    (h,) = parse_hosts({"hosts": [{"id": "a", "inventory": inv, "gpu_index": 1}]})
    assert h.vram_total_bytes == 16 * GIB


@pytest.mark.parametrize("doc,code", [
    ([], ErrorCode.E_MALFORMED),
    ({"hosts": [], "extra": 1}, ErrorCode.E_MALFORMED),
    ({"hosts": []}, ErrorCode.E_LIMIT),
    ({"hosts": [{"id": f"h{i}", "vram_total_bytes": 1} for i in range(MAX_HOSTS + 1)]}, ErrorCode.E_LIMIT),
    ({"hosts": [{"id": "a", "vram_total_bytes": 1, "vram": 2}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "vram_total_bytes": 1}, {"id": "a", "vram_total_bytes": 1}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "", "vram_total_bytes": 1}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a\n", "vram_total_bytes": 1}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a"}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "vram_total_bytes": True}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "vram_total_bytes": 1.5}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "vram_total_bytes": -1}]}, ErrorCode.E_LIMIT),
    ({"hosts": [{"id": "a", "vram_total_bytes": 1 << 60}]}, ErrorCode.E_LIMIT),
    ({"hosts": [{"id": "a", "vram_total_bytes": 1, "gpu_index": 0}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "vram_total_bytes": 1, "inventory": {}}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "inventory": {"schema_version": 2}}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "inventory": inventory([], status="disabled")}]}, ErrorCode.E_NO_CAPACITY),
    ({"hosts": [{"id": "a", "inventory": inventory([{"index": 0, "status": "unavailable"}])}]},
     ErrorCode.E_NO_CAPACITY),
    ({"hosts": [{"id": "a", "inventory": inventory([{"index": 0, "status": "detected",
                                                     "vram_total_bytes": None}])}]}, ErrorCode.E_NO_CAPACITY),
    ({"hosts": [{"id": "a", "inventory": inventory([]), "gpu_index": 0}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "inventory": inventory([]), "gpu_index": "0"}]}, ErrorCode.E_MALFORMED),
])
def test_untrusted_budget_file_is_refused(doc, code):
    with pytest.raises(AdmissionError) as e:
        parse_hosts(doc)
    assert e.value.code is code


# --------------------------------------------------------------------------- lancement


def test_launch_refuses_a_host_without_layers(manifest):
    """Le plan exact peut isoler l'embedding sur un petit hôte : un worker ne sait pas le porter."""
    m = synthetic(manifest, [GIB, 3 * GIB, 3 * GIB, 0])
    plan = build_plan(m, hosts(GIB + GIB // 2, 7 * GIB), context=1)
    assert plan["feasible"] and plan["slices"][0]["partitions"] == ["embedding"]
    assert plan["slices"][0]["layer_range"] == [0, 0]
    with pytest.raises(AdmissionError) as e:
        launch_ranges(plan)
    assert e.value.code is ErrorCode.E_UNSUPPORTED


# --------------------------------------------------------------------------- CLI


@pytest.fixture()
def files(tmp_path, manifest):
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    def budgets(*quotas):
        p = tmp_path / "hosts.json"
        p.write_text(json.dumps({"hosts": [{"id": f"h{i}", "vram_total_bytes": BIG, "quota_bytes": q}
                                           for i, q in enumerate(quotas)]}), encoding="utf-8")
        return str(p)
    return str(mpath), budgets, tmp_path


def run(capsys, *argv):
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, (json.loads(out) if out.strip() else None), (json.loads(err) if err.strip() else None)


def test_cli_writes_plan(files, capsys):
    m, budgets, tmp = files
    out = tmp / "plan.json"
    code, _, err = run(capsys, "--manifest", m, "--budgets", budgets(1_000_000, 1_000_000), "--dev-key",
                       "--context", CTX, "--m2", "--output", out)
    assert code == 0 and err is None
    plan = json.loads(out.read_text(encoding="utf-8"))
    assert plan["feasible"] and plan["m2"]["valid"] and len(plan["slices"]) == 2


def test_cli_infeasible_plan_exits_1_without_launch(files, capsys):
    m, budgets, _ = files
    code, plan, _ = run(capsys, "--manifest", m, "--budgets", budgets(300_000, 300_000), "--dev-key",
                        "--context", CTX)
    assert code == 1 and not plan["feasible"]
    code, plan, err = run(capsys, "--manifest", m, "--budgets", budgets(300_000, 300_000), "--dev-key",
                          "--context", CTX, "--launch", "--seed", SEED)
    assert code == 2 and plan is None and err["error"] == "E_NO_CAPACITY"


def test_cli_m2_invalid_exits_1(files, capsys):
    m, budgets, _ = files
    code, plan, _ = run(capsys, "--manifest", m, "--budgets", budgets(10**8, 10**8), "--dev-key",
                        "--context", CTX, "--m2")
    assert code == 1 and plan["feasible"] and not plan["m2"]["valid"]


def test_cli_requires_a_trusted_signature(files, capsys):
    m, budgets, _ = files
    code, _, err = run(capsys, "--manifest", m, "--budgets", budgets(10**8))
    assert code == 2 and err["error"] == "E_UNTRUSTED"
    other = "aa" * 32
    code, _, err = run(capsys, "--manifest", m, "--budgets", budgets(10**8), "--trusted-key", f"x={other}")
    assert code == 2 and err["error"] == "E_UNTRUSTED"
    code, _, err = run(capsys, "--manifest", m, "--budgets", budgets(10**8), "--trusted-key", "bad")
    assert code == 2 and err["error"] == "E_MALFORMED"


def test_cli_refuses_tampered_manifest(files, capsys, manifest):
    m, budgets, tmp = files
    bad = copy.deepcopy(manifest)
    bad["partitions"][1]["kv_bytes_per_token"] = 0  # sous-estimer le KV pour forcer un plan
    p = tmp / "tampered.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    code, _, err = run(capsys, "--manifest", p, "--budgets", budgets(10**8), "--dev-key")
    assert code == 2 and err["error"] == "E_MANIFEST_MISMATCH"
    bad["partitions"][1]["size_bytes"] = 1  # incohérent avec les chunks : refusé avant la signature
    p.write_text(json.dumps(bad), encoding="utf-8")
    code, _, err = run(capsys, "--manifest", p, "--budgets", budgets(10**8), "--dev-key")
    assert code == 2 and err["error"] == "E_MALFORMED"


def test_cli_refuses_unreadable_inputs(files, capsys):
    m, budgets, tmp = files
    junk = tmp / "junk.json"
    junk.write_text("{not json", encoding="utf-8")
    code, _, err = run(capsys, "--manifest", m, "--budgets", junk, "--dev-key")
    assert code == 2 and err["error"] == "E_MALFORMED"
    code, _, err = run(capsys, "--manifest", tmp / "absent.json", "--budgets", junk, "--dev-key")
    assert code == 2 and err["error"] == "E_MALFORMED"
    huge = tmp / "huge.json"
    huge.write_bytes(b" " * ((1 << 20) + 1))
    code, _, err = run(capsys, "--manifest", m, "--budgets", huge, "--dev-key")
    assert code == 2 and err["error"] == "E_LIMIT"


def test_cli_launch_three_hosts_matches_monolithic(files, capsys):
    m, budgets, _ = files
    code, plan, err = run(capsys, "--manifest", m, "--budgets", budgets(700_000, 700_000, 700_000),
                          "--dev-key", "--context", CTX, "--m2", "--launch", "--seed", SEED, "--tokens", 6)
    assert code == 0, err
    assert [s["layer_range"] for s in plan["launch"]["stages"]] == [[0, 2], [2, 4], [4, 6]]
    assert plan["launch"]["identical_to_monolithic"] and plan["launch"]["generated_tokens"] == 6


def test_cli_launch_refuses_other_seed(files, capsys):
    m, budgets, _ = files
    code, _, err = run(capsys, "--manifest", m, "--budgets", budgets(1_000_000, 1_000_000), "--dev-key",
                       "--context", CTX, "--launch", "--seed", SEED + 1)
    assert code == 2 and err["error"] == "E_MANIFEST_MISMATCH"
