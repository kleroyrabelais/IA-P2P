"""T-031 : CLI de plan de lancement (manifeste vérifié + budgets -> coupure contiguë, v9 §1.6, §10.1)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from p2pinfer.devmodel import dev_manifest
from p2pinfer.errors import AdmissionError, ErrorCode, ManifestError
from p2pinfer.launch_plan import (build_plan, launch_ranges, load_budgets, main, manifest_groups,
                                  parse_hosts)
from p2pinfer.manifest import validate_manifest
from p2pinfer.memory import GIB, MAX_HOSTS, host_budget, kv_bytes
from p2pinfer.model import ModelConfig

SEED = 7
CONFORMANCE = Path(__file__).resolve().parents[1] / "conformance" / "manifests"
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
    m["memory"]["weights_bytes"] = sum(p["size_bytes"] for p in m["partitions"])
    m["memory"]["kv_bytes_per_token"] = sum(p["kv_bytes_per_token"] for p in m["partitions"])
    return m


# --------------------------------------------------------------------------- plan


def test_groups_follow_chain_order_and_tied_copy(manifest):
    groups, tied = manifest_groups(manifest)
    # L'embedding est solidaire de la 1re couche et la tête de la dernière (règle du worker).
    assert groups[0].partitions == ("embedding", "layer-0000") and groups[0].has_embedding
    assert groups[-1].partitions == ("layer-0005", "output-head") and groups[-1].has_head
    assert [g.layer_range for g in groups] == [(i, i + 1) for i in range(6)]
    sizes = {p["partition_id"]: p["size_bytes"] for p in manifest["partitions"]}
    assert groups[0].size_bytes == sizes["embedding"] + sizes["layer-0000"]
    assert tied == sizes["embedding"] > 0  # tête liée à l'embedding (depends_on)


def test_no_plan_leaves_a_host_without_layers(manifest):
    """Régression : l'hôte de queue recevait la tête seule ([6, 6]) alors qu'une coupure
    lançable existait (layer-0005 + tête)."""
    plan = build_plan(manifest, hosts(1_652_429, 500_000), context=CTX, m2=True)
    assert plan["feasible"] and plan["m2"]["valid"]
    assert plan["slices"][-1]["partitions"] == ["layer-0005", "output-head"]
    assert launch_ranges(plan) == [(0, 5), (5, 6)]


def test_other_dependencies_are_refused(manifest):
    m = copy.deepcopy(manifest)
    m["partitions"][3]["depends_on"] = ["embedding"]  # une couche chargerait l'embedding sans le budgéter
    with pytest.raises(ManifestError) as e:
        build_plan(m, hosts(10**8), context=CTX)
    assert e.value.code is ErrorCode.E_UNSUPPORTED


def test_kv_total_must_match_partitions(manifest):
    m = copy.deepcopy(manifest)
    m["memory"]["kv_bytes_per_token"] += 1
    with pytest.raises(ManifestError) as e:
        build_plan(m, hosts(10**8), context=CTX)
    assert e.value.code is ErrorCode.E_UNSUPPORTED


def test_kv_outside_layers_is_refused(manifest):
    m = copy.deepcopy(manifest)
    m["partitions"][0]["kv_bytes_per_token"] = 8
    m["memory"]["kv_bytes_per_token"] += 8
    with pytest.raises(ManifestError) as e:
        build_plan(m, hosts(10**8), context=CTX)
    assert e.value.code is ErrorCode.E_UNSUPPORTED


@pytest.mark.parametrize("name", ["valid_minimal", "valid_full"])
def test_normative_valid_manifests_are_planned(name):
    """Les vecteurs « ok » de conformance/ restent planifiables (aucune règle de validité ajoutée)."""
    m = json.loads((CONFORMANCE / f"{name}.json").read_text(encoding="utf-8"))
    validate_manifest(m)
    plan = build_plan(m, hosts(10**8, 10**8), context=16)
    assert plan["feasible"]
    assert [pid for sl in plan["slices"] for pid in sl["partitions"]] == [p["partition_id"] for p in m["partitions"]]
    assert plan["slices"][0]["layer_range"][0] == 0 and plan["slices"][-1]["layer_range"][1] == 4


def test_feasible_plan_covers_every_partition_within_budget(manifest):
    plan = build_plan(manifest, hosts(1_000_000, 1_000_000), context=CTX, m2=True)
    assert plan["feasible"] and plan["m2"]["valid"], plan
    flat = [pid for s in plan["slices"] for pid in s["partitions"]]
    assert flat == [pid for g in manifest_groups(manifest)[0] for pid in g.partitions]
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
    ({"context": CTX, "margin": "1/5"}, ErrorCode.E_MALFORMED),    # décimal simple seulement
    ({"context": CTX, "margin": "1e-1"}, ErrorCode.E_MALFORMED),
    ({"context": CTX, "margin": "1e-999999999"}, ErrorCode.E_MALFORMED),  # pas de 10**exposant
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
    ({"hosts": [{"id": "\u2603", "vram_total_bytes": 1}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a b", "vram_total_bytes": 1}]}, ErrorCode.E_MALFORMED),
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
    ({"hosts": [{"id": "a", "inventory": {"schema_version": 1, "gpu": "garbage"}}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "inventory": {"schema_version": 1, "gpu": {"status": "ok"}}}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "inventory": inventory([], status="weird")}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "inventory": inventory([{"index": 0.0, "status": "detected",
                                                     "vram_total_bytes": 8}])}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "inventory": inventory([
        {"index": 0, "status": "detected", "vram_total_bytes": 8},
        {"index": 0, "status": "detected", "vram_total_bytes": 1}])}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "inventory": inventory(["x"])}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "inventory": inventory([{"index": 0, "status": [1]}])}]}, ErrorCode.E_MALFORMED),
    ({"hosts": [{"id": "a", "inventory": inventory([{"index": 0, "status": "bogus"}])}]}, ErrorCode.E_MALFORMED),
])
def test_untrusted_budget_file_is_refused(doc, code):
    with pytest.raises(AdmissionError) as e:
        parse_hosts(doc)
    assert e.value.code is code


# --------------------------------------------------------------------------- lancement


def test_launch_ranges_defends_against_a_layerless_slice():
    plan = {"feasible": True, "slices": [{"host_id": "a", "partitions": ["embedding"], "layer_range": [0, 0]}]}
    with pytest.raises(AdmissionError) as e:
        launch_ranges(plan)
    assert e.value.code is ErrorCode.E_UNSUPPORTED


@pytest.mark.parametrize("raw", [
    b'{"hosts":[{"id":"a","vram_total_bytes":1000,"vram_total_bytes":100000000000}]}',  # clé dupliquée
    b'{"hosts":[{"id":"a","vram_total_bytes":NaN}]}',
    b'{"hosts":' + b"[" * 100_000 + b"]" * 100_000 + b"}",                               # profondeur
    b"\xff\xfe",
    b"[1]",
])
def test_budget_file_decoding_is_strict(raw):
    with pytest.raises(AdmissionError) as e:
        load_budgets(raw)
    assert e.value.code is ErrorCode.E_MALFORMED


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


@pytest.fixture()
def no_launch(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("aucun worker ne doit être lancé")
    monkeypatch.setattr("p2pinfer.worker.launch_worker", boom)


def test_cli_m2_invalid_plan_launches_nothing(files, capsys, no_launch):
    m, budgets, _ = files
    code, plan, err = run(capsys, "--manifest", m, "--budgets", budgets(10**8, 10**8), "--dev-key",
                          "--context", CTX, "--m2", "--launch", "--seed", SEED)
    assert code == 2 and plan is None and err["error"] == "E_NO_CAPACITY"


def test_launch_refuses_generation_above_planned_context(files, capsys, no_launch):
    manifest, budgets, _ = files
    rc, _, err = run(capsys, "--manifest", manifest, "--budgets", budgets(100_000_000),
                     "--dev-key", "--context", 5, "--launch", "--seed", SEED,
                     "--prompt", "1,2,3,4,5", "--tokens", 2)
    assert rc == 2 and err["error"] == "E_LIMIT"


def test_cli_infeasible_plan_launches_nothing(files, capsys, no_launch):
    m, budgets, _ = files
    code, _, err = run(capsys, "--manifest", m, "--budgets", budgets(300_000, 300_000), "--dev-key",
                       "--context", CTX, "--launch", "--seed", SEED)
    assert code == 2 and err["error"] == "E_NO_CAPACITY"


@pytest.mark.parametrize("prompt,tokens,code", [("300", 4, "E_MALFORMED"), ("-1", 4, "E_MALFORMED"),
                                                (",".join(["1"] * 125), 8, "E_LIMIT"), ("x", 4, "E_MALFORMED")])
def test_cli_prompt_is_validated_before_launch(files, capsys, no_launch, prompt, tokens, code):
    m, budgets, _ = files
    rc, _, err = run(capsys, "--manifest", m, "--budgets", budgets(1_000_000, 1_000_000), "--dev-key",
                     "--context", CTX, "--launch", "--seed", SEED, "--prompt", prompt, "--tokens", tokens)
    assert rc == 2 and err["error"] == code


def test_cli_output_write_failure_is_reported(files, capsys):
    m, budgets, tmp = files
    code, _, err = run(capsys, "--manifest", m, "--budgets", budgets(1_000_000, 1_000_000), "--dev-key",
                       "--context", CTX, "--output", tmp / "absent" / "plan.json")
    assert code == 2 and err["error"] == "E_INTERNAL"


def test_cli_output_is_ascii_safe(files, capsys):
    """Les messages (accents) et identifiants sortent en JSON ASCII : pas d'échec sur cp1252."""
    m, _, tmp = files
    code = main(["--manifest", m, "--budgets", str(tmp / "absent.json"), "--dev-key"])
    _, err = capsys.readouterr()
    assert code == 2 and err.isascii() and json.loads(err)["error"] == "E_MALFORMED"
