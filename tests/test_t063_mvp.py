"""T-063 : une preuve absente ou issue du mauvais matériel ne valide jamais un critère."""
import json

import pytest

from bench import t063_mvp as mvp
from bench.t063_mvp import FAIL, NEEDS, OPEN, PASS, RESULTS, build, declared, markdown

MANIFEST = "a" * 64


def green(files):
    return True, "simulé"


def block(requirements, **changes):
    """Rapport d'une recette sur deux hôtes, tel que T-044 ou T-039 devra le publier."""
    mvp_block = {"model": "M1", "network": "lan", "requirements": requirements,
                 "hosts": [{"id": "a", "gpu": "RTX A"}, {"id": "b", "gpu": "RTX B"}]}
    return {"gpu": "RTX A", "scope": "two physical hosts", "manifest_sha256": MANIFEST, "numeric_class": "qwen-m1-x",
            "mvp": {**mvp_block, **changes}}


def write(folder, name, value):
    (folder / name).write_text(json.dumps(value), encoding="utf-8")


def every(criteria):
    return {f"{n.criterion}.{n.key}": True for n in NEEDS if n.criterion in criteria
            and (n.criterion, n.key) not in mvp.SIMULATED_NEEDS}


def complete(folder, **changes):
    write(folder, "lan.json", block({**every(range(1, 12)), **changes}))
    write(folder, "m2.json", {**block(every([12]), model="M2"), "numeric_class": "m2-x"})
    write(folder, "t068_e3_m1_netem.json", {"profile": "M1", "verdict": PASS, "manifest_sha256": MANIFEST,
                                                  "numeric_class": "qwen-m1-x"})


def verdicts(dossier, profile):
    return {r["criterion"]: r["verdict"] for r in dossier["profiles"][profile]["criteria"]}


def test_twelve_criteria_are_covered():
    assert {n.criterion for n in NEEDS} == set(range(1, 13))
    assert len({(n.criterion, n.key) for n in NEEDS}) == len(NEEDS)


def test_empty_folder_proves_only_software(tmp_path):
    dossier = build(tmp_path, green)
    assert dossier["mvp_verdict"] == OPEN
    assert {k for k, v in verdicts(dossier, 1).items() if v == PASS} == {4, 9}
    assert verdicts(dossier, 2) == {12: OPEN}


def test_complete_dossier_passes_and_one_failure_fails(tmp_path):
    complete(tmp_path)
    assert build(tmp_path, green)["mvp_verdict"] == PASS
    complete(tmp_path, **{"11.http": False})
    dossier = build(tmp_path, green)
    assert dossier["mvp_verdict"] == FAIL and verdicts(dossier, 1)[11] == FAIL


def test_one_machine_never_proves_the_lan_profile(tmp_path):
    complete(tmp_path)
    hosts = [{"id": "a", "gpu": "RTX A"}]
    write(tmp_path, "lan.json", {**block(every(range(1, 12)), network="loopback", hosts=hosts), "scope": "loopback"})
    dossier = build(tmp_path, green)
    assert verdicts(dossier, 1)[11] == OPEN and verdicts(dossier, 0)[11] == PASS
    assert dossier["mvp_verdict"] == OPEN


def test_different_manifests_do_not_add_up(tmp_path):
    complete(tmp_path)
    write(tmp_path, "autre.json", {**block({"11.http": True}), "manifest_sha256": "b" * 64})
    dossier = build(tmp_path, green)
    assert not dossier["profiles"][1]["single_configuration"] and dossier["mvp_verdict"] == OPEN


def test_mixed_numeric_classes_do_not_add_up(tmp_path):
    complete(tmp_path)
    write(tmp_path, "autre.json", {**block({"11.http": True}), "numeric_class": "qwen-m1-y"})
    assert build(tmp_path, green)["mvp_verdict"] == OPEN


@pytest.mark.parametrize("name,changes", [
    ("lan.json", {"verdict": "fail"}), ("lan.json", {"checks": {"peer_loss": False}}),
    ("lan.json", {"model": "Qwen2.5-0.5B"}), ("lan.json", {"numeric_class": "cpu"}), ("lan.json", {"profile": "M2"}),
    ("lan.json", {"scope": "two stages on a single machine, 127.0.0.1"}), ("lan.json", {"scope": None}),
    ("m2.json", {"model": mvp.M1_MODEL}), ("m2.json", {"verdict": "fail"})])
def test_block_contradicted_by_its_report_is_refused(tmp_path, name, changes):
    complete(tmp_path)
    report = json.loads((tmp_path / name).read_text(encoding="utf-8"))
    write(tmp_path, name, {**report, **changes})
    dossier = build(tmp_path, green)
    assert dossier["mvp_verdict"] == OPEN and dossier["refused_reports"][0].startswith(name)


@pytest.mark.parametrize("scenarios,expected", [
    ([], OPEN), ([("cpu", "pass"), ("ram", "pass")], OPEN),
    ([("cpu", "reference"), ("ram", "pass"), ("vram", "pass")], OPEN),
    ([("cpu", "pass"), ("ram", "pass"), ("vram", "pass")], PASS),
    ([("cpu", "pass"), ("ram", "fail"), ("vram", "pass")], FAIL)])
def test_quota_report_needs_each_resource(tmp_path, scenarios, expected):
    write(tmp_path, "t046_quotas_windows11_rtx5090.json", {
        "local_stop_m1": {"x": 1}, "scenarios": [{"resource": r, "verdict": v} for r, v in scenarios]})
    needs = [n for r in build(tmp_path, green)["profiles"][0]["criteria"] for n in r["requirements"]]
    assert next(n["verdict"] for n in needs if n["requirement"] == "6.cpu_ram_vram") == expected


def test_report_without_manifest_blocks_the_profile(tmp_path):
    complete(tmp_path)
    report = block(every(range(1, 12)))
    del report["manifest_sha256"]
    write(tmp_path, "lan.json", report)
    dossier = build(tmp_path, green)
    assert dossier["profiles"][1]["undeclared_manifest_or_class"] and dossier["mvp_verdict"] == OPEN


@pytest.mark.parametrize("changes", [
    {"hosts": [{"id": "a", "gpu": "RTX A"}]},                                       # LAN à un hôte
    {"hosts": [{"id": "a", "gpu": "RTX A"}, {"id": "a", "gpu": "RTX B"}]},          # même hôte deux fois
    {"hosts": [{"id": "a", "gpu": "RTX C"}, {"id": "b", "gpu": "RTX B"}]},          # GPU contredit par le rapport
    {"hosts": [{"id": "a", "gpu": None}, {"id": "b", "gpu": "RTX A"}]}, {"hosts": []},
    {"model": "dev"}, {"network": "wan"}, {"requirements": {"11.inconnu": True}}, {"requirements": {"11.http": 1}}])
def test_inconsistent_declaration_is_refused_and_reported(tmp_path, changes):
    complete(tmp_path)
    write(tmp_path, "lan.json", block(**{"requirements": every(range(1, 12)), **changes}))
    dossier = build(tmp_path, green)
    assert dossier["mvp_verdict"] == OPEN
    assert len(dossier["refused_reports"]) == 1 and dossier["refused_reports"][0].startswith("lan.json")


def test_lan_claim_contradicted_by_scope_is_refused():
    with pytest.raises(ValueError):
        declared({**block({"11.http": True}), "scope": "two stages on one GPU, loopback"})


@pytest.mark.parametrize("content", [b"{", b"[]", b"\xff", b"{}"])
def test_unreadable_report_is_not_a_proof(tmp_path, content):
    (tmp_path / "t044_http_m1_rtx5090.json").write_bytes(content)
    assert verdicts(build(tmp_path, green), 0)[11] == OPEN


def test_digest_does_not_depend_on_line_endings(tmp_path):
    (tmp_path / "a.json").write_bytes(b'{\n"a": 1}\n')
    (tmp_path / "b.json").write_bytes(b'{\r\n"a": 1}\r\n')
    assert mvp.read_report(tmp_path / "a.json") == mvp.read_report(tmp_path / "b.json")


def test_failed_or_empty_tests(tmp_path):
    assert verdicts(build(tmp_path, lambda f: (False, "1 en échec")), 1)[4] == FAIL
    assert verdicts(build(tmp_path, lambda f: (None, "aucun")), 1)[4] == OPEN


def test_published_reports_are_read_and_stay_single_host():
    """Les rapports actuels viennent d'une carte ou du modèle CPU : le profil LAN ne peut pas passer."""
    dossier = build(RESULTS, green)
    assert dossier["refused_reports"] == []
    lan = {n["requirement"]: n for r in dossier["profiles"][1]["criteria"] for n in r["requirements"]}
    assert lan["11.http"]["verdict"] == OPEN and "loopback" in lan["11.http"]["refused"][0]
    assert lan["1.lien"]["verdict"] == OPEN and "dev" in lan["1.lien"]["refused"][0]
    local = {n["requirement"]: n for r in dossier["profiles"][0]["criteria"] for n in r["requirements"]}
    assert all(local[k]["verdict"] == PASS for k in ("3.e2", "8.reprise", "10.kv", "11.http"))
    assert not any("illisible" in x for n in (*lan.values(), *local.values()) for x in n["refused"])
    assert "| 11.http" in markdown(dossier)


def test_real_test_run_is_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(mvp, "ROOT", tmp_path)
    (tmp_path / "test_x.py").write_text("import pytest\ndef test_a(): pass\ndef test_b(): pytest.skip()\n")
    assert mvp.run_tests(("test_x.py",)) == (True, "1 tests réussis, 0 en échec, 1 ignorés")
    (tmp_path / "test_y.py").write_text("def test_a(): assert 0\n")
    assert mvp.run_tests(("test_y.py",))[0] is False
    assert mvp.run_tests(("absent.py",))[0] is not True
