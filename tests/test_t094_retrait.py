"""T-094 : purge bornée, relevé des résidus et répétition complète sans second PC."""
import json
import os
import socket

import pytest

from bench import t094_retrait as retrait

CRITERIA = json.loads(retrait.CRITERES.read_text(encoding="utf-8"))
ASK = {"registre": 2, "liste": 3, "processus": {}, "ports": {}, "empreinte": "f" * 64, "adresses": ["192.168.1.10"]}


@pytest.fixture
def folder(tmp_path):
    root = tmp_path.resolve() / "essai"

    def put(name, data=b"x"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    put("marque", b"m")
    return root, put


@pytest.mark.parametrize("path, expected", [
    ("version-retiree/src/a.py", "version_retiree"), ("version-gardee/src/a.py", "version_gardee"),
    ("version-gardee/src/__pycache__/a.pyc", "temporaires"), ("envoi.zip", "temporaires"), ("tmp/a", "temporaires"),
    ("registre/2.json", "registre_courant"), ("registre/1.json", "registres_anciens"),
    ("listes/3.bin", "liste_courante"), ("listes/2.bin", "listes_anciennes"),
    ("identites/x/cle", "identite_retiree"), ("plancher-x", "identite_retiree"),
    ("identites/c/cle", "identites_restantes"), ("certificats/x.cert", "certificats_retires"),
    ("certificats/r.cert", "certificats_restants"), ("sequence", "etat_anti_rejeu"),
    ("autorite/etat.db", "autorite"), ("ailleurs.txt", "inattendu"), ("identites/z/cle", "inattendu"),
])
def test_every_file_has_a_listed_class(path, expected):
    assert retrait.classer(path, 2, 3) == expected
    assert expected in CRITERIA["residus"]


def test_every_residue_has_a_check_or_a_reason():
    assert all({"controle", "raison"} & set(v) for v in CRITERIA["residus"].values())
    for classes in CRITERIA["a_zero"].values():
        assert set(classes) <= set(CRITERIA["residus"])


def test_audit_sees_planted_residues(folder):
    root, put = folder
    key = bytes(range(64))
    put("identites/x/cle", key)
    put("version-retiree/a.py")
    put("autorite/copie", b"--" + key[32:].hex().encode())
    put("registre/1.json", b"f" * 64)
    ids = ", ".join(map(str, retrait.prompt(1)))
    put("journaux/c.log", f"[{ids}] 192.168.1.10".encode())
    with socket.create_server(("127.0.0.1", 0)) as held:
        me, port = os.getpid(), held.getsockname()[1]
        ask = {**ASK, "processus": {"x": [[me, retrait.creation(me)], [me, 1]]}, "ports": {"x": [["127.0.0.1", port]]}}
        seen = retrait.relever(root, ask)
    assert seen["fichiers"]["version_retiree"] == seen["fichiers"]["identite_retiree"] == 1
    assert seen["processus"] == {"x": 1}  # même PID, autre date de création : un autre processus
    assert seen["ports"] == {"x": 1} and seen["copies_de_cles"] == 1
    assert seen["registres_citant_la_version_retiree"] == 1 and seen["journaux_marqueurs"] == 2
    assert retrait.relever(root, ask)["ports"] == {"x": 0}


def test_prompt_markers_match_the_requests():
    assert [retrait.prompt(i) for i in range(5)] == [retrait.pilote.request(i)[0] for i in range(5)]


@pytest.mark.parametrize("target", ["..", ".", "", "*", "tmp/*", "../essai/tmp", "outil", "sequence", "autorite",
                                    "version-gardee", "identites", "identites/x/../c", "C:/tmp", "/tmp"])
def test_purge_refuses_anything_not_named(folder, target):
    root, put = folder
    kept = put("tmp/a")
    with pytest.raises(ValueError):
        retrait.purger(root, ["tmp", target], "m")
    assert kept.exists()


def test_purge_removes_only_its_targets(folder):
    root, put = folder
    for name in ("version-retiree/src/a.py", "identites/x/cle", "identites/c/cle", "registre/1.json"):
        put(name)
    with pytest.raises(ValueError, match="autre passage"):
        retrait.purger(root, ["version-retiree"], "autre")
    assert retrait.purger(root, ["version-retiree", "identites/x", "registre/1.json", "tmp"], "m") == 3
    assert sorted(p.name for p in root.rglob("*") if p.is_file()) == ["cle", "marque"]


def test_purge_never_follows_a_link(folder, tmp_path):
    root, put = folder
    outside = tmp_path / "dehors"
    outside.mkdir()
    (outside / "garder").write_bytes(b"x")
    put("tmp/a")
    try:
        (root / "tmp" / "lien").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("liens symboliques interdits à ce compte")
    with pytest.raises(ValueError, match="lien"):
        retrait.purger(root, ["tmp"], "m")
    assert (outside / "garder").exists() and (root / "tmp" / "a").exists()


def test_capacity_follows_readiness_but_not_a_stale_budget_file():
    assert retrait.capacites({"c": True, "x": True})["route"] == "x"
    for state in (False, None):
        seen = retrait.capacites({"c": True, "x": state})
        assert seen["route"] == "c" and seen["plan"] == ["c", "r"]
        assert "x" in seen["plan_si_budgets_non_mis_a_jour"]
    assert retrait.capacites({"c": False, "x": False})["route"] == "E_NO_CAPACITY"


def test_rehearsal_on_loopback(tmp_path):
    """Procédure complète avec de vrais workers et le vrai transport chiffré."""
    pytest.importorskip("noise")
    # Sans réseau, la session longue finirait avant le délai de drainage figé.
    criteria = {**CRITERIA, "regles": {**CRITERIA["regles"], "delai_de_drainage_s": 0.02}}
    r = retrait.Repetition(criteria, "HEAD", retrait.Locale(tmp_path / "a"), retrait.Locale(tmp_path / "b"))
    report = retrait.repeter(r)
    assert all(report["controles"].values()), report
    assert set(report["controles"]) | {"demontage_complet"} == set(CRITERIA["criteres"])
    text = json.dumps(report)
    assert str(tmp_path) not in text and "127.0.0.1" not in text
