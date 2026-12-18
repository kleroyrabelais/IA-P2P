"""T-093 : la porte d'arrêt et la vérification des versions, sans second PC."""
import json

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from bench import t093_pilot as pilot
from bench.t093_pilot import Gate, Observation, Refusal, check_version, sign_register

RULES = json.loads(pilot.OBJECTIVES.read_text(encoding="utf-8"))["regles"]
LIMITS = {"itl_p95_ms": 20.0, "ttft_p95_ms": 80.0}
KEY = Ed25519PrivateKey.generate()
PUBLIC = KEY.public_key().public_bytes_raw()


def healthy(**changes):
    return Observation(**{"outcome": "ok", "identical": True, "ttft_ms": 30.0, "itl_ms": [12.0] * 23, **changes})


def run(*seen):
    gate = Gate(RULES, LIMITS)
    for count, observation in enumerate(seen, 1):
        reasons = gate.observe(observation)
        if reasons:
            return count, reasons
    return None


def test_healthy_window_never_stops():
    assert run(*[healthy()] * (RULES["fenetre_requetes"] + 1)) is None


@pytest.mark.parametrize("bad, reason", [
    (healthy(identical=False), "sorties_differentes"),
    (healthy(kv_sessions=1), "kv_not_released"),
    (healthy(kv_bytes=64), "kv_not_released"),
    (Observation("E_INTERNAL"), "repeated_errors"),
    (Observation("E_PEER_LOST", stages=0), "node_unavailable"),
])
def test_functional_fault_stops_at_once(bad, reason):
    count, reasons = run(healthy(), healthy(), bad, healthy())
    assert count == 3 and reason in reasons


def test_latency_stops_only_after_enough_requests():
    count, reasons = run(*[healthy(itl_ms=[52.0] * 23)] * 16)
    assert (count, reasons) == (RULES["requetes_avant_latence"] + 1, ["itl_over_budget"])
    assert run(*[healthy(ttft_ms=81.0)] * 16)[1] == ["ttft_over_budget"]


def test_warmup_is_checked_but_not_timed():
    assert run(healthy(ttft_ms=900.0, itl_ms=[300.0] * 23), *[healthy()] * 15) is None
    assert run(healthy(identical=False)) == (1, ["sorties_differentes"])


def test_frozen_limits_follow_the_announced_rule():
    assert pilot.freeze(RULES, {"itl_p95_ms": 20, "ttft_p95_ms": 40}) == {"itl_p95_ms": 30, "ttft_p95_ms": 90}
    assert pilot.freeze(RULES, {"itl_p95_ms": 900, "ttft_p95_ms": 9000}) == {"itl_p95_ms": 250, "ttft_p95_ms": 8000}


def test_committed_limits_come_from_the_reference():
    value = json.loads(pilot.OBJECTIVES.read_text(encoding="utf-8"))
    assert (value["reference"] is None) == (value["seuils"] is None)
    if value["seuils"]:
        assert value["seuils"] == pilot.freeze(value["regles"], value["reference"]["pire_p95_vu"])


@pytest.fixture
def store(tmp_path):
    files = {"src/a.py": b"a = 1\n", "src/b.py": b"b = 2\n"}
    machine = pilot.LocalMachine(tmp_path / "pc")
    machine.put("bonne", files)
    machine.put("candidate", {**files, "src/a.py": b"a = 2\n"})
    good, candidate = (pilot.digest_files(pilot.read_version(machine.folder / n)) for n in ("bonne", "candidate"))

    def check(name, usage="restauration", data=sign_register(KEY, 2, good, [candidate])):
        register = machine.folder / "registre.json"
        register.write_bytes(data)
        return check_version(machine.folder / name, register, PUBLIC, usage, machine.folder / "vu")

    return machine, check, good, candidate


def test_candidate_is_allowed_for_pilot_only(store):
    _, check, good, candidate = store
    assert check("bonne") == good and check("candidate", "pilote") == candidate
    with pytest.raises(Refusal, match="non autorisée"):
        check("candidate")


@pytest.mark.parametrize("path, data", [("src/a.py", b"a = 1\n#"), ("src/ajout.py", b""),
                                        ("src/__pycache__/a.pyc", b"x")])
def test_changed_or_added_file_is_refused(store, path, data):
    machine, check, *_ = store
    machine.put("bonne", {path: data})
    for usage in pilot.USAGES:
        with pytest.raises(Refusal, match="altérée"):
            check("bonne", usage)


def test_register_forged_edited_or_replayed_is_refused(store):
    _, check, good, candidate = store
    check("bonne")
    edited = json.loads(sign_register(KEY, 2, good, [candidate]))
    edited["registre"]["autorisee"] = candidate
    for data in (sign_register(Ed25519PrivateKey.generate(), 3, candidate), json.dumps(edited).encode(),
                 b"{}", b"[" * 5000, b"\xff", b"x" * (pilot.MAX_REGISTER + 1),
                 sign_register(KEY, 3, "court")):
        with pytest.raises(Refusal, match="registre invalide"):
            check("candidate", data=data)
    with pytest.raises(Refusal, match="plus ancien"):
        check("bonne", data=sign_register(KEY, 1, good))


def test_candidates_change_only_the_deployed_copy():
    source = pilot.build_version("HEAD")
    prints = {pilot.digest_files(source)}
    for name, (path, _, _) in pilot.CANDIDATES.items():
        files = pilot.build_version("HEAD", name)
        assert {k for k in files if files[k] != source.get(k)} == {path}
        compile(files[path], path, "exec")
        prints.add(pilot.digest_files(files))
    assert len(prints) == 1 + len(pilot.CANDIDATES)
    assert b"T-093" not in (pilot.ROOT / pilot.WORKER).read_bytes()


def test_rehearsal_on_loopback(tmp_path):
    """Boucle complète avec de vrais workers. Seuils larges : aucune latence n'est jugée ici."""
    pytest.importorskip("noise")
    rules = {**RULES, "fenetre_requetes": 3, "tokens_par_requete": 24}
    r = pilot.Rehearsal(rules, "HEAD", pilot.LocalMachine(tmp_path / "a"), pilot.LocalMachine(tmp_path / "b"))
    report = pilot.rehearse(r, {"itl_p95_ms": 1e6, "ttft_p95_ms": 1e6}, ("controle", "fonction"))
    assert report["repetition_reussie"], report["controles"]
    stopped = next(s for s in report["etapes"] if s["version"] == "fonction")
    # Les trois requêtes courtes passent, la quatrième atteint la position fautive.
    assert stopped["arret"] == ["sorties_differentes"] and stopped["indicateurs"]["conformes"] == 3
    text = json.dumps(report)
    assert str(tmp_path) not in text and "127.0.0.1" not in text
