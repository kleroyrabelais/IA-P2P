"""T-063 : dossier des douze critères du MVP (§16.5), un verdict par critère et par profil.

py -m bench.t063_mvp --report bench/results/t063_mvp.json --markdown docs/recette-mvp.md

Le matériel est lu dans chaque rapport, jamais supposé. Une preuve absente, illisible ou issue d'un
autre matériel que celui du profil ne compte pas : le critère reste « non évalué » avec le motif.
Un critère ne réussit que si toutes ses exigences réussissent sur le même manifeste M1.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
MAX_REPORT = 8 << 20
PASS, FAIL, OPEN = "réussi", "échoué", "non évalué"
M1_MODEL = "Qwen2.5-7B-Instruct"


@dataclass(frozen=True)
class Profile:
    name: str
    model: str
    hosts: int
    network: str
    criteria: tuple[int, ...]


PROFILES = (
    Profile("profil 0 (une machine)", "M1", 1, "loopback", tuple(range(2, 12))),
    Profile("M1-LAN (deux machines)", "M1", 2, "lan", tuple(range(1, 12))),
    Profile("M2 (S, M ou L)", "M2", 2, "lan", (12,)),
)


@dataclass(frozen=True)
class Facts:
    """Ce qu'un rapport établit. ``None`` : le rapport ne le dit pas."""

    model: str | None
    hosts: int | None
    network: str | None
    passed: bool | None
    manifest: str | None = None
    numeric_class: str | None = None


@dataclass(frozen=True)
class Proof:
    """Rapport JSON lu par ``read`` ; ``hardware_free`` : exigence purement logicielle."""

    report: str
    read: Callable[[dict], Facts]


@dataclass(frozen=True)
class Tests:
    """Preuve logicielle rejouée au moment du verdict, valable pour tout profil."""

    files: tuple[str, ...]


@dataclass(frozen=True)
class Need:
    criterion: int
    key: str
    text: str
    proofs: tuple[Any, ...] = ()


def m1_loopback(check):
    """Rapport d'une seule machine : le modèle doit être identifié dans le rapport lui-même."""
    def read(r):
        model = "M1" if (r.get("model") == M1_MODEL or str(r.get("numeric_class", "")).startswith("qwen-m1-")) else None
        return Facts(model, 1 if r.get("gpu") else None, "loopback", check(r), r.get("manifest_sha256"),
                     r.get("numeric_class"))
    return read


def lan_cpu(check):
    return lambda r: Facts("dev" if "development model" in r.get("scope", "") else None, 2, "lan", check(r))


def simulated(check):
    return lambda r: Facts(r.get("profile"), 1, "simulated", check(r), r.get("manifest_sha256"),
                           r.get("numeric_class"))


def quotas(r):
    verdicts = [(s["resource"], s["verdict"]) for s in r["scenarios"]]
    failed = any(v not in ("pass", "reference") for _, v in verdicts)
    complete = {"cpu", "ram", "vram"} <= {resource for resource, v in verdicts if v == "pass"}
    return Facts("M1" if r.get("local_stop_m1") else None, 1, "loopback", False if failed else True if complete else None,
                 r.get("manifest_sha256"), r.get("numeric_class"))


def t044(*checks):
    return Proof("t044_http_m1_rtx5090.json", m1_loopback(lambda r: all(r["checks"][c] for c in checks)))


E2 = Proof("e2_worker_qwen_rtx5090.json", m1_loopback(lambda r: r["bit_exact"] and r["greedy_tokens_equal"]))
SIGNED = Proof("signed_qwen_cuda.json", m1_loopback(
    lambda r: r["signature_verified"] and r["launch"]["identical_to_monolithic"]))
LAN38 = Proof("t038_windows_lan_cpu.json", lan_cpu(
    lambda r: r["fingerprint_compared"] and r["principal"]["same_as_reference"]))

NEEDS = (
    Need(1, "lien", "Deux machines authentifiées reliées directement", (LAN38,)),
    Need(1, "refus", "Identité refusée avant tout contenu", (Tests(("tests/test_lan.py",)),)),
    Need(2, "partitions", "M1 chargé depuis des partitions signées, une révision et une classe", (SIGNED,)),
    Need(2, "tokenisation", "Vecteurs de tokenisation du manifeste conformes", (
        Proof("t044_http_m1_rtx5090.json", m1_loopback(
            lambda r: None if "tokenizer.kat_token_ids_sha256" in r.get("manifest_fields_not_checked", [])
            else r["checks"]["tokenization_matches_transformers"])),)),
    Need(3, "e2", "Sorties identiques au monolithe, Prefill et Decode", (E2,)),
    Need(4, "trames", "Taille, forme, dtype, séquence, session et version contrôlées avant allocation", (
        Tests(("tests/test_protocol.py", "tests/test_protocol_properties.py", "tests/test_worker_limits.py")),)),
    Need(5, "admission", "Budgets, baux et restitution après refus ou rupture", (
        Tests(("tests/test_admission.py", "tests/test_session_open.py", "tests/test_contiguous_plan.py",
               "tests/test_pipeline_local.py")),)),
    Need(5, "preparation", "Coordinateur arrêté pendant la préparation ; crédits vérifiés sur les liens restés ouverts"),
    Need(5, "liberation", "Nouvelle demande servie après rupture sur M1", (
        t044("served_after_disconnects", "served_after_interruption"),)),
    Need(6, "cpu_ram_vram", "Quotas CPU, RAM et VRAM vérifiés", (Proof("t046_quotas_windows11_rtx5090.json", quotas),)),
    Need(6, "trafic_temperature", "Quotas réseau et température vérifiés (T-065)"),
    Need(7, "latence", "TTFT, ITL p50/p95, débit et surcoût par saut", (
        Proof("e3_lan_cpu_windows_nodelay.json", lan_cpu(lambda r: r["summary"]["lan"]["relative_error"] <= 0.2)),)),
    Need(7, "simulateur", "E3 simulé : modèle à ± 20 % sur les 16 cas", (
        Proof("t068_e3_m1_netem.json", simulated(lambda r: r["verdict"] == PASS)),)),
    Need(7, "mise_en_service", "T_ready, file et T_head enregistrés", (
        # T-048 se déclare exploratoire et ne relève ni file ni tête : il ne conclut pas.
        Proof("t048_ready_rtx5090_win11.json", lambda r: Facts(
            "M1" if r["provenance"]["profile"] == "M1" else None, 1, "loopback", None)),)),
    Need(7, "volume_memoire", "Volume réseau et mémoire enregistrés"),
    Need(8, "reprise", "Perte d'un pair : reprise au bon index, sans doublon", (
        Proof("e7_signed_worker_rtx5090.json", m1_loopback(
            lambda r: r["worker_stopped"] and r["same_as_reference"] and r["contiguous_indices"])),)),
    Need(8, "tardive", "Réponse tardive ou dupliquée rejetée", (
        Tests(("tests/test_session.py", "tests/test_pipeline_local.py")),)),
    Need(9, "refus", "Signature, empreinte ou gabarit invalide rejeté avant chargement", (
        Tests(("tests/test_manifest.py", "tests/test_qwen_signed.py", "tests/test_qwen_chat.py")),)),
    Need(10, "isolation", "Worker sans réseau direct ni fichiers hors cache (T-064)"),
    Need(10, "rpc", "Moteur RPC expérimental non exposé"),
    Need(10, "kv", "KV libéré entre sessions", (t044("disconnect_releases_both_stages"),)),
    Need(11, "http", "Deux routes authentifiées, SSE, erreurs et annulation", (
        t044("models", "missing_or_wrong_key_refused", "json_and_sse_match_reference",
             "disconnect_releases_both_stages", "peer_loss_ends_stream_with_error", "peer_loss_before_headers"),)),
    Need(12, "m2", "M2 exécuté à 4 096 tokens, aucun hôte seul suffisant, pics mesurés (T-040)"),
)
# Un rapport de simulateur ne remplace ni la boucle locale ni le LAN, sauf pour l'exigence qui le demande.
SIMULATED_NEEDS = {(7, "simulateur")}
LAN_SCOPE = "two physical hosts"


def revision(report):
    """Commit déclaré par le rapport : un rapport ancien reste lisible, mais son âge est affiché."""
    commit = report.get("git_commit")
    return commit[:12] if isinstance(commit, str) and commit else "inconnue"


def read_report(path):
    data = path.read_bytes()
    if len(data) > MAX_REPORT:
        raise ValueError("rapport trop volumineux")
    value = json.loads(data.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("objet JSON attendu")
    return value, hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()  # octets versionnés par git


def declared(report):
    """Bloc ``mvp`` des rapports futurs, confronté au reste du rapport.

    {"profile": nom, "model": "M1"|"M2", "network": "lan"|"loopback", "hosts": [{"id", "gpu"}, …],
     "requirements": {"11.http": true, …}}

    Un rapport LAN doit porter ``scope`` égal à ``LAN_SCOPE`` : une portée inconnue est refusée.
    """
    block = report.get("mvp")
    if block is None:
        return {}
    hosts = block["hosts"]
    ids, gpus = [h["id"] for h in hosts], [h["gpu"] for h in hosts]
    if not ids or len(set(ids)) != len(ids) or not all(isinstance(x, str) and x for x in ids + gpus):
        raise ValueError("bloc mvp : hôtes distincts et GPU requis")
    if block["model"] not in ("M1", "M2") or block["network"] not in ("lan", "loopback"):
        raise ValueError("bloc mvp : modèle ou réseau inconnu")
    if "gpu" in report and report["gpu"] not in gpus:
        raise ValueError("bloc mvp : GPU absent du reste du rapport")
    if block["network"] == "lan" and report.get("scope") != LAN_SCOPE:
        raise ValueError("bloc mvp : LAN annoncé sans la portée « deux hôtes physiques »")
    m1 = block["model"] == "M1"
    if (report.get("profile", block["model"]) != block["model"]
            or ("model" in report and (report["model"] == M1_MODEL) != m1)
            or ("numeric_class" in report and str(report["numeric_class"]).startswith("qwen-m1-") != m1)):
        raise ValueError("bloc mvp : modèle contredit par le rapport")
    if block["network"] == "lan" and len(hosts) < 2:
        raise ValueError("bloc mvp : LAN annoncé avec un seul hôte")
    known = {f"{n.criterion}.{n.key}" for n in NEEDS}
    if not set(block["requirements"]) <= known or not all(type(v) is bool for v in block["requirements"].values()):
        raise ValueError("bloc mvp : exigence inconnue ou verdict non booléen")
    failed = report.get("verdict", "pass") not in ("pass", PASS) or not all(
        v is True for v in report.get("checks", {}).values())
    if failed and all(block["requirements"].values()):
        raise ValueError("bloc mvp : tout réussi, alors que le rapport contient un échec")
    return {key: Facts(block["model"], len(hosts), block["network"], ok, report.get("manifest_sha256"),
                       report.get("numeric_class"))
            for key, ok in block["requirements"].items()}


def mismatch(need, facts, profile):
    """Motif de refus d'un matériel inadapté, ou ``None``."""
    expected = "simulated" if (need.criterion, need.key) in SIMULATED_NEEDS else profile.network
    if facts.model != profile.model:
        return f"modèle {facts.model or 'non déclaré'}, {profile.model} attendu"
    if facts.network != expected:
        return f"réseau {facts.network or 'non déclaré'}, {expected} attendu"
    if expected != "simulated" and (facts.hosts or 0) < profile.hosts:
        return f"{facts.hosts or 'nombre non déclaré'} hôte(s), {profile.hosts} attendu(s)"
    return None


def run_tests(files):
    """Rejoue des fichiers de tests. Un test ignoré est signalé, un lot vide ne prouve rien."""
    with tempfile.TemporaryDirectory(prefix="p2pinfer-mvp-") as temp:
        xml = Path(temp) / "junit.xml"
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}", *files],
                       cwd=ROOT, capture_output=True, check=False)
        if not xml.exists():
            return None, "pytest n'a produit aucun résultat"
        suite = ET.parse(xml).getroot().find("testsuite")
    total, bad, skipped = (int(suite.get(k)) for k in ("tests", "failures", "skipped"))
    bad += int(suite.get("errors"))
    detail = f"{total - bad - skipped} tests réussis, {bad} en échec, {skipped} ignorés"
    return (None if total == skipped else bad == 0), detail


def candidates(need, results, tester):
    """Preuves disponibles : (source, faits ou None, motif d'illisibilité)."""
    for proof in need.proofs:
        if isinstance(proof, Tests):
            ok, detail = tester(proof.files)
            yield {"source": " ".join(proof.files), "detail": detail}, ok, None
            continue
        path = results / proof.report
        if not path.exists():
            yield {"source": proof.report}, None, "rapport absent"
            continue
        try:
            report, digest = read_report(path)
            facts = proof.read(report)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            yield {"source": proof.report}, None, f"rapport illisible ({type(exc).__name__})"
            continue
        yield {"source": proof.report, "sha256": digest, "revision": revision(report)}, facts, None


def assess(need, profile, results, extra, tester):
    """(verdict, preuves acceptées, motifs de refus, couples manifeste et classe numérique)."""
    accepted, refused, manifests, outcomes = [], [], set(), []
    found = list(candidates(need, results, tester))
    key = f"{need.criterion}.{need.key}"
    found += [(origin, facts[key], None) for origin, facts in extra if key in facts]
    for origin, value, problem in found:
        if isinstance(value, Facts):
            problem = mismatch(need, value, profile)
            ok = value.passed
            if problem is None and value.passed is None:
                problem = "le rapport ne conclut pas sur cette exigence"
        else:
            ok = value
            if problem is None and ok is None:
                problem = "aucun test exécuté"
        if problem is not None:
            refused.append(f"{origin['source']} : {problem}")
            continue
        accepted.append({**origin, "passed": ok})
        outcomes.append(ok)
        if isinstance(value, Facts):
            manifests.add((value.manifest, value.numeric_class))  # None : non déclaré, signalé au niveau du profil
    if not found:
        refused.append("aucune preuve enregistrée")
    verdict = OPEN if not outcomes else PASS if all(outcomes) else FAIL
    return verdict, accepted, refused, manifests


def declared_reports(results):
    extra, broken = [], []
    for path in sorted(results.glob("*.json")):
        try:
            report, digest = read_report(path)
            facts = declared(report)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            broken.append(f"{path.name} : {exc}" if isinstance(exc, ValueError) else f"{path.name} : bloc mvp incomplet")
            continue
        if facts:
            extra.append(({"source": path.name, "sha256": digest, "revision": revision(report)}, facts))
    return extra, broken


def build(results=RESULTS, tester=run_tests):
    cache = {}

    def once(files):
        if files not in cache:
            cache[files] = tester(files)
        return cache[files]

    extra, broken = declared_reports(results)
    out = {"task": "T-063", "cdc": "v9 §16.5", "refused_reports": broken, "profiles": []}
    for profile in PROFILES:
        rows, manifests = [], set()
        for number in profile.criteria:
            needs = []
            for need in (n for n in NEEDS if n.criterion == number):
                verdict, accepted, refused, found = assess(need, profile, results, extra, once)
                manifests |= found
                needs.append({"requirement": f"{number}.{need.key}", "text": need.text, "verdict": verdict,
                              "accepted": accepted, "refused": refused})
            states = {n["verdict"] for n in needs}
            rows.append({"criterion": number, "verdict": FAIL if FAIL in states else OPEN if OPEN in states else PASS,
                         "requirements": needs})
        states = {r["verdict"] for r in rows}
        verdict = FAIL if FAIL in states else OPEN if OPEN in states else PASS
        hashes, classes = {m for m, _ in manifests}, {c for _, c in manifests}
        same = len(manifests) <= 1 and None not in hashes | classes
        out["profiles"].append({"profile": profile.name, "model": profile.model, "hosts": profile.hosts,
                                "network": profile.network, "criteria": rows, "manifests": sorted(m for m in hashes if m),
                                "numeric_classes": sorted(c for c in classes if c),
                                "undeclared_manifest_or_class": None in hashes | classes,
                                "single_configuration": same, "verdict": verdict if same or verdict == FAIL else OPEN})
    lan, m2 = out["profiles"][1], out["profiles"][2]
    both = {lan["verdict"], m2["verdict"]}
    out["mvp_verdict"] = PASS if both == {PASS} else FAIL if FAIL in both else OPEN
    return out


def markdown(dossier):
    lines = ["# Dossier de recette du MVP (T-063)", "",
             "Fichier produit par `py -m bench.t063_mvp`. Ne pas modifier à la main. Les critères sont ceux du "
             "[§16.5](cahier-des-charges-v9.md). Une preuve obtenue sur un autre matériel que celui du profil ne compte pas. "
             "« Révision inconnue » : le rapport ne dit pas quel code il a mesuré, à rejouer avant la recette finale.",
             "", f"**Verdict du MVP : {dossier['mvp_verdict']}.** Il exige les profils M1-LAN et M2.", ""]
    for p in dossier["profiles"]:
        done = sum(r["verdict"] == PASS for r in p["criteria"])
        lines += [f"## {p['profile']}", "", f"Verdict : {p['verdict']}, {done} critère(s) réussi(s) sur {len(p['criteria'])}."
                  + ("" if p["single_configuration"] else " Les preuves ne portent pas toutes sur le même manifeste signé et la "
                     "même classe numérique, "
                     "ou l'une d'elles ne le déclare pas : le profil ne peut pas réussir en l'état."), "",
                  "| Exigence | Verdict | Preuve retenue | Preuve refusée ou manquante |", "| --- | --- | --- | --- |"]
        for row in p["criteria"]:
            for n in row["requirements"]:
                kept = "<br>".join(a["source"].replace("tests/", "") + (f" ({a['detail']})" if "detail" in a else f" (révision {a['revision']})")
                                   for a in n["accepted"]) or "—"
                why = "<br>".join(n["refused"]).replace("tests/", "") or "—"
                lines.append(f"| {n['requirement']} {n['text']} | {n['verdict']} | {kept} | {why} |")
        lines.append("")
    if dossier["refused_reports"]:
        lines += ["## Rapports refusés", "", *(f"- {x}" for x in dossier["refused_reports"]), ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    dossier = build()
    args.report.write_text(json.dumps(dossier, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(markdown(dossier), encoding="utf-8")
    print("MVP :", dossier["mvp_verdict"])
    for p in dossier["profiles"]:
        print(p["profile"], ":", p["verdict"], {r["criterion"]: r["verdict"] for r in p["criteria"]})


if __name__ == "__main__":
    main()
