"""T-042, partie qualité d'E6 (§9.8) : Prefill BF16, INT8 naïf et INT8 mixte sur le M1 signé.

py -m bench.t042_quality --essai
py -m bench.t042_quality

Les canaux FP16 sont choisis sur les suites de calibration seules, puis le profil est gelé avant la
lecture du contrôle. Aucun seuil de qualité n'est fixé pour M1 : le verdict reste « non évalué ».
"""
import argparse
import hashlib
import json
import math
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from bench.m1_common import deterministic_cuda, dump_compact
from p2pinfer.engine import Phase as EnginePhase
from p2pinfer.errors import ProtocolError
from p2pinfer.manifest import load_manifest
from p2pinfer.prefill_codec import MixedProfile, _size, decode_prefill, encode_prefill
from p2pinfer.protocol import Phase
from p2pinfer.qwen_m1 import QwenM1Engine

ROOT = Path(__file__).resolve().parents[1]
PARTITIONS = ROOT / "models" / "qwen-m1-signed"
TOKENIZER = Path("H:/LLM/models/Qwen/Qwen2.5-7B-Instruct/tokenizer.json")
REPORT = ROOT / "bench" / "results" / "t042_quality_rtx5090.json"
TRIAL_REPORT = Path(tempfile.gettempdir()) / "t042_quality_essai.json"

CUT, WIDTH, LAYERS = 14, 3584, 28
BUDGETS = (8, 32, 128)
NGRAM, STRIDE, BLOCK = 13, 16, 64
SID = "t042"
NATIVE, NAIVE, MIXED = MODES = ("bf16_natif", "int8_naif", "int8_mixte")

# Ces documents évoluent : le banc lit leur contenu à un commit fixe et vérifie son empreinte.
COMMIT = "d26bcea0453ad60e6fad0aa8ce61b29aa03752e7"
CORPUS = {
    "cahier-des-charges-v8.md": "ea446f89322026ee1c48f0fc568bb8d5e947f34424149ac9c9f612b0ec5fdc5c",
    "quotas.md": "d7c4d12a264f73985a27063fa84f3a8308b31f605ac2e5084948df359c64e662",
    "journal-frontiere.md": "def973023b75775055a4581415df14f4d0cccec40573cb9af223f2be7eb8f511",
    "plan-des-phases.md": "fc4c7537e929e740743c14a50375bde34597ab8bb048fdb52fd6b905c26ec00a",
    "protocole.md": "ba15447731e21a6f126ebd52830f330cec0e043a4984ac27d1d5fccbc8f253f5",
}
CALIBRATION, *CONTROL = CORPUS
TOKENIZER_SHA = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"

RULE = ("budget de plus faible KL moyenne sur la calibration, le plus petit en cas d'égalité ; "
        "canaux classés par maximum absolu décroissant puis par indice")
QUALITY = {"verdict": "non évalué", "thresholds": None,
           "reason": "aucun seuil de KL ni de perplexité n'est fixé pour le profil M1 (§9.8)"}
LIMITS = ["canaux FP16 absents du manifeste M1 signé, qui porte une liste vide : profil local de laboratoire",
          "un seul GPU pour les deux étages",
          "corpus étroit : documentation technique du projet",
          "profil valable pour cette révision, la coupure 14 et cette classe numérique seulement"]


@dataclass(frozen=True)
class Plan:
    calibration: int = 8  # suites
    per_document: int = 2
    positions: int = 512
    decode: int = 32


TRIAL = Plan(calibration=2, per_document=1, positions=64, decode=2)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_corpus(name):
    raw = subprocess.run(["git", "show", f"{COMMIT}:docs/{name}"], cwd=ROOT, capture_output=True, check=True).stdout
    if sha256(raw) != CORPUS[name]:
        raise ValueError(f"corpus {name} différent de l'empreinte épinglée")
    return raw.decode("utf-8")


def load_tokenizer(path):
    from tokenizers import Tokenizer
    raw = path.read_bytes()
    if sha256(raw) != TOKENIZER_SHA:
        raise ValueError("tokenizer différent du profil M1")
    return Tokenizer.from_str(raw.decode("utf-8"))


def encode_corpus(tokenizer, name):
    return tuple(tokenizer.encode(read_corpus(name), add_special_tokens=False).ids)


def ngrams(suite):
    return {suite[i:i + NGRAM] for i in range(len(suite) - NGRAM + 1)}


def select(ids, count, size, seen):
    """Une suite par tranche égale du document, décalée tant qu'elle partage un 13-gramme.

    ``seen`` contient les 13-grammes de toutes les suites déjà retenues et reçoit les nouveaux.
    """
    suites, starts, span = [], [], len(ids) // count
    for i in range(count):
        for start in range(i * span, (i + 1) * span - size + 1, STRIDE):
            suite = tuple(ids[start:start + size])
            grams = ngrams(suite)
            if seen.isdisjoint(grams):
                break
        else:
            raise ValueError("aucune suite sans 13-gramme commun")
        seen |= grams
        suites.append(suite)
        starts.append(start)
    return suites, starts


def build_suites(documents, plan):
    """Suites de calibration, suites de contrôle et leurs positions de départ."""
    seen, starts, control = set(), {}, []
    calibration, starts[CALIBRATION] = select(documents[CALIBRATION], plan.calibration, plan.positions + 1, seen)
    for name in CONTROL:
        suites, starts[name] = select(documents[name], plan.per_document, plan.positions + plan.decode + 1, seen)
        control += suites
    return calibration, control, starts


def open_engines(folder):
    """Les deux étages signés, sur le même GPU."""
    deterministic_cuda()
    if torch.cuda.mem_get_info()[0] < 20 << 30:
        raise RuntimeError("20 Gio de VRAM libres requis")
    manifest = load_manifest((folder / "manifest.json").read_bytes())
    keys = {k: bytes.fromhex(v) for k, v in json.loads((folder / "trusted-keys.json").read_bytes()).items()}
    engines = []
    for start, end in ((0, CUT), (CUT, LAYERS)):
        print(f"Chargement vérifié des couches [{start}, {end}).", flush=True)
        engines.append(QwenM1Engine(folder, start, end, manifest=manifest, trusted_keys=keys))
    return engines


def run_stage(engine, name, prefill, steps=()):
    """Prefill en un bloc puis Decode imposé. Renvoie les deux sorties complètes sur CPU."""
    n = len(prefill)
    engine.kv_reserve(SID, n + len(steps))
    try:
        (first,) = engine.forward(SID, {name: prefill}, 0, EnginePhase.PREFILL).values()
        rest = [next(iter(engine.forward(SID, {name: x[None]}, n + i, EnginePhase.DECODE).values()))
                for i, x in enumerate(steps)]
        return first, torch.cat(rest) if rest else first[:0]
    finally:
        engine.kv_release(SID)


def roundtrip(x, profile):
    if profile is None:
        return x
    wire = encode_prefill(x, profile, phase=Phase.PREFILL)
    return decode_prefill(wire, profile, rows=len(x), phase=Phase.PREFILL)


@torch.inference_mode()
def compare(ref, other, targets, device="cuda"):
    """Sommes FP64 par blocs : KL(natif || mode), pertes des deux modes et accord top-1."""
    kl = nll_ref = nll = 0.0
    top1 = 0
    for i in range(0, len(ref), BLOCK):
        p, q = (t[i:i + BLOCK].to(device).double().log_softmax(-1) for t in (ref, other))
        labels = targets[i:i + BLOCK, None].to(device)
        kl += (p.exp() * (p - q)).sum().item()
        nll_ref -= p.gather(1, labels).sum().item()
        nll -= q.gather(1, labels).sum().item()
        top1 += int((p.argmax(-1) == q.argmax(-1)).sum())
    return dict(positions=len(ref), kl=kl, nll_ref=nll_ref, nll=nll, top1=top1)


def summarize(rows):
    n = sum(r["positions"] for r in rows)
    ppl_ref, ppl = (math.exp(sum(r[k] for r in rows) / n) for k in ("nll_ref", "nll"))
    suites = [r["kl"] / r["positions"] for r in rows]
    return dict(positions=n, kl_mean=sum(r["kl"] for r in rows) / n, kl_worst_suite=max(suites), kl_by_suite=suites,
                perplexity_native=ppl_ref, perplexity=ppl, perplexity_abs_diff=abs(ppl - ppl_ref),
                top1_agreement=sum(r["top1"] for r in rows) / n)


def rank_channels(peaks):
    return peaks.argsort(descending=True, stable=True).tolist()


def choose(rows):
    """Applique RULE. Un budget refusé par l'encodeur n'est pas éligible ; ``None`` si tous le sont."""
    valid = [r for r in rows if "refused" not in r]
    return min(valid, key=lambda r: (r["kl_mean"], r["channels"]))["channels"] if valid else None


def calibrate(head, tail, suites):
    """Profil retenu et lignes des budgets.

    Un pic hors FP16 refuse tous les budgets, car son canal est classé premier : le profil vaut alors ``None``.
    """
    residuals = [run_stage(head, "token_ids", torch.tensor(s[:-1]))[0] for s in suites]
    ranked = rank_channels(torch.stack([x.float().abs().amax(0) for x in residuals]).amax(0))
    profiles = {n: MixedProfile(head.fingerprint, CUT, WIDTH, tuple(sorted(ranked[:n]))) for n in BUDGETS}
    sums, refused = {n: [] for n in BUDGETS}, {}
    for i, (suite, x) in enumerate(zip(suites, residuals)):
        targets = torch.tensor(suite[1:])
        ref = run_stage(tail, "residual_stream", x)[0]
        for n, profile in profiles.items():
            if n in refused:
                continue
            try:
                y = roundtrip(x, profile)
            except ProtocolError as exc:
                refused[n] = exc.code.value
                continue
            sums[n].append(compare(ref, run_stage(tail, "residual_stream", y)[0], targets))
        print(f"Calibration : suite {i + 1}/{len(suites)}.", flush=True)
    rows = []
    for n in BUDGETS:
        raw, packed = _size(profiles[n], len(residuals[0]))
        detail = {"refused": refused[n]} if n in refused else summarize(sums[n])
        rows.append(dict(channels=n, raw_bytes=raw, packed_bytes=packed, **detail))
    return profiles.get(choose(rows)), rows


def control_run(head, tail, suites, profile, plan, refusal=None):
    profiles = {NATIVE: None, NAIVE: MixedProfile(head.fingerprint, CUT, WIDTH, ()), MIXED: profile}
    n = plan.positions
    cells = {m: {"prefill": [], "decode": [], "first": 0} for m in MODES}
    # Sans profil, le mode mixte est refusé d'emblée ; le natif et le naïf restent mesurés.
    refused = {} if profile else {MIXED: {"refused": refusal, "during": "calibration"}}
    for i, suite in enumerate(suites):
        tokens = torch.tensor(suite)
        x, steps = run_stage(head, "token_ids", tokens[:n], tokens[n:-1])
        ref = None
        for mode in MODES:
            if mode in refused:
                continue
            try:
                y = roundtrip(x, profiles[mode])
            except ProtocolError as exc:  # publié tel quel, sans écrêtage ni suite écartée
                refused[mode] = {"refused": exc.code.value, "during": "contrôle", "suite": i}
                continue
            # Résidus Decode natifs : seul le KV aval porte l'erreur du codec.
            out = run_stage(tail, "residual_stream", y, steps)
            ref = ref or out
            cell = cells[mode]
            cell["prefill"].append(compare(ref[0], out[0], tokens[1:n + 1]))
            cell["decode"].append(compare(ref[1], out[1], tokens[n + 1:]))
            cell["first"] += int(ref[0][-1].argmax() == out[0][-1].argmax())
        print(f"Contrôle : suite {i + 1}/{len(suites)}.", flush=True)
    return {m: refused.get(m) or {"prefill": summarize(c["prefill"]), "decode": summarize(c["decode"]),
                                  "first_token_agreement": c["first"] / len(suites)} for m, c in cells.items()}


def profile_record(profile):
    return dict(manifest_sha256=profile.manifest_sha256, boundary=profile.boundary, width=profile.width,
                channels=list(profile.outliers), sha256=profile.digest().hex())


def load_profile(path, fingerprint, trial=False):
    """Relit le profil gelé. Refuse un mode mixte non encodable, un autre manifeste ou un condensat faux."""
    report = json.loads(path.read_text(encoding="utf-8"))
    data, mixed = report["profile"], report["modes"][MIXED]
    if data is None or "refused" in mixed:
        raise ValueError(f"mode INT8 mixte refusé par l'encodeur pendant la mesure de qualité : {mixed.get('refused')}")
    profile = MixedProfile(data["manifest_sha256"], data["boundary"], data["width"], tuple(data["channels"]))
    if (profile.digest().hex() != data["sha256"] or not profile.outliers
            or (profile.manifest_sha256, profile.boundary, profile.width) != (fingerprint, CUT, WIDTH)):
        raise ValueError("profil INT8 mixte incompatible avec le manifeste ou la frontière")
    if report["trial"] and not trial:
        raise ValueError("profil issu d'un essai : lancer d'abord la mesure de qualité complète")
    return profile


def build_report(*, trial, gpu, numeric_class, starts, counts, plan, budgets, profile, modes, measure_s):
    return {"task": "T-042", "experiment": "E6", "part": "qualité", "trial": trial,
            "model": "Qwen2.5-7B-Instruct", "gpu": gpu, "numeric_class": numeric_class,
            "corpus": {"commit": COMMIT, "sha256": CORPUS, "tokenizer_sha256": TOKENIZER_SHA, "starts": starts,
                       "calibration": CALIBRATION, "shared_13grams": 0},
            "suites": {"calibration": counts[0], "control": counts[1], "prefill_positions": plan.positions,
                       "decode_steps": plan.decode},
            "rule": RULE, "budgets": budgets, "profile": profile and profile_record(profile), "modes": modes,
            "quality": QUALITY, "limits": LIMITS, "measure_s": measure_s}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("partitions", type=Path, nargs="?", default=PARTITIONS)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--essai", action="store_true", help="suites très courtes, rapport hors du dépôt")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    plan = TRIAL if args.essai else Plan()
    dest = args.report or (TRIAL_REPORT if args.essai else REPORT)
    tokenizer = load_tokenizer(args.tokenizer)
    calibration, control, starts = build_suites({name: encode_corpus(tokenizer, name) for name in CORPUS}, plan)
    head, tail = open_engines(args.partitions)
    began = time.perf_counter()
    profile, budgets = calibrate(head, tail, calibration)
    if profile:
        print(f"Profil gelé avant le contrôle : {len(profile.outliers)} canaux, {profile.digest().hex()}.", flush=True)
    else:
        print(f"Aucun budget encodable ({budgets[0]['refused']}) : contrôle sans le mode mixte.", flush=True)
    modes = control_run(head, tail, control, profile, plan, budgets[0].get("refused"))
    report = build_report(trial=args.essai, gpu=torch.cuda.get_device_name(), numeric_class=head.numerical_class(),
                          starts=starts, counts=(len(calibration), len(control)), plan=plan, budgets=budgets,
                          profile=profile, modes=modes, measure_s=time.perf_counter() - began)
    dest.write_text(dump_compact(report, digits=9) + "\n", encoding="utf-8")
    for mode, row in modes.items():
        print(mode, row if "refused" in row else {k: row["prefill"][k] for k in (
            "kl_mean", "kl_worst_suite", "perplexity", "perplexity_abs_diff", "top1_agreement")}, flush=True)
    print("Qualité :", QUALITY["verdict"], "- rapport :", dest)


if __name__ == "__main__":
    main()
