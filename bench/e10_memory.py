"""T-040 — Précontrôle mémoire E10 sur manifeste déjà authentifié, sans exécution."""

import json

from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.launch_plan import build_plan, manifest_groups, parse_hosts
from p2pinfer.manifest import validate_manifest
from p2pinfer.memory import GIB, kv_bytes_per_token, partition_vram_required, usable_vram

CONTEXT = 4096
BENCH_GIB = {"S": 8, "M": 12, "L": 16}
KV_WIDTH = {"f16": 2, "bf16": 2, "f32": 4}


def require_same_profile(report: dict, run_profile: dict) -> None:
    """Vérifie les métadonnées JSON déclarées par le banc, sans attester l'exécution."""
    # L'égalité Python confond notamment True et 1 pour la concurrence.
    try:
        expected = json.dumps(report["profile"], sort_keys=True, allow_nan=False)
        actual = json.dumps(run_profile, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError, KeyError) as exc:
        raise AdmissionError(ErrorCode.E_MALFORMED, "profil E10 invalide") from exc
    if expected != actual:
        raise AdmissionError(ErrorCode.E_MANIFEST_MISMATCH, "profil d'exécution différent du calcul E10")


def evaluate_pair(manifest: dict, budgets: dict, *, kv_dtype: str,
                  concurrency: int = 1, margin: str = "0.1") -> dict:
    """Comparer le modèle entier et sa coupure sur les mêmes deux hôtes, en ordre fixe.

    Comme build_plan, attend un manifeste vérifié par verify_manifest en amont.
    Les poids sont supposés résidents dans leur format de stockage, sans offload.
    """
    validate_manifest(manifest)
    hosts = parse_hosts(budgets)
    if len(hosts) != 2:
        raise AdmissionError(ErrorCode.E_LIMIT, "E10 requiert deux hôtes distincts")
    if not isinstance(kv_dtype, str) or kv_dtype not in KV_WIDTH:
        raise AdmissionError(ErrorCode.E_UNSUPPORTED, "format KV E10 non pris en charge")

    groups, tied = manifest_groups(manifest)
    arch, memory = manifest["architecture"], manifest["memory"]
    stored = sum(g.size_bytes for g in groups)
    weights = memory["weights_bytes"]
    # Les en-têtes safetensors restent sur disque. Ne jamais les utiliser
    # pour prouver qu'un modèle ne peut pas tenir sur une seule carte.
    if weights > stored:
        raise AdmissionError(ErrorCode.E_MANIFEST_MISMATCH, "poids et partitions incohérents")
    for group in groups:
        start, end = group.layer_range
        expected = kv_bytes_per_token(end - start, arch["num_kv_heads"], arch["head_dim"],
                                      KV_WIDTH[kv_dtype])
        if group.kv_bytes_per_token != expected:
            raise AdmissionError(ErrorCode.E_MANIFEST_MISMATCH, "KV dense incohérent par plage")

    plan = build_plan(manifest, hosts, context=CONTEXT, concurrency=concurrency,
                      margin=margin, m2=True)
    formats = sorted({(t["dtype"], t["quantization"]["method"]) for t in manifest["tensors"]})
    profile = {k: plan[k] for k in ("model_id", "model_revision", "manifest_sha256",
                                    "context", "concurrency", "margin")}
    profile.update(kv_dtype=kv_dtype, offload="none",
                   weight_formats=[{"dtype": d, "method": q} for d, q in formats])
    single = []
    for h in hosts:
        # Une seule copie de l'embedding, même si la tête lui est liée.
        cost = partition_vram_required(weights, memory["kv_bytes_per_token"], CONTEXT,
                                       concurrency, buffers=memory["buffers_bytes"] + h.overhead_bytes,
                                       margin_frac=margin)
        usable = usable_vram(h.vram_total_bytes)
        single.append({
            "host_id": h.host_id, "total_vram_bytes": h.vram_total_bytes,
            "usable_bytes": usable, "quota_bytes": h.quota_bytes,
            "committed_bytes": h.committed_bytes, "budget_bytes": h.budget,
            "weights_bytes": weights, "kv_bytes": cost.kv,
            "buffers_bytes": memory["buffers_bytes"], "overhead_bytes": h.overhead_bytes,
            "margin_bytes": cost.margin, "required_bytes": cost.total,
            "fits_budget": cost.total <= h.budget,
            "shortfall_bytes": max(0, cost.total - usable),
        })
    # Un quota restrictif ou une occupation temporaire ne prouvent pas le besoin de deux GPU.
    impossible = all(row["shortfall_bytes"] > 0 for row in single)
    return {
        "profile": profile, "single_hosts": single, "single_impossible": impossible,
        "tied_copy_if_split_bytes": tied, "plan": plan, "stored_bytes": stored,
        "memory_candidate": impossible and plan["m2"]["valid"],
        "execution": "not_evaluated",
    }


def evaluate_sml(manifest: dict, *, kv_dtype: str, overhead_bytes: int,
                 concurrency: int = 1, margin: str = "0.1") -> dict:
    """Trois paires nominales, seul le total de VRAM varie. Aucune mesure matérielle."""
    reports = {}
    for name, gib in BENCH_GIB.items():
        budgets = {"hosts": [{"id": hid, "vram_total_bytes": gib * GIB,
                              "overhead_bytes": overhead_bytes} for hid in ("a", "b")]}
        reports[name] = evaluate_pair(manifest, budgets, kv_dtype=kv_dtype,
                                      concurrency=concurrency, margin=margin)
    return reports


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from p2pinfer.launch_plan import _read_bounded, _trusted_keys
    from p2pinfer.manifest import MAX_MANIFEST_BYTES, load_manifest, verify_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--trusted-key", action="append", required=True)
    parser.add_argument("--kv-dtype", choices=KV_WIDTH, required=True)
    parser.add_argument("--overhead-bytes", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    model = load_manifest(_read_bounded(args.manifest, MAX_MANIFEST_BYTES))
    verify_manifest(model, _trusted_keys(args.trusted_key, False))
    matrix = evaluate_sml(model, kv_dtype=args.kv_dtype, overhead_bytes=args.overhead_bytes)
    args.report.write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
