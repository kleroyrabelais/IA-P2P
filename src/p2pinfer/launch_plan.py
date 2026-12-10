"""Plan de lancement : manifeste vérifié + budgets par hôte -> coupure contiguë ``[start, end)``.

CDC v9 §1.6 (règle M2), §10.1 (budget local par hôte), plan des phases, phase 1 étape 2.

Chaîne : on lit un manifeste **non fiable** (signature, schéma, validité vérifiés avant tout
calcul), un fichier de budgets **non fiable** (taille, types et bornes vérifiés), puis on
appelle :func:`p2pinfer.memory.contiguous_plan` (et :func:`~p2pinfer.memory.m2_plan_verdict`
avec ``--m2``). Les groupes indivisibles sont les partitions du manifeste, dans l'ordre de la
chaîne (embedding, couches, tête) : une coupure tombe donc toujours sur une frontière de
partition. Chaque groupe pèse ``size_bytes + kv_bytes_per_token × contexte × concurrence``.
Chaque hôte utilisé paie les tampons du manifeste (``memory.buffers_bytes``) et ses frais
fixes déclarés. La copie des poids liés (tête qui dépend de l'embedding) est imputée au
dernier hôte s'il ne porte pas l'embedding. ``memory.margin_bytes`` n'est pas ajouté : la
marge relative (≥ 10 %, §10.1) la remplace, pour ne pas compter deux marges.

``--launch`` démarre les workers sur loopback selon le plan (modèle de développement à graine
uniquement : le chargement de partitions réelles par le worker n'existe pas encore), génère
quelques tokens et compare à la génération monolithique. Il n'invente aucune coupure : un plan
qu'un worker ne sait pas porter (hôte sans couche) est refusé avec son motif.

Exemple ::

    py -m p2pinfer.launch_plan --manifest m.json --budgets hosts.json --trusted-key ID=HEX --m2

Codes de sortie : 0 plan faisable (et verdict M2 valide avec ``--m2``), 1 plan infaisable ou
verdict M2 invalide ou sortie différente de la référence, 2 entrée refusée (code ``E_*``).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from p2pinfer.errors import AdmissionError, ErrorCode, ManifestError, P2PError
from p2pinfer.manifest import load_manifest, manifest_fingerprint, verify_manifest
from p2pinfer.memory import (MAX_BYTES, MAX_CONCURRENCY, MAX_HOSTS, MIN_MARGIN, ContiguousPlan,
                             contiguous_plan, host_budget, kv_bytes, m2_plan_verdict)

MAX_BUDGETS_BYTES = 1 << 20      # fichier de budgets : 1 Mio
MAX_HOST_ID_LEN = 64
MAX_PROMPT_TOKENS = 256
MAX_CHECK_TOKENS = 256
PLAN_SCHEMA_VERSION = 1


def _malformed(msg: str) -> AdmissionError:
    return AdmissionError(ErrorCode.E_MALFORMED, msg)


def _u64(name: str, value: object, *, optional: bool = False) -> Optional[int]:
    if value is None and optional:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise _malformed(f"{name} doit être un entier")
    if not 0 <= value <= MAX_BYTES:
        raise AdmissionError(ErrorCode.E_LIMIT, f"{name} hors de [0, {MAX_BYTES}]")
    return value


# --------------------------------------------------------------------------- budgets par hôte


@dataclass(frozen=True)
class HostSpec:
    """Hôte de la chaîne, dans l'ordre donné par le fichier de budgets."""

    host_id: str
    vram_total_bytes: int
    quota_bytes: Optional[int]
    committed_bytes: int
    overhead_bytes: int

    @property
    def budget(self) -> int:
        return host_budget(self.vram_total_bytes, self.quota_bytes, self.committed_bytes)


_HOST_KEYS = {"id", "vram_total_bytes", "inventory", "gpu_index", "quota_bytes", "committed_bytes",
              "overhead_bytes"}


def _vram_from_inventory(host_id: str, inv: object, gpu_index: object) -> int:
    """VRAM totale d'un GPU lue dans la sortie JSON de l'agent hôte (``agent/``, schéma 1)."""
    if not isinstance(inv, dict) or inv.get("schema_version") != 1:
        raise _malformed(f"hôte {host_id!r} : inventaire d'agent absent ou de version inconnue")
    gpu = inv.get("gpu")
    if not isinstance(gpu, dict) or gpu.get("status") != "ok" or not isinstance(gpu.get("devices"), list):
        raise AdmissionError(ErrorCode.E_NO_CAPACITY,
                             f"hôte {host_id!r} : inventaire GPU indisponible, aucun budget déduit")
    if not isinstance(gpu_index, int) or isinstance(gpu_index, bool):
        raise _malformed(f"hôte {host_id!r} : gpu_index doit être un entier")
    for dev in gpu["devices"]:
        if isinstance(dev, dict) and dev.get("index") == gpu_index and not isinstance(dev.get("index"), bool):
            if dev.get("status") != "detected" or dev.get("vram_total_bytes") is None:
                raise AdmissionError(ErrorCode.E_NO_CAPACITY,
                                     f"hôte {host_id!r} : VRAM du GPU {gpu_index} inconnue")
            return _u64(f"hôte {host_id!r} : vram_total_bytes", dev["vram_total_bytes"])
    raise _malformed(f"hôte {host_id!r} : GPU {gpu_index} absent de l'inventaire")


def parse_hosts(doc: object) -> list[HostSpec]:
    """Valide le document de budgets ``{"hosts": [...]}`` (non fiable) et rend la chaîne d'hôtes.

    Chaque hôte donne soit ``vram_total_bytes``, soit ``inventory`` (sortie de l'agent) et
    ``gpu_index`` (0 par défaut). ``quota_bytes``, ``committed_bytes`` et ``overhead_bytes`` sont
    optionnels. Toute clé inconnue est refusée : une faute de frappe ne doit pas être ignorée.
    """
    if not isinstance(doc, dict) or set(doc) != {"hosts"}:
        raise _malformed('le fichier de budgets doit être un objet {"hosts": [...]}')
    hosts = doc["hosts"]
    if not isinstance(hosts, list):
        raise _malformed("hosts doit être une liste")
    if not 1 <= len(hosts) <= MAX_HOSTS:
        raise AdmissionError(ErrorCode.E_LIMIT, f"nombre d'hôtes hors de [1, {MAX_HOSTS}]")
    out: list[HostSpec] = []
    seen: set[str] = set()
    for i, h in enumerate(hosts):
        if not isinstance(h, dict):
            raise _malformed(f"hosts[{i}] doit être un objet")
        unknown = set(h) - _HOST_KEYS
        if unknown:
            raise _malformed(f"hosts[{i}] : clé(s) inconnue(s) {sorted(unknown)}")
        hid = h.get("id")
        if not isinstance(hid, str) or not 1 <= len(hid) <= MAX_HOST_ID_LEN or not hid.isprintable():
            raise _malformed(f"hosts[{i}].id doit être une chaîne imprimable de 1 à {MAX_HOST_ID_LEN} caractères")
        if hid in seen:
            raise _malformed(f"identifiant d'hôte dupliqué : {hid!r}")
        seen.add(hid)
        has_vram, has_inv = "vram_total_bytes" in h, "inventory" in h
        if has_vram == has_inv:
            raise _malformed(f"hôte {hid!r} : donner soit vram_total_bytes, soit inventory")
        if "gpu_index" in h and not has_inv:
            raise _malformed(f"hôte {hid!r} : gpu_index n'a de sens qu'avec inventory")
        vram = (_u64(f"hôte {hid!r} : vram_total_bytes", h["vram_total_bytes"]) if has_vram
                else _vram_from_inventory(hid, h["inventory"], h.get("gpu_index", 0)))
        out.append(HostSpec(
            hid, vram,
            _u64(f"hôte {hid!r} : quota_bytes", h.get("quota_bytes"), optional=True),
            _u64(f"hôte {hid!r} : committed_bytes", h.get("committed_bytes", 0)),
            _u64(f"hôte {hid!r} : overhead_bytes", h.get("overhead_bytes", 0)),
        ))
    return out


# --------------------------------------------------------------------------- groupes du manifeste


@dataclass(frozen=True)
class Group:
    """Partition indivisible du manifeste, dans l'ordre de la chaîne."""

    partition_id: str
    role: str
    layer_range: Optional[tuple[int, int]]
    size_bytes: int
    kv_bytes_per_token: int


def manifest_groups(manifest: Mapping[str, Any]) -> tuple[list[Group], int]:
    """Groupes ordonnés (embedding, couches par ``layer_range``, tête) et copie des poids liés.

    Le manifeste doit avoir été validé (:func:`verify_manifest`) : pavage des couches,
    unicité des rôles et dépendances acycliques sont alors déjà garantis.
    """
    parts = manifest["partitions"]
    emb = [p for p in parts if p["role"] == "embedding"]
    head = [p for p in parts if p["role"] == "output_head"]
    layers = sorted((p for p in parts if p["role"] == "layers"), key=lambda p: p["layer_range"][0])
    if len(emb) > 1 or len(head) > 1 or not layers:
        raise ManifestError(ErrorCode.E_MALFORMED, "manifeste : au plus un embedding, une tête, et des couches")
    groups = [Group(p["partition_id"], p["role"],
                    tuple(p["layer_range"]) if p["role"] == "layers" else None,  # type: ignore[arg-type]
                    p["size_bytes"], p["kv_bytes_per_token"])
              for p in emb + layers + head]
    tied = 0
    if emb and head and emb[0]["partition_id"] in head[0].get("depends_on", []):
        tied = emb[0]["size_bytes"]
    return groups, tied


# --------------------------------------------------------------------------- plan


def _margin(value: object) -> Fraction:
    try:
        m = Fraction(str(value)) if not isinstance(value, Fraction) else value
    except (ValueError, ZeroDivisionError):
        raise _malformed("marge illisible") from None
    return m  # bornes vérifiées par p2pinfer.memory (≥ 10 %, ≤ 100 %)


def build_plan(manifest: Mapping[str, Any], hosts: Sequence[HostSpec], *, context: int,
               concurrency: int = 1, margin: object = MIN_MARGIN, m2: bool = False) -> dict:
    """Calcule le plan JSON (déterministe) d'un manifeste déjà vérifié sur une chaîne d'hôtes."""
    arch = manifest["architecture"]
    if not isinstance(context, int) or isinstance(context, bool) or not 1 <= context <= arch["max_context"]:
        raise AdmissionError(ErrorCode.E_LIMIT,
                             f"contexte hors de [1, {arch['max_context']}] (max_context du manifeste)")
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or not 1 <= concurrency <= MAX_CONCURRENCY:
        raise AdmissionError(ErrorCode.E_LIMIT, f"concurrence hors de [1, {MAX_CONCURRENCY}]")
    m = _margin(margin)
    groups, tied = manifest_groups(manifest)
    gbytes = [g.size_bytes + kv_bytes(g.kv_bytes_per_token, context, concurrency) for g in groups]
    buffers = manifest["memory"]["buffers_bytes"]
    budgets = [h.budget for h in hosts]
    overhead = [_u64("frais fixes", buffers + h.overhead_bytes) for h in hosts]
    kw = dict(host_overhead=overhead, tied_copy_bytes=tied, margin=m)
    verdict = m2_plan_verdict(gbytes, budgets, **kw) if m2 else None
    plan: ContiguousPlan = verdict.plan if verdict is not None else contiguous_plan(gbytes, budgets, **kw)

    n_layers = arch["layers"]
    slices = []
    for s in plan.slices:
        gs = groups[s.start:s.end]
        lr = [g.layer_range for g in gs if g.layer_range is not None]
        if lr:
            layer_range = [lr[0][0], lr[-1][1]]
        else:  # hôte sans couche : position dans la chaîne (avant la couche 0 ou après la dernière)
            pos = 0 if gs[0].role == "embedding" else n_layers
            layer_range = [pos, pos]
        slices.append({
            "host_id": hosts[s.host].host_id,
            "partitions": [g.partition_id for g in gs],
            "layer_range": layer_range,
            "has_embedding": any(g.role == "embedding" for g in gs),
            "has_head": any(g.role == "output_head" for g in gs),
            "tied_copy": tied > 0 and s.start > 0 and s.end == len(groups),
            "subtotal_bytes": s.subtotal,
            "margin_bytes": s.margin,
            "total_bytes": s.total,
            "budget_bytes": s.budget,
        })
    out: dict[str, Any] = {
        "plan_schema_version": PLAN_SCHEMA_VERSION,
        "model_id": manifest["model_id"],
        "model_revision": manifest["model_revision"],
        "manifest_sha256": manifest_fingerprint(manifest),
        "context": context,
        "concurrency": concurrency,
        "margin": str(m),
        "hosts": [{"host_id": h.host_id, "budget_bytes": b} for h, b in zip(hosts, budgets)],
        "feasible": plan.feasible,
        "slices": slices,
        "reasons": list(plan.reasons),
    }
    if verdict is not None:
        out["m2"] = {"valid": verdict.valid,
                     "single_hosts": [hosts[i].host_id for i in verdict.single_hosts],
                     "reasons": list(verdict.reasons)}
    return out


# --------------------------------------------------------------------------- lancement loopback


def launch_ranges(plan: Mapping[str, Any]) -> list[tuple[int, int]]:
    """Plages ``[start, end)`` des workers à lancer, dans l'ordre de la chaîne.

    Un worker du cœur de référence porte l'embedding si et seulement si ``start == 0`` et la
    tête si et seulement si ``end == L`` : un hôte sans couche ne peut pas être lancé tel quel.
    """
    if not plan["feasible"]:
        raise AdmissionError(ErrorCode.E_NO_CAPACITY, "plan infaisable : aucun worker lancé")
    ranges = []
    for s in plan["slices"]:
        start, end = s["layer_range"]
        if start == end:
            raise AdmissionError(ErrorCode.E_UNSUPPORTED,
                                 f"hôte {s['host_id']!r} sans couche (partitions {s['partitions']}) : "
                                 "un worker de référence ne porte pas l'embedding ou la tête seuls")
        ranges.append((start, end))
    return ranges


def run_loopback(plan: Mapping[str, Any], manifest: Mapping[str, Any], seed: int,
                 prompt: Sequence[int], tokens: int) -> dict:
    """Lance la chaîne de workers du plan sur 127.0.0.1, génère et compare au monolithe."""
    from p2pinfer.devmodel import dev_fingerprint
    from p2pinfer.model import ModelConfig
    from p2pinfer.pipeline_client import PipelineClient, PipelineConfig, reference_generate
    from p2pinfer.sampling import SamplingParams
    from p2pinfer.worker import launch_worker

    cfg = ModelConfig(n_layers=manifest["architecture"]["layers"])
    if manifest_fingerprint(manifest) != dev_fingerprint(cfg, seed):
        raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH,
                            "--launch : le manifeste n'est pas celui du modèle de développement à cette graine")
    ranges = launch_ranges(plan)
    params = SamplingParams(temperature=0.0, seed=1)
    sid = bytes(range(16))
    workers: list = []
    try:
        nxt = None
        for start, end in reversed(ranges):
            w = launch_worker(seed, start, end, n_layers=cfg.n_layers, next_hop=nxt)
            workers.append(w)
            nxt = (w.host, w.port)
        with PipelineClient(PipelineConfig.for_local_model(cfg, seed, workers[-1].port)) as client:
            res = client.generate(list(prompt), tokens, params, session_id=sid)
        ref = reference_generate(cfg, seed, list(prompt), tokens, params, sid)
        return {"stages": [{"host_id": s["host_id"], "layer_range": list(r)}
                           for s, r in zip(plan["slices"], ranges)],
                "generated_tokens": len(res.tokens),
                "identical_to_monolithic": res.tokens == ref}
    finally:
        for w in workers:
            w.stop()


# --------------------------------------------------------------------------- CLI


def _read_bounded(path: str, limit: int) -> bytes:
    with open(path, "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise AdmissionError(ErrorCode.E_LIMIT, f"{Path(path).name} dépasse {limit} octets")
    return data


def _trusted_keys(specs: Sequence[str], dev_key: bool) -> dict[str, bytes]:
    keys: dict[str, bytes] = {}
    for spec in specs:
        kid, sep, hexkey = spec.partition("=")
        try:
            raw = bytes.fromhex(hexkey)
        except ValueError:
            raw = b""
        if not sep or not kid or len(raw) != 32:
            raise _malformed("--trusted-key attend ID=CLÉ_PUBLIQUE_ED25519_HEX (32 octets)")
        keys[kid] = raw
    if dev_key:
        from p2pinfer.devmodel import dev_trusted_keys
        keys.update(dev_trusted_keys())
    if not keys:
        raise AdmissionError(ErrorCode.E_UNTRUSTED, "aucune clé de confiance : --trusted-key ou --dev-key")
    return keys


def _prompt(text: str) -> list[int]:
    try:
        ids = [int(t) for t in text.split(",") if t.strip()]
    except ValueError:
        raise _malformed("--prompt : ids de tokens entiers séparés par des virgules") from None
    if not 1 <= len(ids) <= MAX_PROMPT_TOKENS:
        raise AdmissionError(ErrorCode.E_LIMIT, f"--prompt : 1 à {MAX_PROMPT_TOKENS} tokens")
    return ids


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="launch-plan", description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True, help="manifeste signé (JSON)")
    ap.add_argument("--budgets", required=True, help='budgets par hôte : {"hosts": [...]} dans l\'ordre de la chaîne')
    ap.add_argument("--trusted-key", action="append", default=[], metavar="ID=HEX",
                    help="clé publique Ed25519 de confiance (répétable)")
    ap.add_argument("--dev-key", action="store_true", help="faire confiance à la clé de développement")
    ap.add_argument("--context", type=int, default=4096, help="contexte de recette (défaut 4096, §1.5)")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--margin", default=str(MIN_MARGIN), help="marge relative par hôte, ≥ 1/10 (§10.1)")
    ap.add_argument("--m2", action="store_true", help="verdict M2 v9 (§1.6) : aucun hôte seul suffisant")
    ap.add_argument("--output", help="écrire le plan JSON dans ce fichier (sinon sortie standard)")
    ap.add_argument("--launch", action="store_true", help="lancer la chaîne sur loopback (modèle de dev)")
    ap.add_argument("--seed", type=int, help="graine des poids du modèle de dev (requise par --launch)")
    ap.add_argument("--prompt", default="1,2,3,4,5")
    ap.add_argument("--tokens", type=int, default=8)
    a = ap.parse_args(argv)
    if a.launch and a.seed is None:
        ap.error("--launch exige --seed")
    if not 1 <= a.tokens <= MAX_CHECK_TOKENS:
        ap.error(f"--tokens hors de [1, {MAX_CHECK_TOKENS}]")
    try:
        keys = _trusted_keys(a.trusted_key, a.dev_key)
        manifest = load_manifest(_read_bounded(a.manifest, 1 << 24))
        verify_manifest(manifest, keys)
        try:
            doc = json.loads(_read_bounded(a.budgets, MAX_BUDGETS_BYTES))
        except (ValueError, UnicodeDecodeError):
            raise _malformed("fichier de budgets : JSON illisible") from None
        hosts = parse_hosts(doc)
        plan = build_plan(manifest, hosts, context=a.context, concurrency=a.concurrency,
                          margin=a.margin, m2=a.m2)
        ok = plan["feasible"] and (not a.m2 or plan["m2"]["valid"])
        if a.launch:
            if not ok:
                raise AdmissionError(ErrorCode.E_NO_CAPACITY, "plan refusé : aucun worker lancé")
            plan["launch"] = run_loopback(plan, manifest, a.seed, _prompt(a.prompt), a.tokens)
            ok = plan["launch"]["identical_to_monolithic"]
    except OSError as e:
        print(json.dumps({"error": ErrorCode.E_MALFORMED.value, "message": f"lecture impossible : {e.strerror}"}),
              file=sys.stderr)
        return 2
    except P2PError as e:
        print(json.dumps({"error": e.code.value, "message": str(e)}, ensure_ascii=False), file=sys.stderr)
        return 2
    text = json.dumps(plan, indent=2, ensure_ascii=False)
    if a.output:
        Path(a.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
