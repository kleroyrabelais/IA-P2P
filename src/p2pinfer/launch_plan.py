"""Plan de lancement : manifeste vérifié + budgets par hôte -> coupure contiguë ``[start, end)``.

CDC v9 §1.6 (règle M2), §10.1 (budget local par hôte), plan des phases, phase 1 étape 2.

Chaîne : on lit un manifeste **non fiable** (signature, schéma, validité vérifiés avant tout
calcul), un fichier de budgets **non fiable** (taille, types et bornes vérifiés), puis on
appelle :func:`p2pinfer.memory.contiguous_plan` (et :func:`~p2pinfer.memory.m2_plan_verdict`
avec ``--m2``). Les groupes indivisibles sont les partitions de couches du manifeste ;
l'embedding est solidaire de la première et la tête de la dernière, comme dans le worker. Une
coupure tombe donc toujours sur une frontière de partition. Chaque groupe pèse ``size_bytes + kv_bytes_per_token × contexte × concurrence``.
Chaque hôte utilisé paie les tampons du manifeste (``memory.buffers_bytes``) et ses frais
fixes déclarés. La copie des poids liés (tête qui dépend de l'embedding) est imputée au
dernier hôte s'il ne porte pas l'embedding. ``memory.margin_bytes`` n'est pas ajouté : la
marge relative (≥ 10 %, §10.1) la remplace, pour ne pas compter deux marges.

``--launch`` démarre les workers sur loopback selon le plan (modèle de développement à graine,
ou M1 signé avec ``--qwen-partitions``), génère quelques tokens et compare à la génération
monolithique. Il lance exactement les plages du plan.

Exemple ::

    py -m p2pinfer.launch_plan --manifest m.json --budgets hosts.json --trusted-key ID=HEX --m2

Codes de sortie : 0 plan faisable (et verdict M2 valide avec ``--m2``), 1 plan infaisable ou
verdict M2 invalide ou sortie différente de la référence, 2 entrée refusée (code ``E_*``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from p2pinfer.errors import AdmissionError, ErrorCode, ManifestError, P2PError
from p2pinfer.manifest import load_manifest, manifest_fingerprint, verify_manifest
from p2pinfer.memory import (MAX_BYTES, MAX_CONCURRENCY, MAX_HOSTS, MAX_MARGIN, MIN_MARGIN, ContiguousPlan,
                             _frac, contiguous_plan, host_budget, kv_bytes, m2_plan_verdict)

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


_GPU_STATUSES = ("ok", "unavailable", "disabled")
_HOST_ID_RE = re.compile(r"[A-Za-z0-9._:-]{1,%d}" % MAX_HOST_ID_LEN)
_HOST_KEYS = {"id", "vram_total_bytes", "inventory", "gpu_index", "quota_bytes", "committed_bytes",
              "overhead_bytes"}


def _vram_from_inventory(host_id: str, inv: object, gpu_index: object) -> int:
    """VRAM totale d'un GPU lue dans la sortie JSON de l'agent hôte (``agent/``, schéma 1).

    Un inventaire mal formé est ``E_MALFORMED`` ; un GPU indisponible, non détecté ou de VRAM
    inconnue est ``E_NO_CAPACITY`` : aucun budget n'est deviné.
    """
    where = f"hôte {host_id!r} : inventaire"
    if not isinstance(inv, dict) or inv.get("schema_version") != 1 or isinstance(inv.get("schema_version"), bool):
        raise _malformed(f"{where} d'agent absent ou de version inconnue")
    if not isinstance(gpu_index, int) or isinstance(gpu_index, bool):
        raise _malformed(f"hôte {host_id!r} : gpu_index doit être un entier")
    gpu = inv.get("gpu")
    if not isinstance(gpu, dict) or gpu.get("status") not in _GPU_STATUSES or not isinstance(gpu.get("devices"), list):
        raise _malformed(f"{where} : section gpu mal formée")
    if gpu["status"] != "ok":
        raise AdmissionError(ErrorCode.E_NO_CAPACITY, f"{where} GPU indisponible, aucun budget déduit")
    found = None
    seen: set[int] = set()
    for dev in gpu["devices"]:
        idx = dev.get("index") if isinstance(dev, dict) else None
        if not isinstance(idx, int) or isinstance(idx, bool) or idx in seen:
            raise _malformed(f"{where} : périphérique sans index entier unique")
        seen.add(idx)
        if idx == gpu_index:
            found = dev
    if found is None:
        raise _malformed(f"{where} : GPU {gpu_index} absent")
    if found.get("status") not in ("detected", "unavailable"):
        raise _malformed(f"{where} : statut du GPU {gpu_index} inconnu")
    if found["status"] != "detected" or found.get("vram_total_bytes") is None:
        raise AdmissionError(ErrorCode.E_NO_CAPACITY, f"hôte {host_id!r} : VRAM du GPU {gpu_index} inconnue")
    return _u64(f"hôte {host_id!r} : vram_total_bytes", found["vram_total_bytes"])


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
        if not isinstance(hid, str) or not _HOST_ID_RE.fullmatch(hid):
            raise _malformed(f"hosts[{i}].id : 1 à {MAX_HOST_ID_LEN} caractères parmi A-Z a-z 0-9 . _ : -")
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
    """Unité indivisible du plan : partitions du manifeste, contiguës, dans l'ordre de la chaîne.

    Un worker porte l'embedding si et seulement si sa plage commence à la couche 0, et la tête si
    et seulement si elle finit à la dernière couche (``PartitionSpec``). L'embedding est donc
    solidaire de la première partition de couches et la tête de la dernière : aucun plan ne peut
    laisser un hôte sans couche.
    """

    partitions: tuple[str, ...]
    layer_range: tuple[int, int]
    has_embedding: bool
    has_head: bool
    size_bytes: int
    kv_bytes_per_token: int


def _check_kv(manifest: Mapping[str, Any]) -> None:
    """Le KV attribué aux partitions doit couvrir le total déclaré : le plan ne devine aucun KV.

    Les poids sont pris dans ``size_bytes`` de chaque partition (octets hachés et vérifiés au
    chargement) : ``memory.weights_bytes`` n'est pas comparé, le schéma ne l'exige pas (voir
    ``conformance/manifests/valid_minimal.json``). Ce sont des refus du planificateur, pas des
    règles de validité du manifeste.
    """
    parts = manifest["partitions"]
    for p in parts:
        if p["role"] != "layers" and p["kv_bytes_per_token"] != 0:
            raise ManifestError(ErrorCode.E_UNSUPPORTED,
                                f"partition {p['partition_id']!r} : KV hors couches, non planifiable")
    if sum(p["kv_bytes_per_token"] for p in parts) != manifest["memory"]["kv_bytes_per_token"]:
        raise ManifestError(ErrorCode.E_UNSUPPORTED,
                            "KV par partition différent de memory.kv_bytes_per_token : "
                            "répartition du KV inconnue, aucun plan")


def manifest_groups(manifest: Mapping[str, Any]) -> tuple[list[Group], int]:
    """Unités ordonnées du plan et taille de la copie des poids liés (tête liée à l'embedding).

    Le manifeste doit avoir été vérifié (:func:`verify_manifest`) : pavage des couches, unicité
    des identifiants et dépendances acycliques sont alors garantis. Seule la dépendance
    tête -> embedding (poids liés) est imputée ; toute autre dépendance chargerait une partition
    sur un hôte qui ne la budgète pas : elle est refusée (``E_UNSUPPORTED``).
    """
    _check_kv(manifest)
    parts = manifest["partitions"]
    emb = [p for p in parts if p["role"] == "embedding"]
    head = [p for p in parts if p["role"] == "output_head"]
    layers = sorted((p for p in parts if p["role"] == "layers"), key=lambda p: p["layer_range"][0])
    if len(emb) > 1 or len(head) > 1 or not layers:
        raise ManifestError(ErrorCode.E_MALFORMED, "manifeste : au plus un embedding, une tête, et des couches")
    tied = 0
    for p in parts:
        deps = p.get("depends_on", [])
        if not deps:
            continue
        if p["role"] != "output_head" or not emb or list(deps) != [emb[0]["partition_id"]]:
            raise ManifestError(ErrorCode.E_UNSUPPORTED,
                                f"partition {p['partition_id']!r} : seule la dépendance tête -> embedding "
                                "(poids liés) est prise en charge par le plan")
        tied = emb[0]["size_bytes"]
    groups = []
    last = len(layers) - 1
    for i, lp in enumerate(layers):
        members = (emb if i == 0 else []) + [lp] + (head if i == last else [])
        groups.append(Group(tuple(p["partition_id"] for p in members), tuple(lp["layer_range"]),  # type: ignore[arg-type]
                            bool(emb) and i == 0, bool(head) and i == last,
                            sum(p["size_bytes"] for p in members), lp["kv_bytes_per_token"]))
    return groups, tied


# --------------------------------------------------------------------------- plan


def build_plan(manifest: Mapping[str, Any], hosts: Sequence[HostSpec], *, context: int,
               concurrency: int = 1, margin: object = "0.1", m2: bool = False) -> dict:
    """Calcule le plan JSON (déterministe) d'un manifeste déjà vérifié sur une chaîne d'hôtes."""
    arch = manifest["architecture"]
    if not isinstance(context, int) or isinstance(context, bool) or not 1 <= context <= arch["max_context"]:
        raise AdmissionError(ErrorCode.E_LIMIT,
                             f"contexte hors de [1, {arch['max_context']}] (max_context du manifeste)")
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or not 1 <= concurrency <= MAX_CONCURRENCY:
        raise AdmissionError(ErrorCode.E_LIMIT, f"concurrence hors de [1, {MAX_CONCURRENCY}]")
    m = _frac("margin", margin, MIN_MARGIN, MAX_MARGIN)  # décimal simple vérifié avant conversion
    if not hosts:
        raise AdmissionError(ErrorCode.E_LIMIT, "au moins un hôte")
    groups, tied = manifest_groups(manifest)
    gbytes = [g.size_bytes + kv_bytes(g.kv_bytes_per_token, context, concurrency) for g in groups]
    buffers = manifest["memory"]["buffers_bytes"]
    budgets = [h.budget for h in hosts]
    overhead = [_u64("frais fixes", buffers + h.overhead_bytes) for h in hosts]
    kw = dict(host_overhead=overhead, tied_copy_bytes=tied, margin=m)
    verdict = m2_plan_verdict(gbytes, budgets, **kw) if m2 else None
    plan: ContiguousPlan = verdict.plan if verdict is not None else contiguous_plan(gbytes, budgets, **kw)

    slices = []
    for s in plan.slices:
        gs = groups[s.start:s.end]
        slices.append({
            "host_id": hosts[s.host].host_id,
            "partitions": [pid for g in gs for pid in g.partitions],
            "layer_range": [gs[0].layer_range[0], gs[-1].layer_range[1]],
            "has_embedding": gs[0].has_embedding,
            "has_head": gs[-1].has_head,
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
    # Valider l'entrée avant d'allouer des processus (AGENTS.md §4).
    if not all(0 <= t < cfg.vocab_size for t in prompt):
        raise AdmissionError(ErrorCode.E_MALFORMED, "--prompt : id hors vocabulaire")
    if len(prompt) + tokens - 1 > min(cfg.max_context, plan["context"]):
        raise AdmissionError(ErrorCode.E_LIMIT, "--prompt + --tokens au-delà du contexte du plan")
    params = SamplingParams(temperature=0.0, seed=1)
    sid = bytes(range(16))
    workers: list = []
    try:
        nxt = None
        for start, end in reversed(ranges):
            w = launch_worker(seed, start, end, n_layers=cfg.n_layers, next_hop=nxt,
                              extra_args=("--plan-context", str(plan["context"]),
                                          "--plan-concurrency", str(plan["concurrency"])))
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


def run_signed_loopback(plan, manifest, keys, folder, prompt, tokens):
    """Exécute le M1 signé : témoin monolithe, puis plages exactes du plan."""
    import tempfile
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from p2pinfer.pipeline_client import PipelineClient, PipelineConfig
    from p2pinfer.qwen_m1 import QwenM1Config, numerical_class
    from p2pinfer.qwen_signed import validate
    from p2pinfer.sampling import SamplingParams
    from p2pinfer.worker import launch_worker
    fingerprint, _ = validate(manifest, keys, 0, 28)
    cfg = QwenM1Config()
    ranges = launch_ranges(plan)
    if plan["manifest_sha256"] != fingerprint or not ranges or ranges[0][0] != 0 or ranges[-1][1] != 28:
        raise _malformed("plan distinct du manifeste M1")
    if any(a[1] != b[0] for a, b in zip(ranges, ranges[1:])):
        raise _malformed("plages de plan non contiguës")
    for start, end in ranges:
        validate(manifest, keys, start, end)
    if (type(plan["context"]) is not int or not 1 <= plan["context"] <= cfg.max_context
            or type(plan["concurrency"]) is not int or not 1 <= plan["concurrency"] <= MAX_CONCURRENCY):
        raise _malformed("contexte ou concurrence du plan invalide")
    if (not 1 <= len(prompt) <= MAX_PROMPT_TOKENS or type(tokens) is not int or not 1 <= tokens <= MAX_CHECK_TOKENS
            or any(type(t) is not int or not 0 <= t < cfg.vocab_size for t in prompt)):
        raise _malformed("entrée de génération M1 invalide")
    if len(prompt) + tokens - 1 > plan["context"]:
        raise AdmissionError(ErrorCode.E_LIMIT, "génération au-delà du contexte planifié")
    ncls = numerical_class()
    with tempfile.TemporaryDirectory(prefix="p2pinfer-plan-") as temp:
        root = Path(temp)
        mp, kp = root / "manifest.json", root / "keys.json"
        mp.write_text(json.dumps(manifest), encoding="utf-8")
        public = {k: (v if isinstance(v, bytes) else v.public_bytes(Encoding.Raw, PublicFormat.Raw)).hex()
                  for k, v in keys.items()}
        kp.write_text(json.dumps(public), encoding="utf-8")
        extra = ("--qwen-partitions", str(Path(folder).resolve()), "--manifest", str(mp),
                 "--trusted-keys", str(kp), "--plan-context", str(plan["context"]),
                 "--plan-concurrency", str(plan["concurrency"]))

        def generate(selected):
            workers = []
            try:
                nxt = None
                for start, end in reversed(selected):
                    w = launch_worker(0, start, end, next_hop=nxt, timeout_s=600, extra_args=extra)
                    workers.append(w)
                    nxt = (w.host, w.port)
                with PipelineClient(PipelineConfig(cfg, fingerprint, ncls, workers[-1].port,
                                                    timeout_s=120)) as client:
                    return client.generate(list(prompt), tokens, SamplingParams(temperature=0.0),
                                           session_id=bytes(range(16))).tokens
            finally:
                for w in workers:
                    w.stop()
        reference = generate([(0, 28)])
        actual = generate(ranges)
    return {"stages": [{"host_id": s["host_id"], "layer_range": list(r)}
                        for s, r in zip(plan["slices"], ranges)],
            "generated_tokens": len(actual), "identical_to_monolithic": actual == reference,
            "signed_partitions": True}


# --------------------------------------------------------------------------- CLI


def _read_bounded(path: str, limit: int) -> bytes:
    try:
        with open(path, "rb") as f:
            data = f.read(limit + 1)
    except OSError as e:
        raise _malformed(f"{Path(path).name} : lecture impossible ({e.strerror})") from None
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


def load_budgets(data: bytes) -> list[HostSpec]:
    """Décode le fichier de budgets avec le décodeur strict des manifestes (clés dupliquées,
    NaN/Infinity, profondeur excessive refusés) puis le valide."""
    try:
        doc = load_manifest(data, MAX_BUDGETS_BYTES)
    except ManifestError as e:
        raise AdmissionError(e.code, "fichier de budgets : JSON invalide (syntaxe, clé dupliquée, "
                             "nombre non fini, imbrication) ou trop volumineux") from None
    if not isinstance(doc, dict):
        raise _malformed('le fichier de budgets doit être un objet {"hosts": [...]}')
    return parse_hosts(doc)


def _emit(obj: Mapping[str, Any], stream: Any) -> None:
    # ASCII échappé : la console Windows (cp1252) ne doit pas faire échouer l'écriture.
    print(json.dumps(obj, indent=2, ensure_ascii=True), file=stream)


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
    ap.add_argument("--margin", default="0.1", help="marge relative par hôte, décimal >= 0.1 (§10.1)")
    ap.add_argument("--m2", action="store_true", help="verdict M2 v9 (§1.6) : aucun hôte seul suffisant")
    ap.add_argument("--output", help="écrire le plan JSON dans ce fichier (sinon sortie standard)")
    ap.add_argument("--launch", action="store_true", help="lancer la chaîne sur loopback (modèle de dev)")
    ap.add_argument("--qwen-partitions", type=Path, help="répertoire de partitions M1 signées pour --launch")
    ap.add_argument("--seed", type=int, help="graine des poids du modèle de dev (requise par --launch)")
    ap.add_argument("--prompt", default="1,2,3,4,5")
    ap.add_argument("--tokens", type=int, default=8)
    a = ap.parse_args(argv)
    if a.qwen_partitions is not None and (not a.launch or a.seed is not None):
        ap.error("--qwen-partitions exige --launch et exclut --seed")
    if a.launch and a.seed is None and a.qwen_partitions is None:
        ap.error("--launch exige --seed")
    if not 1 <= a.tokens <= MAX_CHECK_TOKENS:
        ap.error(f"--tokens hors de [1, {MAX_CHECK_TOKENS}]")
    try:
        keys = _trusted_keys(a.trusted_key, a.dev_key)
        manifest = load_manifest(_read_bounded(a.manifest, 1 << 24))
        verify_manifest(manifest, keys)
        hosts = load_budgets(_read_bounded(a.budgets, MAX_BUDGETS_BYTES))
        plan = build_plan(manifest, hosts, context=a.context, concurrency=a.concurrency,
                          margin=a.margin, m2=a.m2)
        ok = plan["feasible"] and (not a.m2 or plan["m2"]["valid"])
        if a.launch:
            prompt = _prompt(a.prompt)
            if not ok:
                raise AdmissionError(ErrorCode.E_NO_CAPACITY, "plan refusé : aucun worker lancé")
            if a.qwen_partitions is not None:
                plan["launch"] = run_signed_loopback(plan, manifest, keys, a.qwen_partitions, prompt, a.tokens)
            else:
                plan["launch"] = run_loopback(plan, manifest, a.seed, prompt, a.tokens)
            ok = plan["launch"]["identical_to_monolithic"]
        if a.output:
            try:
                Path(a.output).write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
            except OSError as e:
                raise AdmissionError(ErrorCode.E_INTERNAL, f"écriture du plan impossible ({e.strerror})") from None
        else:
            _emit(plan, sys.stdout)
    except P2PError as e:
        _emit({"error": e.code.value, "message": str(e)}, sys.stderr)
        return 2
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
