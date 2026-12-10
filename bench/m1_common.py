"""Socle commun des bancs M1 (Qwen2.5-7B-Instruct, BF16, CUDA) : E1, E4, E5.

N'importe ni transformers ni CUDA au chargement : les tests CPU l'utilisent sans GPU.
Le modèle est chargé par ``bench/e2_cuda_qwen.load_stage`` (forward HF eager contrôlé, dont
l'équivalence de coupure est établie par E2). Aucun token, prompt ni activation n'est publié :
seulement des empreintes SHA-256 (CDC §15.4, AGENTS.md §4).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
from pathlib import Path
from typing import Any, Callable

ENGINE = "hf-transformers-qwen2-eager"
NUMERICAL_CLASS = "bf16-eager-notf32-deterministic-b1"
MAX_REPORT_BYTES = 50_000  # aucun gros fichier dans le dépôt
QWEN_LAYERS = 28
QWEN_D = 3584
QWEN_VOCAB = 152064
QWEN_KV_HEADS = 4
QWEN_HEAD_DIM = 128


def e2_module():
    """Import paresseux du chargeur E2 (importe transformers et exige CUDA)."""
    try:
        from bench import e2_cuda_qwen
    except ImportError:  # exécution par chemin : py bench/xxx.py
        import e2_cuda_qwen  # type: ignore[no-redef]
    return e2_cuda_qwen


def deterministic_cuda(seed: int = 0) -> None:
    """Réglages déterministes d'E2, posés avant toute initialisation CUDA."""
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA déjà initialisé : CUBLAS_WORKSPACE_CONFIG serait ignoré")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)


def _not_evaluated(reason: str) -> dict:
    return {"status": "non évalué", "reason": reason}


def _run(cmd: list[str], timeout: float = 15.0) -> str | dict:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        return _not_evaluated(f"{cmd[0]} indisponible ({exc.__class__.__name__})")
    return out.stdout.strip()


GPU_FIELDS = ("temperature.gpu", "clocks.sm", "clocks.mem", "power.draw", "pstate",
              "clocks_throttle_reasons.active", "utilization.gpu", "memory.used")


def gpu_state() -> dict:
    """Température, horloges, throttling et charge du GPU 0 (§16.1, facteurs confondants)."""
    raw = _run(["nvidia-smi", "-i", "0", f"--query-gpu={','.join(GPU_FIELDS)}",
                "--format=csv,noheader,nounits"])
    if isinstance(raw, dict):
        return raw
    values = [v.strip() for v in raw.splitlines()[0].split(",")] if raw else []
    if len(values) != len(GPU_FIELDS):
        return _not_evaluated("sortie nvidia-smi inattendue")
    state: dict[str, Any] = dict(zip(GPU_FIELDS, values))
    apps = _run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
    state["compute_apps"] = apps if isinstance(apps, dict) else len([a for a in apps.splitlines() if a.strip()])
    return state


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def provenance(folder: Path) -> dict:
    """Matériel, logiciel et empreintes du modèle (§16.1, §16.3). Un outil absent est déclaré."""
    import torch

    e2 = e2_module()
    driver = _run(["nvidia-smi", "-i", "0", "--query-gpu=driver_version", "--format=csv,noheader"])
    power = _run(["powercfg", "/getactivescheme"]) if os.name == "nt" else _not_evaluated("hors Windows")
    hws = (_run(["reg", "query", r"HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers", "/v", "HwSchMode"])
           if os.name == "nt" else _not_evaluated("hors Windows"))
    if isinstance(hws, str):
        hws = "on" if hws.rstrip().endswith("0x2") else ("off" if hws.rstrip().endswith("0x1") else hws[-40:])
    props = torch.cuda.get_device_properties(0)
    return {
        "model": "Qwen2.5-7B-Instruct",
        "profile": "M1",
        "config_sha256": e2.CONFIG_SHA,
        "shards_sha256": {p.name: file_sha256(p) for p in e2.shards(folder)},
        "gpu": torch.cuda.get_device_name(0),
        "vram_bytes": props.total_memory,
        "driver": driver,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": e2.transformers.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "power_plan": power,
        "hw_gpu_scheduling": hws,
        "engine": ENGINE,
        "numerical_class": NUMERICAL_CLASS,
        "attn": "eager",
        "dtype": "BF16",
        "batch": 1,
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "processes": 1,
        "physical_gpus": torch.cuda.device_count(),
    }


def random_prompt(n: int, vocab: int, seed: int) -> list[int]:
    """Ids uniformes reproductibles (comme E2) ; on ne publie que leur empreinte."""
    import torch

    if not 1 <= n <= 1 << 20 or not 1 <= vocab <= 1 << 24:
        raise ValueError("longueur ou vocabulaire hors bornes")
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (n,), generator=g).tolist()


def ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _round(obj: Any, digits: int) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("valeur non finie dans le rapport")
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: _round(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, digits) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):  # scalaire numpy
        return _round(obj.item(), digits)
    return obj


def dump_compact(obj: Any, limit: int = MAX_REPORT_BYTES, digits: int = 4) -> str:
    """JSON compact, fini et borné (rapport destiné à bench/results/, jamais de gros fichier)."""
    text = json.dumps(_round(obj, digits), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if len(text.encode("utf-8")) > limit:
        raise ValueError(f"rapport de {len(text.encode('utf-8'))} octets > {limit}")
    return text


def timed(fn: Callable[[], Any], sync: Callable[[], None], clock: Callable[[], int]) -> tuple[Any, float]:
    """Exécute ``fn`` borné par deux synchronisations ; renvoie (résultat, ms)."""
    sync()
    t0 = clock()
    out = fn()
    sync()
    return out, (clock() - t0) / 1e6
