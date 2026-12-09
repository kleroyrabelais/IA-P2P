"""CDC §16.3, Qwen2.5-7B BF16. Deux captures monolithiques du même corpus.

py bench/kat_noise_floor.py capture DOSSIER_MODELE capture.safetensors
py bench/kat_noise_floor.py compare gpu_a.safetensors gpu_b.safetensors
"""

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

if __package__:
    from .e2_cuda_qwen import CONFIG_SHA, load_stage, shards, transformers
else:
    from e2_cuda_qwen import CONFIG_SHA, load_stage, shards, transformers

POSITIONS = 1024
VOCAB = 152064
CORPUS = Path(__file__).resolve().parents[1] / "docs" / "cahier-des-charges-v8.md"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def capture(folder, dest):
    if dest.exists():
        raise FileExistsError(dest)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer_file = folder / "tokenizer.json"
    corpus = CORPUS.read_text("utf-8").encode()
    ids = Tokenizer.from_file(str(tokenizer_file)).encode(corpus.decode(), add_special_tokens=False).ids
    if len(ids) <= POSITIONS:
        raise ValueError("corpus trop court")
    tokens = torch.tensor(ids[:POSITIONS + 1])
    model = load_stage(folder, 0, 28)
    cache, pieces = None, []
    for pos in range(0, POSITIONS, 32):
        out = model.model(input_ids=tokens[pos:pos + 32].cuda().unsqueeze(0),
                          past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = model.lm_head(out.last_hidden_state)[0]
        if not torch.isfinite(logits).all():
            raise ValueError("logits non finis")
        pieces.append(logits.cpu())
    info = {"gpu": torch.cuda.get_device_name(), "weights": json.dumps([digest(p) for p in shards(folder)]),
            "config": CONFIG_SHA, "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
            "tokenizer_sha256": digest(tokenizer_file), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "transformers": transformers.__version__, "profile": "qwen2-bf16-eager-b1-chunk32-v1"}
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        staging = Path(temp) / "capture.safetensors"
        save_file({"logits": torch.cat(pieces), "targets": tokens[1:].contiguous()}, staging, metadata=info)
        staging.rename(dest)
    return {**info, "positions": POSITIONS, "capture_sha256": digest(dest)}


def checked(source):
    if set(source.keys()) != {"logits", "targets"}:
        raise ValueError("tenseurs inattendus")
    for name, shape, dtype in (("logits", [POSITIONS, VOCAB], "BF16"), ("targets", [POSITIONS], "I64")):
        view = source.get_slice(name)
        if view.get_shape() != shape or view.get_dtype() != dtype:
            raise ValueError("forme ou dtype incompatible")
    info = source.metadata() or {}
    required = {"gpu", "weights", "config", "corpus_sha256", "tokenizer_sha256", "torch", "cuda", "transformers", "profile"}
    if set(info) != required or not all(info.values()) or info["config"] != CONFIG_SHA:
        raise ValueError("provenance incomplète ou incompatible")
    return info


def compare(first, second):
    with safe_open(first, framework="pt") as a, safe_open(second, framework="pt") as b:
        ma, mb = checked(a), checked(b)
        gpus = [ma.pop("gpu"), mb.pop("gpu")]
        targets = a.get_tensor("targets")
        if (ma != mb or gpus[0] == gpus[1] or not torch.equal(targets, b.get_tensor("targets"))
                or targets.min() < 0 or targets.max() >= VOCAB):
            raise ValueError("deux GPU distincts, mêmes poids, runtime, corpus et cibles requis")
        errors = np.empty((POSITIONS, VOCAB), dtype=np.float32)
        agreement, kl, nll_a, nll_b = 0, 0., 0., 0.
        for pos in range(0, POSITIONS, 16):
            chunk = slice(pos, pos + 16)
            x, y = a.get_slice("logits")[chunk].double(), b.get_slice("logits")[chunk].double()
            if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
                raise ValueError("logits non finis")
            errors[chunk] = (x - y).abs().numpy()
            agreement += int((x.argmax(-1) == y.argmax(-1)).sum())
            lx, ly = x.log_softmax(-1), y.log_softmax(-1)
            kl += (lx.exp() * (lx - ly)).sum().item()
            labels = targets[chunk, None]
            nll_a -= lx.gather(1, labels).sum().item()
            nll_b -= ly.gather(1, labels).sum().item()
        worst = float(errors.max())
        p99 = float(np.percentile(errors, 99, overwrite_input=True))
        pa, pb = math.exp(nll_a / POSITIONS), math.exp(nll_b / POSITIONS)
        return {"profile": ma, "gpus": gpus, "positions": POSITIONS, "top1_agreement": agreement / POSITIONS,
                "kl_mean_a_to_b": kl / POSITIONS, "max_abs": worst, "p99_abs": p99,
                "perplexities": [pa, pb], "perplexity_abs_diff": abs(pa - pb),
                "model_logit_tolerance_max_abs": worst * 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["capture", "compare"])
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    result = (capture if args.mode == "capture" else compare)(args.first, args.second)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
