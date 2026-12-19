"""E8 CPU, corpus fermé généré en mémoire. Aucun argument ni entrée utilisateur."""
import json
import random
import time
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity, normalize

from p2pinfer import qwen_signed as signed
from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.manifest import MAX_MANIFEST_BYTES, load_manifest
from p2pinfer.partitioner import hf_name

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "models/qwen-m1-signed"
EXPECTED = "32b07a0d81fa35e231e535f1dae2e2685dc55919c86ee9acc4d39359c65a0be6"
KEY = bytes.fromhex("4eaddb2fda51cd37407c86c003ad936e0a6e3a350b69cf8e7a0922d5f60caf9c")
N = 24


def corpus():
    rng = random.Random(84)
    rows = []
    for _ in range(2):
        columns = [rng.sample(range(N), N) for _ in range(4)]
        rows.extend(zip(*columns))
    if len(set(rows)) != 2 * N:
        raise EngineError(ErrorCode.E_INVALID_STATE)
    return torch.tensor(rows)


def scores(pred, truth):
    def histogram(labels):
        return torch.nn.functional.one_hot(labels // 8, 3).float().sum(1)

    hits = pred == truth
    return dict(exact=hits.float().mean().item(),
                partial=hits.any(1).float().mean().item(),
                semantic_proxy=cosine_similarity(histogram(pred), histogram(truth)).mean().clamp(0, 1).item(),
                attribute=((pred[:, 0] // 8) == (truth[:, 0] // 8)).float().mean().item())


def measure(x, basis, labels):
    if not torch.isfinite(x).all():
        raise EngineError(ErrorCode.E_NUMERIC_CLASS)
    aux, test = x.chunk(2)
    train, truth = labels.chunk(2)
    centers = torch.zeros_like(basis).index_add_(0, train.flatten(), aux.flatten(0, 1)) / 4
    return {name: scores((normalize(test, dim=-1) @ normalize(ref).T).argmax(-1), truth)
            for name, ref in (("embedding", basis), ("centroid", centers))}


def read_weights(part, names):
    from safetensors import safe_open

    with signed.verified_partition(FOLDER, part) as file:
        with safe_open(file, framework="pt", device="cpu") as src:
            signed.check_tensors(src, names)
            if part["role"] == "embedding":
                view = src.get_slice("embed_tokens.weight")
                return torch.cat([view[i:i+8] for i in (15, 32, 64)]).float()
            return {hf_name(k).split(".", 3)[3]: src.get_tensor(k).float() for k in names}


@torch.inference_mode()
def run():
    import transformers
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Config, Qwen2DecoderLayer, Qwen2RotaryEmbedding

    torch.set_num_threads(6)
    start = time.perf_counter()
    with (FOLDER / "manifest.json").open("rb") as file:
        manifest = load_manifest(file.read(MAX_MANIFEST_BYTES + 1))
    fingerprint, parts = signed.validate(manifest, {"local-t053": KEY}, 0, 28)
    if fingerprint != EXPECTED:
        signed.mismatch("M1 hors banc E8")
    config = Qwen2Config(**signed.hf_config())
    config._attn_implementation = "eager"
    labels = corpus()
    basis = read_weights(*next(p for p in parts if p[0]["role"] == "embedding"))
    x = basis[labels]
    pos = torch.arange(4).unsqueeze(0)
    rope = Qwen2RotaryEmbedding(config, device="cpu")(x, pos)
    mask = torch.full((1, 1, 4, 4), -torch.inf).triu(1)
    curve = [measure(x, basis, labels)]
    for i in range(28):
        part = next(p for p in parts if p[0].get("layer_range") == [i, i+1])
        with torch.device("meta"):
            layer = Qwen2DecoderLayer(config, i)
        layer.load_state_dict(read_weights(*part), strict=True, assign=True)
        x = layer.eval()(x, attention_mask=mask, position_embeddings=rope)
        del layer
        curve.append(measure(x, basis, labels))
    return dict(manifest_sha256=fingerprint, torch=torch.__version__, transformers=transformers.__version__,
                seconds=round(time.perf_counter()-start, 3), threads=torch.get_num_threads(),
                corpus=dict(synthetic=True, seed=84, auxiliary=N, evaluation=N, length=4, candidates=N,
                            limits=["closed_vocabulary", "short_sequences", "no_natural_language",
                                    "semantic_proxy_only", "no_profile_validation"]),
                curve=curve)


def profile_curves(curve):
    """Indice dans la courbe commune si exposition autorisée, sinon null."""
    from p2pinfer.e8_placement import require_placement
    from p2pinfer.errors import AdmissionError
    from p2pinfer.protocol import PrivacyProfile

    result = {}
    for profile in PrivacyProfile:
        indices = []
        for depth in range(len(curve)):
            try:
                require_placement(profile, depth, local=False, member=True,
                                  approved=profile is PrivacyProfile.TRUSTED, sensitive=False)
            except AdmissionError as exc:
                if exc.code != ErrorCode.E_UNTRUSTED:
                    raise
                indices.append(None)
            else:
                indices.append(depth)
        result[profile.name] = indices
    return result


if __name__ == "__main__":
    report = run()
    report["remote_curve_indices"] = profile_curves(report["curve"])
    print(json.dumps(report, allow_nan=False, indent=2))
