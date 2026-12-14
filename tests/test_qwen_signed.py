import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from p2pinfer.devmodel import expected_architecture
from p2pinfer.errors import P2PError
from p2pinfer.manifest import DEFAULT_CHUNK_SIZE, merkle_root, sign_manifest
from p2pinfer.model import PartitionSpec
from p2pinfer.partitioner import layout, model_config, runtime, sha, tensor_shapes
from p2pinfer.qwen_m1 import QwenM1Config
from p2pinfer.qwen_signed import hf_config, validate, verified_partition


def test_published_cuda_generation_matches_signed_cpu_plan():
    root = Path(__file__).resolve().parents[1] / "bench" / "results"
    cpu = json.loads((root / "signed_qwen_cpu.json").read_bytes())
    cuda = json.loads((root / "signed_qwen_cuda.json").read_bytes())
    assert cuda["signature_verified"] is True
    for key in ("manifest_sha256", "partitions_verified", "tensors_bit_exact", "weights_bytes", "plan"):
        assert cuda[key] == cpu[key]
    plan, launch = cuda["plan"], cuda["launch"]
    assert plan["manifest_sha256"] == cuda["manifest_sha256"]
    assert launch["signed_partitions"] is True and launch["identical_to_monolithic"] is True
    assert launch["generated_tokens"] == cuda["requested_tokens"] == 9
    assert cuda["prompt_length"] + launch["generated_tokens"] - 1 == plan["context"]
    assert len(launch["stages"]) == 2
    assert launch["stages"] == [
        {"host_id": stage["host_id"], "layer_range": stage["layer_range"]} for stage in plan["slices"]
    ]


def signed_fixture():
    """Inventaire réaliste, sans allouer les quinze Go de poids."""
    cfg = QwenM1Config()
    shapes = tensor_shapes(cfg, PartitionSpec(0, 28, True, True))
    boundary = [{"name": "residual_stream", "shape": ["tokens", 3584], "dtype": "bf16", "role": "main"}]
    parts, tensors = [], []
    for pid, role, bounds, names in layout(cfg, 7):
        size = sum(math.prod(shapes[n]) * 2 for n in names) + 128
        hashes = ["sha256:" + "1" * 64] * math.ceil(size / DEFAULT_CHUNK_SIZE)
        p = {"partition_id": pid, "role": role, "size_bytes": size,
             "chunk_size": DEFAULT_CHUNK_SIZE, "chunk_hashes": hashes, "merkle_root": merkle_root(hashes),
             "tensor_set_hash": sha(json.dumps([[n, list(shapes[n]), "bf16"] for n in names], separators=(",", ":")).encode()),
             "kv_bytes_per_token": (bounds[1] - bounds[0]) * 2048 if bounds else 0}
        if bounds:
            p["layer_range"] = bounds
        if role != "embedding":
            p["boundary_in"] = boundary
        if role != "output_head":
            p["boundary_out"] = boundary
        parts.append(p)
        tensors.extend({"name": n, "shape": list(shapes[n]), "dtype": "bf16", "partition_id": pid,
                        "quantization": {"method": "none"}} for n in names)
    now = datetime.now(timezone.utc)
    digest = "sha256:" + "1" * 64
    unsigned = {"publisher": "test", "model_id": "test/qwen", "model_revision": "test",
                "manifest_schema_version": 1, "architecture": expected_architecture(cfg),
                "storage": {"container_format": "safetensors"}, "partitions": parts, "tensors": tensors,
                "runtime_compatibility": runtime(cfg), "activation_compression": {"outlier_channels": []},
                "memory": {"weights_bytes": sum(math.prod(s) * 2 for s in shapes.values()),
                           "kv_bytes_per_token": 28 * 2048, "buffers_bytes": 1024, "margin_bytes": 1024},
                "license": {"id": "LicenseRef-test", "usage_constraints": []},
                "tokenizer": {"files_sha256": digest, "kat_token_ids_sha256": digest,
                              "chat_template": {"kind": "declarative-precompiled", "sha256": digest}},
                "issued_at": (now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "expires_at": (now + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")}
    key = Ed25519PrivateKey.generate()
    return unsigned, key


def test_qwen_config_and_bias_inventory():
    cfg = model_config(hf_config(), "bfloat16")
    names = tensor_shapes(cfg, PartitionSpec(0, 1))
    assert names["layers.0.attn.q_proj.bias"] == (3584,)
    assert names["layers.0.attn.k_proj.bias"] == (512,)
    assert names["layers.0.attn.v_proj.bias"] == (512,)
    assert "layers.0.attn.o_proj.bias" not in names


@pytest.mark.parametrize("field,value", [("use_sliding_window", True), ("rope_theta", 10000.0),
    ("num_hidden_layers", 27), ("attention_bias", False), ("torch_dtype", "float32"),
    ("tie_word_embeddings", True)])
def test_incompatible_hf_config_rejected(field, value):
    with pytest.raises(P2PError):
        model_config({**hf_config(), field: value}, "bfloat16")


def test_verified_manifest_selects_only_whole_partitions():
    unsigned, key = signed_fixture()
    manifest = sign_manifest(unsigned, key, "test")
    fp, selected = validate(manifest, {"test": key.public_key()}, 7, 21)
    assert len(fp) == 64
    assert [p["layer_range"] for p, _ in selected] == [[7, 14], [14, 21]]
    with pytest.raises(P2PError, match="coupure"):
        validate(manifest, {"test": key.public_key()}, 1, 21)


@pytest.mark.parametrize("fault", ["key", "revoked", "tampered", "bias", "dtype", "shape", "kv", "runtime", "path", "expired"])
def test_rejects_bad_trust_or_signed_contract(fault):
    unsigned, key = signed_fixture()
    keys, revoked = {"test": key.public_key()}, ()
    if fault == "bias":
        unsigned["tensors"] = [t for t in unsigned["tensors"] if not t["name"].endswith("q_proj.bias")]
    if fault == "dtype":
        unsigned["tensors"][1]["dtype"] = "f32"
    if fault == "shape":
        unsigned["tensors"][1]["shape"][0] += 1
    if fault == "kv":
        unsigned["partitions"][1]["kv_bytes_per_token"] -= 1
    if fault == "runtime":
        unsigned["runtime_compatibility"][0]["engine"] = "torch-ref"
    if fault == "path":
        unsigned["partitions"][0]["partition_id"] = "embedding.bad"
        unsigned["tensors"][0]["partition_id"] = "embedding.bad"
    if fault == "expired":
        unsigned["issued_at"], unsigned["expires_at"] = "2020-01-01T00:00:00Z", "2021-01-01T00:00:00Z"
    manifest = sign_manifest(unsigned, key, "test")
    if fault == "key":
        keys = {"test": Ed25519PrivateKey.generate().public_key()}
    if fault == "revoked":
        revoked = ("test/qwen@test",)
    if fault == "tampered":
        manifest["model_revision"] = "modified"
    with pytest.raises(P2PError):
        validate(manifest, keys, 0, 28, revoked)


def test_chunk_snapshot_rejects_tampering_and_source_replacement(tmp_path):
    src = tmp_path / "embedding.safetensors"
    src.write_bytes(b"authentic")
    part = {"partition_id": "embedding", "size_bytes": 9, "chunk_size": 16,
            "chunk_hashes": ["sha256:" + hashlib.sha256(b"authentic").hexdigest()]}
    with verified_partition(tmp_path, part) as file:
        src.write_bytes(b"modified!")
        assert file.read_bytes() == b"authentic"
    assert not file.exists()
    with pytest.raises(P2PError):
        with verified_partition(tmp_path, part):
            pytest.fail("poids altérés acceptés")


def test_loader_refuses_manifest_before_building_model(monkeypatch):
    from p2pinfer import qwen_m1, qwen_signed
    unsigned, key = signed_fixture()
    manifest = sign_manifest(unsigned, key, "test")
    monkeypatch.setattr(qwen_m1, "empty_stage", lambda *a: pytest.fail("GPU consulté avant vérification"))
    with pytest.raises(P2PError):
        qwen_signed.load_stage("absent", 0, 28, manifest, {})


def test_signed_launch_rejects_wrong_plan_before_gpu(monkeypatch):
    from p2pinfer import qwen_m1
    from p2pinfer.launch_plan import run_signed_loopback
    unsigned, key = signed_fixture()
    manifest = sign_manifest(unsigned, key, "test")
    monkeypatch.setattr(qwen_m1, "numerical_class", lambda: pytest.fail("GPU consulté avant le plan"))
    plan = {"feasible": True, "slices": [{"layer_range": [0, 28]}], "manifest_sha256": "0" * 64}
    with pytest.raises(P2PError):
        run_signed_loopback(plan, manifest, {"test": key.public_key()}, "absent", [1], 2)


@pytest.mark.parametrize("fault", ["shape", "dtype", "extra", "missing"])
def test_physical_safetensors_contract(tmp_path, fault):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from p2pinfer.qwen_signed import check_tensors
    tensors = {"a": torch.zeros(2, 3, dtype=torch.bfloat16), "bias": torch.zeros(2, dtype=torch.bfloat16)}
    names = {"a": (2, 3), "bias": (2,)}
    if fault == "shape":
        tensors["bias"] = torch.zeros(3, dtype=torch.bfloat16)
    elif fault == "dtype":
        tensors["bias"] = tensors["bias"].float()
    elif fault == "extra":
        tensors["extra"] = torch.zeros(1, dtype=torch.bfloat16)
    else:
        del tensors["bias"]
    file = tmp_path / "weights.safetensors"
    save_file(tensors, file)
    with safe_open(file, framework="pt", device="cpu") as src, pytest.raises(P2PError):
        check_tensors(src, names)


def test_signed_launch_passes_verified_manifest_and_exact_ranges(monkeypatch):
    from types import SimpleNamespace
    from p2pinfer import qwen_m1, worker, pipeline_client
    from p2pinfer.launch_plan import run_signed_loopback
    from p2pinfer.manifest import manifest_fingerprint
    unsigned, key = signed_fixture()
    manifest = sign_manifest(unsigned, key, "test")
    plan = {"feasible": True, "manifest_sha256": manifest_fingerprint(manifest),
            "context": 24, "concurrency": 1,
            "slices": [{"host_id": "a", "layer_range": [0, 14]}, {"host_id": "b", "layer_range": [14, 28]}]}
    monkeypatch.setattr(qwen_m1, "numerical_class", lambda: "test-cuda")
    seen, stopped = [], []

    def launch(seed, start, end, **kw):
        from pathlib import Path
        extra = kw["extra_args"]
        assert json.loads(Path(extra[extra.index("--manifest") + 1]).read_text()) == manifest
        assert "--trusted-keys" in extra and "--qwen-partitions" in extra
        seen.append((start, end))
        return SimpleNamespace(host="127.0.0.1", port=1000 + len(seen), stop=lambda: stopped.append((start, end)))

    class Client:
        def __init__(self, cfg):
            assert cfg.manifest_sha256 == plan["manifest_sha256"]
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def generate(self, *args, **kw):
            return SimpleNamespace(tokens=[7, 8])

    monkeypatch.setattr(worker, "launch_worker", launch)
    monkeypatch.setattr(pipeline_client, "PipelineClient", Client)
    result = run_signed_loopback(plan, manifest, {"test": key.public_key()}, "unused", [1], 2)
    assert result["identical_to_monolithic"]
    assert seen == [(0, 28), (14, 28), (0, 14)] and len(stopped) == 3
