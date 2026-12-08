import json
from datetime import datetime, timedelta, timezone

import pytest
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from safetensors.torch import load_file, save_file

from p2pinfer.manifest import verify_file_against_partition, verify_manifest
from p2pinfer.model import ModelConfig, init_state_dict
from p2pinfer.partitioner import hf_name, main


def package(tmp_path, tied=False):
    cfg = ModelConfig(n_layers=3, tie_embeddings=tied)
    state = init_state_dict(cfg, 7)
    weights = [(hf_name(k), v) for k, v in state.items()]
    save_file(dict(weights[::2]), tmp_path / "part1.safetensors")
    save_file(dict(weights[1::2]), tmp_path / "part2.safetensors")
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "llama", "hidden_size": cfg.d_model, "num_hidden_layers": cfg.n_layers,
        "vocab_size": cfg.vocab_size, "num_attention_heads": cfg.n_heads, "num_key_value_heads": cfg.n_kv_heads,
        "intermediate_size": cfg.ffn_dim, "max_position_embeddings": cfg.max_context,
        "tie_word_embeddings": tied, "rms_norm_eps": cfg.norm_eps}))
    now = datetime.now(timezone.utc)
    digest = "sha256:" + "1" * 64
    (tmp_path / "release.json").write_text(json.dumps({
        "publisher": "test", "model_id": "test/llama", "model_revision": "r1", "buffers_bytes": 512,
        "license": {"id": "LicenseRef-test", "usage_constraints": []},
        "tokenizer": {"files_sha256": digest, "kat_token_ids_sha256": digest,
                      "chat_template": {"kind": "declarative-precompiled", "sha256": digest}},
        "issued_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expires_at": (now + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")}))
    key = Ed25519PrivateKey.generate()
    (tmp_path / "key").write_bytes(key.private_bytes_raw())
    dest = tmp_path / "output"
    args = [str(tmp_path), str(dest), "--signing-key", str(tmp_path / "key"), "--key-id", "test",
            "--release", str(tmp_path / "release.json"), "--layers-per-partition", "2"]
    return args, dest, state, key


@pytest.mark.parametrize("tied", [True, False])
def test_cli_signed_partition_roundtrip(tmp_path, tied):
    args, dest, expected, key = package(tmp_path, tied)
    assert main(args) == 0
    manifest = json.loads((dest / "manifest.json").read_bytes())
    verify_manifest(manifest, {"test": key.public_key()})
    assert [p["layer_range"] for p in manifest["partitions"] if "layer_range" in p] == [[0, 2], [2, 3]]
    assert manifest["partitions"][-1].get("depends_on", []) == (["embedding"] if tied else [])
    recovered = {}
    for part in manifest["partitions"]:
        path = dest / (part["partition_id"] + ".safetensors")
        verify_file_against_partition(path, part)
        recovered.update(load_file(path))
    assert recovered.keys() == expected.keys()
    assert all(torch.equal(recovered[k], v) for k, v in expected.items())
    assert main(args) == 2  # pas d'écrasement d'une publication existante


@pytest.mark.parametrize("fault", ["shape", "variant", "budget", "missing"])
def test_failed_partition_is_never_published(tmp_path, fault):
    args, dest, state, _ = package(tmp_path)
    if fault == "variant":
        path = tmp_path / "config.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "rope_scaling": {"factor": 8}}))
    elif fault == "budget":
        args += ["--max-partition-bytes", "1"]
    elif fault == "missing":
        (tmp_path / "part1.safetensors").unlink()
    else:
        path = tmp_path / "part1.safetensors"
        weights = load_file(path)
        weights[next(iter(weights))] = torch.ones(1)
        save_file(weights, path)
    assert main(args) == 2
    assert not dest.exists()
