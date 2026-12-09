import pytest
import torch

pytest.importorskip("transformers", reason="banc facultatif .[e2]")
from safetensors.torch import save_file
from bench import kat_noise_floor as floor


def test_paired_model_noise_floor(tmp_path, monkeypatch):
    monkeypatch.setattr(floor, "POSITIONS", 16)
    monkeypatch.setattr(floor, "VOCAB", 4)
    a, b = tmp_path / "a", tmp_path / "b"
    meta = dict.fromkeys(("gpu", "weights", "config", "corpus_sha256", "tokenizer_sha256",
                          "torch", "cuda", "transformers", "profile"), "fixture")
    meta["config"] = floor.CONFIG_SHA
    x = torch.zeros(16, 4, dtype=torch.bfloat16)
    tensors = {"logits": x, "targets": torch.zeros(16, dtype=torch.long)}
    save_file(tensors, a, metadata=meta)
    with pytest.raises(ValueError):
        floor.compare(a, a)
    x[:, 1] = 0.5
    save_file(tensors, b, metadata={**meta, "gpu": "fixture-b"})
    result = floor.compare(a, b)
    assert result["top1_agreement"] == 0
    assert result["model_logit_tolerance_max_abs"] == 1
    assert result["p99_abs"] == 0.5
    assert result["kl_mean_a_to_b"] > 0
    assert result["perplexity_abs_diff"] > 0
