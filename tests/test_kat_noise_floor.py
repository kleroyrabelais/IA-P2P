import pytest
import torch

pytest.importorskip("transformers", reason="banc facultatif .[e2]")
from safetensors.torch import save_file

from bench import kat_noise_floor as floor


def test_model_comparison_controls(tmp_path, monkeypatch):
    monkeypatch.setattr(floor, "POSITIONS", 17)
    monkeypatch.setattr(floor, "VOCAB", 4)
    a, b = tmp_path / "a", tmp_path / "b"
    x = torch.zeros(17, 4, dtype=torch.bfloat16)
    tensors = {"logits": x, "targets": torch.zeros(17, dtype=torch.long)}
    meta = floor.published_profile()
    save_file(tensors, a, metadata=dict(meta, gpu="NVIDIA GeForce RTX 5090"))
    save_file(tensors, b, metadata=dict(meta, gpu="rtx-5090"))
    with pytest.raises(ValueError, match="distincts"):
        floor.compare(a, b)

    x[-1, 0] = -0.0
    save_file(tensors, b, metadata=dict(meta, gpu="synthetic"))
    result = floor.compare(a, b, require_published=True)
    assert not result["bitwise_equal"]
    assert result["model_logit_tolerance_max_abs"] is None
    assert result["qualification"] == "not_assessed"
    assert result["max_abs"] == 0

    x[-1, 1] = 1
    save_file(tensors, b, metadata=dict(meta, gpu="synthetic"))
    result = floor.compare(a, b, require_published=True)
    assert result["top1_agreement"] == 16 / 17
    assert result["p99_abs"] == pytest.approx(0.33)
    assert result["model_logit_tolerance_max_abs"] == 2
    meta["profile"] = "unknown"
    for path in (a, b):
        save_file(tensors, path, metadata=dict(meta, gpu=path.name))
    with pytest.raises(ValueError, match="publiée"):
        floor.compare(a, b, require_published=True)
