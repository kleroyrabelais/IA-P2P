"""Quota VRAM dans un worker CUDA Qwen M1 réel, lancé par ``launch_worker`` (T-046, CDC §5.5).

Exige ``P2P_GPU_TESTS=1``, un GPU libre et les poids M1 (``P2P_M1_WEIGHTS``, défaut :
``H:/LLM/models/Qwen/Qwen2.5-7B-Instruct``). La recette complète (10 essais) est
``bench/t046_vram_worker.py``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = os.environ.get("P2P_M1_WEIGHTS", "H:/LLM/models/Qwen/Qwen2.5-7B-Instruct")
pytestmark = [
    pytest.mark.skipif(os.environ.get("P2P_GPU_TESTS") != "1", reason="tests GPU : P2P_GPU_TESTS=1"),
    pytest.mark.skipif(not Path(WEIGHTS, "config.json").is_file(), reason="poids M1 absents"),
]

sys.path.insert(0, str(ROOT / "bench"))
import t046_vram_worker as bench  # noqa: E402


def test_arena_smaller_than_weights_refused_before_loading():
    r = bench.refusal_before_load(WEIGHTS)
    assert r["code"] == "E_NO_CAPACITY" and r["elapsed_s"] < 30, r   # aucun chargement de poids


def test_cuda_worker_arena_admission_pressure_and_ram_floor():
    assert bench.gpu_busy() is None, "GPU occupé par un autre processus de calcul"
    r = bench.run(WEIGHTS, repeats=1)
    arena = r["arena"]
    assert arena["allocator_fraction"] and arena["loaded_bytes"] <= arena["arena_bytes"]
    assert arena["kv_capacity_bytes"] == arena["arena_bytes"] - arena["loaded_bytes"]
    assert r["bounded_arena"]["pass"], r["bounded_arena"]
    assert r["external_pressure"]["pass"], r["external_pressure"]
    if r["windows_ram_floor"] is not None:   # chargé sous le plancher RAM exact, pic du job dessous
        assert r["windows_ram_floor"]["pass"], r["windows_ram_floor"]
    assert r["local_stop"] == {"complete": True, "kv_reserved_bytes": 0}
