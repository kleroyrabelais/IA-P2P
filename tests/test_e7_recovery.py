import json
from dataclasses import replace
from pathlib import Path
from statistics import median
from unittest import TestCase

from bench.e7_recovery import LONG_FINGERPRINT, LONG_PROFILE, LocalLongConfig, prepare
from p2pinfer.engine import TorchReferenceEngine
from p2pinfer.errors import EngineError
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict
from p2pinfer.protocol import DEFAULT_LIMITS
from p2pinfer.qwen_m1 import FINGERPRINT, PROFILE, QwenM1Config


class RecoveryTests(TestCase):
    def test_long_report(self):
        path = Path(__file__).resolve().parents[1] / "bench/results/e7_qwen_8k_rtx5090.json"
        report = json.loads(path.read_bytes())
        self.assertEqual(report["fingerprint"], LONG_FINGERPRINT)
        self.assertEqual(report["prefill"] + report["confirmed_decode_steps"], 8000)
        self.assertEqual([r["mirror"] for r in report["results"]], [True, False])
        for result in report["results"]:
            self.assertEqual(result["n"], 8000)
            self.assertEqual(len(result["samples"]), 5)
            observed = median(r["recovery_s"] for r in result["samples"])
            self.assertEqual(result["median_s"], observed)
            self.assertEqual(result["within_25pct"], abs(observed / result["predicted_s"] - 1) <= .25)
            for row in result["samples"]:
                self.assertEqual(row["confirmed_position"], 8001)
                self.assertEqual(row["confirmed_index"], 3905)
                self.assertEqual(row["next_index"], 3906)
                self.assertEqual(row["recovery_bytes"], 0 if result["mirror"] else row["prefix_bytes"])
                self.assertTrue(row["bit_exact"] and row["duplicate_ignored"])

    def test_isolated_profile(self):
        cfg = LocalLongConfig().validate()
        self.assertEqual(cfg.max_context, 8192)
        self.assertEqual(PROFILE["context"], 4096)
        self.assertNotEqual(FINGERPRINT, LONG_FINGERPRINT)
        self.assertLessEqual(LONG_PROFILE["prefill"] * cfg.d_model * 2, DEFAULT_LIMITS.max_tensor_bytes)
        with self.assertRaises(EngineError):
            replace(QwenM1Config(), max_context=8192).validate()
        with self.assertRaises(EngineError):
            replace(cfg, max_context=8193).validate()

    def test_repeated_recovery(self):
        cfg = ModelConfig(n_layers=2, d_model=16, n_heads=1, n_kv_heads=1, ffn_dim=24)
        weights = init_state_dict(cfg, 42)

        def stage(i):
            engine = TorchReferenceEngine(1 << 20)
            engine.load_partition(cfg, PartitionSpec(i, i + 1, i == 0, i == 1), weights)
            return engine

        with prepare(stage(0), stage(1), stage(1), 8, 4, 1 << 16) as recover:
            for mirror in (True, False):
                row = recover(mirror)
                self.assertEqual(row["confirmed_position"], 9)
                self.assertEqual(row["confirmed_index"], 5)
                self.assertEqual(row["next_index"], 6)
                self.assertEqual(row["recovery_bytes"], 0 if mirror else row["prefix_bytes"])
                self.assertTrue(row["bit_exact"] and row["duplicate_ignored"])
