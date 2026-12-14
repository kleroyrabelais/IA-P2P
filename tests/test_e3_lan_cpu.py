"""Contrôles du comparatif CPU T-039, sans ouverture de sockets."""
from types import SimpleNamespace

import pytest

from bench.e3_lan_cpu import compare
from p2pinfer.pipeline_client import GenerationMetrics


class Fake:
    def __init__(self, stages, fault=None):
        self.stages, self.fault = stages, fault

    def generate(self, prompt, count, params, session_id):
        m = GenerationMetrics(prompt_tokens=len(prompt), generated_tokens=count, ttft_s=.01,
                              itl_s=[.004]*(count-1), bytes_sent_per_hop=[32]*self.stages,
                              compute_s_per_stage=[[.5]+[.001]*(count-1)]*self.stages,
                              overhead_s_per_hop=[[.5]+[.001]*(count-1)]*self.stages)
        return SimpleNamespace(tokens=[int(self.fault == "different")]*count,
                               metrics=m, cancelled=self.fault == "cancel")


def test_cpu_series_skips_warmup_and_prefill():
    report = compare(dict(single=Fake(1), split=Fake(2), lan=Fake(2)))
    assert report["summary"]["lan"]["predicted_itl_ms"] == pytest.approx(4)
    assert report["summary"]["lan"]["relative_error"] == pytest.approx(0)
    assert report["calibration"]["lan"]["generated_tokens"] == 24
    assert [row["generated_tokens"] for row in report["samples"]["lan"]] == [64]*4


@pytest.mark.parametrize("fault", ["cancel", "different", "missing_stage"])
def test_series_rejects_bad_generation(fault):
    with pytest.raises(RuntimeError):
        compare(dict(single=Fake(1), split=Fake(2), lan=Fake(1 if fault == "missing_stage" else 2, fault)))
