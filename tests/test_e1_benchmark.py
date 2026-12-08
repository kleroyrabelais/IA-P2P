import numpy as np

from bench.e1_itl_baseline import statistics


def test_itl_statistics_include_every_decode_interval():
    runs = [[1., 2.], [3., 10.]]
    stats = statistics(runs, 42)
    assert stats["median_ms"] == 2.5
    assert stats["p95_ms"] == np.percentile(runs, 95)
    assert stats["iqr_ms"] == np.subtract(*np.percentile(runs, [75, 25]))
    assert stats["runs_ms"] == runs
    assert stats["median_ci95_ms"][0] <= 2.5 <= stats["median_ci95_ms"][1]
    assert not stats["stable"]
