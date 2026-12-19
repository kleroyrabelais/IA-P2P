import json
from itertools import product

import pytest
import torch

from bench import t084_e8 as bench
from p2pinfer.e8_placement import require_stage
from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.protocol import PrivacyProfile as Profile


@pytest.mark.parametrize("profile", list(Profile))
def test_policy(profile):
    for local, member, approved, sensitive in product((False, True), repeat=4):
        for start, end in [(0, 28), (24, 26), (25, 27), (26, 27), (26, 28)]:
            flags = dict(local=local, member=member, approved=approved, sensitive=sensitive)
            allowed = (member and start >= 25 and end <= 27 and (
                (profile == Profile.PRIVATE and (approved or not sensitive))
                or (profile == Profile.TRUSTED and approved)))
            if local or allowed:
                require_stage(profile, start, end, **flags)
            else:
                with pytest.raises(AdmissionError) as err:
                    require_stage(profile, start, end, **flags)
                assert err.value.code == ErrorCode.E_UNTRUSTED


@pytest.mark.parametrize("bad", [dict(start=True), dict(end=27.0), dict(start=27),
                                  dict(start=-1), dict(end=29), dict(profile=2),
                                  dict(approved=1), dict(local="false"), dict(sensitive=None)])
def test_bad_input(bad):
    args = dict(profile=Profile.PRIVATE, start=25, end=27, local=True,
                member=True, approved=True, sensitive=False)
    with pytest.raises(AdmissionError) as err:
        require_stage(**(args | bad))
    assert err.value.code == (ErrorCode.E_LIMIT if bad in (dict(start=-1), dict(end=29))
                              else ErrorCode.E_MALFORMED)


def test_synthetic_and_metrics(capsys):
    labels = bench.corpus()
    assert labels.unique(dim=0).shape == (48, 4)
    for half in labels.chunk(2):
        assert (half.flatten().bincount() == 4).all()
    scores = bench.measure(torch.eye(24)[labels], torch.eye(24), labels)
    assert all(v == pytest.approx(1) for attack in scores.values() for v in attack.values())
    assert capsys.readouterr() == ("", "")


def test_publication():
    report = json.loads((bench.ROOT / "bench/results/t084_e8_cpu.json").read_text("ascii"))
    assert set(report) == {"manifest_sha256", "torch", "transformers", "seconds", "threads",
                           "corpus", "curve", "remote_curve_indices"}
    assert report["manifest_sha256"] == bench.EXPECTED
    assert report["corpus"] == dict(synthetic=True, seed=84, auxiliary=24, evaluation=24,
                                    length=4, candidates=24, limits=[
                                        "closed_vocabulary", "short_sequences", "no_natural_language",
                                        "semantic_proxy_only", "no_profile_validation"])
    curve = report["curve"]
    assert len(curve) == 29
    assert report["remote_curve_indices"] == bench.profile_curves(curve)
    for i, row in enumerate(curve):
        assert set(row) == {"embedding", "centroid"}
        for scores in row.values():
            assert set(scores) == {"exact", "partial", "semantic_proxy", "attribute"}
            assert all(type(v) is float and 0 <= v <= 1 for v in scores.values())
        assert (max(s["exact"] for s in row.values()) <= .25) == (25 <= i <= 27)
