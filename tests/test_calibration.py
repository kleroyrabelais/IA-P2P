import json

import pytest
import torch

from bench.t073_lan import PROFILE
from p2pinfer.calibration import calibrate, check_split, corpus, verify_dev
from p2pinfer.errors import ProtocolError


def test_split():
    a, b = corpus(0), corpus(1)
    check_split(a, b)
    for overlap in (a, (a[0][:-1] + b"x", *b[1:]), (b[0], *b[:-1])):
        with pytest.raises(ProtocolError):
            check_split(a, overlap)


def test_engine_roundtrip():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = calibrate()
        v = verify_dev(report)
        assert v.passed and v.kl > 0
        assert v.delta_ppl == abs(report["profile"]["raw_ppl"] - report["profile"]["ppl"])
        assert len(v.profile.outliers) == 4
    finally:
        torch.set_num_threads(previous)


def test_binding():
    report = json.loads(PROFILE.read_text(encoding="utf-8"))
    for params in (dict(seed=73), dict(cut=2)):
        with pytest.raises(ProtocolError):
            verify_dev(report, **params)
    report["profile"]["kl"] = 0
    with pytest.raises(ProtocolError):
        verify_dev(report)
