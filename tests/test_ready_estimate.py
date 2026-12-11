"""T-048 : estimateur T_ready (CDC v8 §6.5, v9 §3.2 et §16.2)."""

import math

import pytest

from p2pinfer.errors import AdmissionError, ErrorCode
from p2pinfer.ready import (PartitionState, ReadyRates, disk_to_device_s, estimate_t_ready, relative_error,
                            within_tolerance)

S = PartitionState


def rates(**kw):
    base = dict(verify_Bps=2e9, disk_Bps=2.5e9, h2d_Bps=10e9, init_s=3.0, warmup_s=0.5, net_bps=1e8)
    base.update(kw)
    return ReadyRates(**base)


def test_cdc_6_5_orders_of_magnitude():
    e = estimate_t_ready(10 * 10**9, S.ABSENT, rates(net_bps=1e8))
    assert e.download_s == pytest.approx(800.0)  # ≈ 13 min
    assert estimate_t_ready(40 * 10**9, S.ABSENT, rates()).download_s == pytest.approx(3200.0)  # ≈ 53 min
    assert estimate_t_ready(10 * 10**9, S.ABSENT, rates(net_bps=1e9)).download_s == pytest.approx(80.0)
    # 10 Go sur NVMe à 2,5 Go/s ≈ 4 s (H2D supposée instantanée en mode recouvrant)
    r = rates(disk_Bps=2.5e9, h2d_Bps=1e15, model="overlap")
    assert disk_to_device_s(10 * 10**9, r) == pytest.approx(4.0)


def test_components_by_state():
    r = rates()
    n = 10**9
    absent = estimate_t_ready(n, S.ABSENT, r)
    assert absent.download_s == pytest.approx(80.0)
    assert absent.verify_s == pytest.approx(0.5)
    assert absent.disk_to_device_s == pytest.approx(0.4 + 0.1)
    assert (absent.init_s, absent.warmup_s) == (3.0, 0.5)
    assert absent.total_s == pytest.approx(80 + 0.5 + 0.5 + 3 + 0.5)
    cached = estimate_t_ready(n, S.EN_CACHE, r)
    assert cached.download_s == 0 and cached.verify_s == 0
    assert cached.total_s == pytest.approx(0.5 + 3 + 0.5)
    rever = estimate_t_ready(n, S.EN_CACHE, r, reverify=True, verify_bytes=2 * n)
    assert rever.verify_s == pytest.approx(1.0)
    assert estimate_t_ready(n, S.CHARGE, r).total_s == 0
    assert estimate_t_ready(n, S.CHARGE, r, warmup_loaded=True).total_s == 0.5
    assert estimate_t_ready(n, S.ACTIF, r, warmup_loaded=True).total_s == 0
    d = cached.as_dict()
    assert d["state"] == "EN_CACHE" and d["total_s"] == pytest.approx(cached.total_s)


def test_cached_without_network_rate_is_fine_absent_is_refused():
    r = rates(net_bps=None)
    assert estimate_t_ready(10, S.EN_CACHE, r).download_s == 0
    with pytest.raises(AdmissionError) as e:
        estimate_t_ready(10, S.ABSENT, r)
    assert e.value.code == ErrorCode.E_MALFORMED


def test_serial_and_overlap_models():
    n = 10**9
    assert disk_to_device_s(n, rates(disk_Bps=1e9, h2d_Bps=4e9)) == pytest.approx(1.25)
    assert disk_to_device_s(n, rates(disk_Bps=1e9, h2d_Bps=4e9, model="overlap")) == pytest.approx(1.0)
    assert disk_to_device_s(n, rates(disk_Bps=8e9, h2d_Bps=4e9, model="overlap")) == pytest.approx(0.25)
    with pytest.raises(AdmissionError) as e:
        rates(model="parallel")
    assert e.value.code == ErrorCode.E_UNSUPPORTED


def test_tolerance_bounds():
    assert within_tolerance(125.0, 100.0)
    assert within_tolerance(75.0, 100.0)
    assert within_tolerance(1.25, 1.0)
    assert not within_tolerance(125.01, 100.0)
    assert not within_tolerance(74.99, 100.0)
    assert within_tolerance(110.0, 100.0, tol=0.1)
    assert not within_tolerance(111.0, 100.0, tol=0.1)
    assert relative_error(80.0, 100.0) == pytest.approx(-0.2)


@pytest.mark.parametrize("field,value,code", [
    ("disk_Bps", math.nan, ErrorCode.E_LIMIT), ("disk_Bps", 0, ErrorCode.E_LIMIT),
    ("h2d_Bps", -1.0, ErrorCode.E_LIMIT), ("verify_Bps", True, ErrorCode.E_MALFORMED),
    ("verify_Bps", "1e9", ErrorCode.E_MALFORMED), ("net_bps", math.inf, ErrorCode.E_LIMIT),
    ("net_bps", 0.0, ErrorCode.E_LIMIT), ("init_s", -0.1, ErrorCode.E_LIMIT),
    ("warmup_s", math.nan, ErrorCode.E_LIMIT), ("init_s", False, ErrorCode.E_MALFORMED),
    ("init_s", 1e12, ErrorCode.E_LIMIT),
])
def test_rates_refuse_bad_inputs(field, value, code):
    with pytest.raises(AdmissionError) as e:
        rates(**{field: value})
    assert e.value.code == code


@pytest.mark.parametrize("kw,code", [
    (dict(size_bytes=-1), ErrorCode.E_LIMIT), (dict(size_bytes=True), ErrorCode.E_MALFORMED),
    (dict(size_bytes=1.5), ErrorCode.E_MALFORMED), (dict(size_bytes=1 << 60), ErrorCode.E_LIMIT),
    (dict(state="ABSENT"), ErrorCode.E_MALFORMED), (dict(reverify=1), ErrorCode.E_MALFORMED),
    (dict(verify_bytes=-5), ErrorCode.E_LIMIT),
])
def test_estimate_refuses_bad_inputs(kw, code):
    args = dict(size_bytes=10, state=S.EN_CACHE)
    args.update(kw)
    extra = {k: args.pop(k) for k in ("reverify", "verify_bytes") if k in args}
    with pytest.raises(AdmissionError) as e:
        estimate_t_ready(args["size_bytes"], args["state"], rates(), **extra)
    assert e.value.code == code


@pytest.mark.parametrize("est,mes,tol,code", [
    (1.0, 0.0, 0.25, ErrorCode.E_LIMIT), (math.nan, 1.0, 0.25, ErrorCode.E_LIMIT),
    (1.0, 1.0, 0.0, ErrorCode.E_LIMIT), (1.0, 1.0, 2.0, ErrorCode.E_LIMIT),
    (True, 1.0, 0.25, ErrorCode.E_MALFORMED), (-1.0, 1.0, 0.25, ErrorCode.E_LIMIT),
])
def test_tolerance_refuses_bad_inputs(est, mes, tol, code):
    with pytest.raises(AdmissionError) as e:
        within_tolerance(est, mes, tol)
    assert e.value.code == code


@pytest.mark.parametrize("disk, net", [(5e-324, 5e-324), (1e-3, 1e9), (1e9, 1e-3)])
def test_computed_durations_never_infinite_or_absurd(disk, net):
    """Des débits minuscules ou dénormalisés donnent un refus E_LIMIT, jamais inf (§0.4, §7.6)."""
    rates = ReadyRates(disk_Bps=disk, h2d_Bps=1e9, verify_Bps=1e9, net_bps=net, init_s=1.0, warmup_s=0.1)
    with pytest.raises(AdmissionError) as e:
        estimate_t_ready(10**10, PartitionState.ABSENT, rates)
    assert e.value.code is ErrorCode.E_LIMIT
