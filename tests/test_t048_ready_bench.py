"""T-048 : logique du banc de mise en service, testée sur CPU sans GPU."""

import hashlib
import json
import math
import os

import pytest

from bench.m1_common import dump_compact
from bench.t048_time_to_ready import (NOT_EVALUATED, PacedSource, PurgeRefused, classify_cold, cold_copy_files,
                                      layer_groups,
                                      main, paced_download, pick_range, purge_standby, range_bytes, range_files,
                                      range_names, read_safetensors_header, summary, unbuffered_read, verdict)
from p2pinfer.errors import AdmissionError

windows = pytest.mark.skipif(os.name != "nt", reason="lecture non bufferisée : Windows seulement")


@windows
@pytest.mark.parametrize("length", [None, 5000, 4096, 1])
def test_unbuffered_read_alignment_and_partial_last_block(tmp_path, length):
    data = os.urandom(3 * 4096 + 100)
    p = tmp_path / "f.bin"
    p.write_bytes(data)
    h = hashlib.sha256()
    n, dt = unbuffered_read(p, length, block=8192, hasher=h)
    want = len(data) if length is None else length
    assert n == want and dt >= 0
    assert h.hexdigest() == hashlib.sha256(data[:want]).hexdigest()


def test_unbuffered_read_refuses_unaligned_block(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"x")
    with pytest.raises((ValueError, NotImplementedError)):
        unbuffered_read(p, block=1000)


def test_paced_loopback_rate_and_exact_bytes(tmp_path):
    data = os.urandom(2 * 1024 * 1024)
    src = tmp_path / "src.bin"
    src.write_bytes(data)
    rate = 80e6
    with PacedSource(src, len(data), rate) as url:
        d = paced_download(url, tmp_path / "dst.bin", probe_bytes=256 * 1024)
    assert d["bytes"] == len(data)
    assert (tmp_path / "dst.bin").read_bytes() == data
    assert d["sha256"] == hashlib.sha256(data).hexdigest()
    measured = d["bytes"] * 8 / d["total_s"]
    # Le seau à jetons interdit de dépasser le nominal (+ un bloc) ; plus lent possible sous charge CPU
    # (suite de tests parallèle), d'où une borne basse plus large que les ±25 % de la recette réelle.
    assert 0.5 <= measured / rate <= 1.25


def test_paced_source_refuses_bad_rate(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    with pytest.raises(AdmissionError):
        PacedSource(p, 3, math.nan)
    with pytest.raises(ValueError):
        PacedSource(p, 4, 1e6)


def test_cold_classifier_threshold():
    assert classify_cold(1.2e9, 1e9) == "froid"
    assert classify_cold(1.0e9, 1e9) == "froid"
    assert classify_cold(1.21e9, 1e9) == "cache chaud suspect"
    with pytest.raises(AdmissionError):
        classify_cold(0, 1e9)


def _fake_shard(path, tensors):
    header, off = {"__metadata__": {"format": "pt"}}, 0
    for name, n in tensors:
        header[name] = {"dtype": "BF16", "shape": [n // 2], "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(off))


def _fake_model(tmp_path, n_layers=4):
    _fake_shard(tmp_path / "a.safetensors", [("model.embed_tokens.weight", 1000)] +
                [(f"model.layers.{i}.mlp.weight", 100) for i in range(2)])
    _fake_shard(tmp_path / "b.safetensors", [(f"model.layers.{i}.mlp.weight", 100) for i in range(2, n_layers)] +
                [("model.norm.weight", 10), ("lm_head.weight", 1000)])
    return layer_groups({f: read_safetensors_header(tmp_path / f) for f in ("a.safetensors", "b.safetensors")},
                        n_layers)


def test_range_choice_from_safetensors_headers(tmp_path):
    g = _fake_model(tmp_path)
    assert g["embed"] == 1000 and g["head"] == 1010 and g["layers"] == [100] * 4
    assert range_bytes(g, 0, 4) == 1000 + 400 + 1010
    assert range_bytes(g, 0, 2) == 1200
    assert range_bytes(g, 1, 3) == 200
    assert range_files(g, 0, 2) == ["a.safetensors"]
    assert range_files(g, 0, 4) == ["a.safetensors", "b.safetensors"]
    assert [n for _, n in range_names(g, 0, 1)] == ["model.embed_tokens.weight", "model.layers.0.mlp.weight"]
    assert pick_range(g, 1250) == (0, 2)
    assert pick_range(g, 10**9) == (0, 4)
    with pytest.raises(ValueError):
        range_bytes(g, 2, 2)


def test_header_refuses_bad_offsets_and_unknown_tensors(tmp_path):
    p = tmp_path / "bad.safetensors"
    raw = json.dumps({"x": {"data_offsets": [0, 99]}}).encode()
    p.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(10))
    with pytest.raises(ValueError):
        read_safetensors_header(p)
    p.write_bytes((10**12).to_bytes(8, "little") + b"{}")
    with pytest.raises(ValueError):
        read_safetensors_header(p)
    _fake_shard(p, [("vision.weight", 4)])
    with pytest.raises(ValueError):
        layer_groups({"bad": read_safetensors_header(p)}, 2)


def test_report_is_compact_finite_and_token_free():
    s = summary([1.0, 2.0, 3.0, 4.0])
    assert s == {"n": 4, "median": 2.5, "min": 1.0, "max": 4.0, "iqr": 1.5}
    report = {"task": "T-048", "x": [{"total_s": s, "median": verdict(1.1, 1.0)} for _ in range(60)],
              "not_evaluated": NOT_EVALUATED}
    text = dump_compact(report)
    assert len(text.encode()) < 50_000
    low = text.lower()
    assert "token" not in low and "prompt" not in low and "activation" not in low
    assert verdict(1.26, 1.0)["verdict"] == "hors tolérance"
    with pytest.raises(ValueError):
        summary([math.nan])


def test_purge_standby_refused_without_rights():
    with pytest.raises(PurgeRefused, match="administrateur"):
        purge_standby(admin_check=lambda: False, nt_call=lambda: 0)
    with pytest.raises(PurgeRefused, match="0xc0000061"):
        purge_standby(admin_check=lambda: True, nt_call=lambda: -1073741727)
    purge_standby(admin_check=lambda: True, nt_call=lambda: 0)


def test_cli_refuses_purge_without_admin(monkeypatch, tmp_path, capsys):
    import bench.t048_time_to_ready as b

    monkeypatch.setattr(b, "is_admin", lambda: False)
    with pytest.raises(SystemExit) as e:
        main([str(tmp_path), "--purge-standby", "--scratch", str(tmp_path / "s")])
    assert e.value.code == 2
    assert "E_UNSUPPORTED" in capsys.readouterr().err


def test_cpu_loader_reads_range_bytes_and_probe_split(tmp_path):
    from bench.t048_time_to_ready import cpu_load, probe_rest_verdict

    g = _fake_model(tmp_path)
    r = cpu_load(tmp_path, range_names(g, 0, 4), probe_bytes=1050)
    assert r["bytes"] == range_bytes(g, 0, 4)
    assert r["probe_bytes"] == 1100 and r["probe_s"] is not None and r["total_s"] >= r["probe_s"]
    v = probe_rest_verdict({"bytes": 300, "probe_bytes": 100, "probe_s": 1.0, "total_s": 3.0})
    assert v["estimated_s"] == pytest.approx(2.0) and v["verdict"] == "conforme"
    with pytest.raises(ValueError):
        probe_rest_verdict({"bytes": 100, "probe_bytes": 100, "probe_s": 1.0, "total_s": 1.0})


def test_cold_copy_holds_every_shard_and_config():
    shards = [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
    files = cold_copy_files(shards[:3], shards)
    assert files[:4] == shards and "config.json" in files
    with pytest.raises(ValueError):
        cold_copy_files(["autre.safetensors"], shards)


def _comp(spawn, imp, cuda, verify, load, warm, n=3):
    mk = lambda m: {"n": n, "median": m, "min": m, "max": m, "iqr": 0.0}  # noqa: E731
    return {"spawn_s": mk(spawn), "import_s": mk(imp), "cuda_init_s": mk(cuda), "verify_s": mk(verify),
            "load_s": mk(load), "warmup_s": mk(warm)}


def test_component_errors_expose_compensation():
    from bench.t048_time_to_ready import component_errors

    est = {"download_s": 0.0, "verify_s": 0.0, "disk_to_device_s": 4.0, "init_s": 6.0, "warmup_s": 0.3,
           "total_s": 10.3}
    c = component_errors(est, _comp(0.1, 4.7, 0.2, 0.0, 5.0, 0.3))
    assert "verify" not in c  # absente des deux côtés
    assert c["init"]["error_s"] == pytest.approx(1.0) and c["init"]["verdict"] == "conforme"
    assert c["load"]["rel_error"] == pytest.approx(-0.2)
    assert c["compensation"]["opposite_signs"] is True
    assert c["compensation"]["net_error_s"] == pytest.approx(0.0, abs=1e-9)
    assert c["compensation"]["sum_abs_error_s"] == pytest.approx(2.0)


def test_loader_band_and_rerate_are_consistent():
    from bench.t048_time_to_ready import extremes_verdict, loader_rate_band, rerate_estimate

    nb = 10 * 10 ** 9
    est = {"download_s": 0.0, "verify_s": 0.0, "init_s": 5.0, "warmup_s": 0.0,
           "disk_to_device_s": nb / 2e9 + nb / 20e9}
    est["total_s"] = 5.0 + est["disk_to_device_s"]
    band = loader_rate_band(est, 10.0, nb, 2e9)
    # total = 5 + 0,5 + nb/r ∈ [7,5 ; 12,5] ⇔ r ∈ [nb/7 ; nb/2]
    assert band["min_Bps"] == pytest.approx(nb / 7) and band["max_Bps"] == pytest.approx(nb / 2)
    for r in (band["min_Bps"], band["max_Bps"]):
        assert abs(rerate_estimate(est, nb, 2e9, r)["total_s"] - 10.0) == pytest.approx(2.5)
    assert loader_rate_band(est, 4.0, nb, 2e9)["max_Bps"] is None  # aucune borne haute
    tot3 = {"n": 3, "median": 10.0, "min": 9.0, "max": 14.0}
    assert extremes_verdict(10.0, tot3) == {"min_within": True, "max_within": False, "runs_within_tolerance": 2}
    assert "runs_within_tolerance" not in extremes_verdict(10.0, dict(tot3, n=10))


def test_loader_rates_refuse_missing_or_bad_report():
    from bench.t048_time_to_ready import loader_rates

    ok = {"cpu_disk": {"cold": {"loader_Bps_median": 2e9}, "warm": {"loader_Bps_median": 6e9}}}
    assert loader_rates(ok) == {"cold": 2e9, "warm": 6e9}
    with pytest.raises(ValueError):
        loader_rates({"cpu_disk": {"cold": {}}})
    with pytest.raises(Exception):
        loader_rates({"cpu_disk": {"cold": {"loader_Bps_median": -1.0}, "warm": {"loader_Bps_median": 6e9}}})


def test_reanalysis_of_published_report_is_compact_and_token_free():
    from pathlib import Path

    from bench.t048_reanalyze import reanalyze

    res = Path(__file__).resolve().parents[1] / "bench" / "results"
    gpu = json.loads((res / "t048_ready_rtx5090_win11.json").read_text(encoding="utf-8"))
    cpu = json.loads((res / "t048_ready_cpu_win11.json").read_text(encoding="utf-8"))
    out = reanalyze(gpu, cpu, "cpu")
    text = dump_compact(out)
    assert len(text.encode()) < 50_000
    low = text.lower()
    assert "token" not in low and "prompt" not in low and "activation" not in low
    cold = {(r["scenario"], r["range_key"]): r for r in out["scenarios"]}
    # constat de la revue : à froid, B charge à −22 % (dans ±25 %) et l'init calibrée surestime de ~+21 %
    assert cold[("froid_copie", "slo")]["load_component_B"]["verdict"] == "conforme"
    assert cold[("tiede", "slo")]["load_component_B"]["verdict"] == "hors tolérance"
    assert cold[("froid_copie", "slo")]["init"]["rel_error"] > 0.15
