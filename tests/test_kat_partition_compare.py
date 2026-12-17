import hashlib
import json
import struct

import pytest

from bench.kat_partition_cuda import REFERENCES, compare


def test_compare_partition_captures(tmp_path):
    baseline = REFERENCES.parents[1] / "bench/results/kat_partition_rtx5090.json"
    index = json.loads((REFERENCES / "index.json").read_bytes())
    keys = {k: bytes.fromhex(v) for k, v in index["trusted_keys"].items()}
    with pytest.raises(ValueError, match="GPU distincts"):
        compare((baseline, baseline), index, keys)

    sample = json.loads(baseline.read_bytes())
    sample["gpu"] = "synthetic-test-device"
    output = sample["outputs"]["float32"]
    raw = bytearray.fromhex(output["residual_stream_hex"])
    original = struct.unpack_from("<f", raw)[0]
    struct.pack_into("<f", raw, 0, 0.0)
    output["residual_stream_hex"] = raw.hex()
    candidate = tmp_path / "synthetic.json"
    candidate.write_text(json.dumps(sample))
    with pytest.raises(ValueError, match="empreinte"):
        compare((baseline, candidate), index, keys)
    output["residual_stream_sha256"] = hashlib.sha256(raw).hexdigest()
    candidate.write_text(json.dumps(sample))
    result = compare((baseline, candidate), index, keys)["metrics"]
    assert result["float32"]["max_abs"] == abs(original)
    assert result["float32"]["status"] == "outside_cpu_reference"
    assert result["float32"]["proposed_tolerance"] is None
    assert result["bfloat16"]["status"] == "no_noise_observed"
    assert result["bfloat16"]["bitwise_equal"]
    assert result["bfloat16"]["proposed_tolerance"] is None

    struct.pack_into("<f", raw, 0, original + 2**-20)
    output["residual_stream_hex"] = raw.hex()
    output["residual_stream_sha256"] = hashlib.sha256(raw).hexdigest()
    candidate.write_text(json.dumps(sample))
    report = compare((baseline, candidate), index, keys)
    assert report["qualification"] == "not_assessed"
    metrics = report["metrics"]["float32"]
    assert metrics["cpu_max_abs"][0] == 2**-21
    assert not metrics["bitwise_equal"]
    assert metrics["max_abs"] == 2**-20
    assert metrics["p99_abs"] == 0
    assert metrics["proposed_tolerance"] == 2**-19
    assert compare((candidate, baseline), index, keys)["metrics"]["float32"]["cpu_max_abs"] == metrics["cpu_max_abs"][::-1]


@pytest.mark.parametrize("change", ["alias", "runtime", "shape", "duplicate", "nan"])
def test_invalid_capture(tmp_path, change):
    baseline = REFERENCES.parents[1] / "bench/results/kat_partition_rtx5090.json"
    index = json.loads((REFERENCES / "index.json").read_bytes())
    keys = {k: bytes.fromhex(v) for k, v in index["trusted_keys"].items()}
    sample = json.loads(baseline.read_bytes())
    sample["gpu"] = "other"
    output = sample["outputs"]["bfloat16"]
    if change == "alias":
        sample["gpu"] = "  GeForce RTX-5090 "
    elif change == "runtime":
        sample["cuda"] += ".1"
    elif change == "shape":
        output["shape"][0] = 4.0
    elif change == "nan":
        output["residual_stream_hex"] = "c07f" + output["residual_stream_hex"][4:]
        output["residual_stream_sha256"] = hashlib.sha256(bytes.fromhex(output["residual_stream_hex"])).hexdigest()
    data = json.dumps(sample)
    if change == "duplicate":
        data = '{"gpu":"ambiguous",' + data[1:]
    candidate = tmp_path / "candidate.json"
    candidate.write_text(data)
    with pytest.raises(ValueError):
        compare((baseline, candidate), index, keys)
