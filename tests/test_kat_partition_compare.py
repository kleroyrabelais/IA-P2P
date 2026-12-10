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
    assert result["float32"] == {"max_abs": abs(original), "proposed_tolerance": 2 * abs(original)}
    assert result["bfloat16"] == {"max_abs": 0, "proposed_tolerance": 0}
