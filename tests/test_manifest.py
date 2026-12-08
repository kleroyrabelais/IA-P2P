"""Tests du manifeste signé et du Merkle (T-012, CDC §6.3, §6.4, §2.7)."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from p2pinfer.errors import ErrorCode, ManifestError
from p2pinfer import manifest as mf

ROOT = Path(__file__).resolve().parents[1]
VEC_DIR = ROOT / "conformance" / "manifests"
NOW = datetime(2027, 1, 1, tzinfo=timezone.utc)


def _load_gen():
    spec = importlib.util.spec_from_file_location("gen_manifests", ROOT / "conformance" / "gen_manifests.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen = _load_gen()
KEYS = {gen.TEST_ONLY_KEY_ID: bytes.fromhex(gen.public_hex(gen.TEST_ONLY_KEY_SEED))}


def signed(m=None):
    return mf.sign_manifest(m or gen.base_manifest(), gen.TEST_ONLY_KEY_SEED, gen.TEST_ONLY_KEY_ID)


def code_of(fn) -> ErrorCode:
    with pytest.raises(ManifestError) as ei:
        fn()
    return ei.value.code


def verify(m, revoked=(), now=NOW):
    return mf.verify_manifest(m, KEYS, revoked, now)


def resign_mutated(fn):
    m = gen.base_manifest()
    fn(m)
    return mf.sign_manifest(m, gen.TEST_ONLY_KEY_SEED, gen.TEST_ONLY_KEY_ID, validate=False)


# ----------------------------------------------------------------- canonique / signature


def test_valid_manifest_passes_and_returns_fingerprint():
    m = signed()
    fp = verify(m)
    assert fp == mf.manifest_fingerprint(m) == hashlib.sha256(mf.canonical_bytes(m)).hexdigest()


def test_canonical_form_sorted_compact_and_excludes_signatures():
    m = signed()
    raw = mf.canonical_bytes(m)
    assert b'"signatures"' not in raw and b", " not in raw and b": " not in raw
    assert raw.startswith(b'{"activation_compression":')  # clés triées
    assert json.loads(raw) == {k: v for k, v in m.items() if k != "signatures"}
    reordered = dict(reversed(list(m.items())))
    assert mf.canonical_bytes(reordered) == raw
    assert mf.manifest_fingerprint(gen.base_manifest()) == mf.manifest_fingerprint(m)


def test_canonical_rejects_nan():
    m = gen.base_manifest()
    m["architecture"]["rope_theta"] = float("nan")
    assert code_of(lambda: mf.canonical_bytes(m)) == ErrorCode.E_MALFORMED


def test_tampered_field_fails_signature():
    m = signed()
    m["model_revision"] = "rev-0002"
    assert code_of(lambda: verify(m)) == ErrorCode.E_MANIFEST_MISMATCH


def test_tampered_signature_bytes_fail():
    m = signed()
    sig = bytearray(__import__("base64").b64decode(m["signatures"][0]["signature"]))
    sig[0] ^= 1
    m["signatures"][0]["signature"] = __import__("base64").b64encode(bytes(sig)).decode()
    assert code_of(lambda: verify(m)) == ErrorCode.E_MANIFEST_MISMATCH


def test_untrusted_key_fails():
    m = mf.sign_manifest(gen.base_manifest(), Ed25519PrivateKey.generate(), "someone-else")
    assert code_of(lambda: verify(m)) == ErrorCode.E_UNTRUSTED
    assert code_of(lambda: mf.verify_manifest(signed(), {}, (), NOW)) == ErrorCode.E_UNTRUSTED


def test_unknown_extra_signature_ignored_when_trusted_one_valid():
    m = mf.sign_manifest(signed(), Ed25519PrivateKey.generate(), "other-key")
    assert len(m["signatures"]) == 2
    verify(m)


def test_resign_replaces_same_key_id():
    m = mf.sign_manifest(signed(), gen.TEST_ONLY_KEY_SEED, gen.TEST_ONLY_KEY_ID)
    assert len(m["signatures"]) == 1


def test_duplicate_key_id_rejected():
    m = signed()
    m["signatures"].append(dict(m["signatures"][0]))
    assert code_of(lambda: verify(m)) == ErrorCode.E_MALFORMED


def test_expired_and_not_yet_valid_fail():
    m = signed()
    assert code_of(lambda: verify(m, now=datetime(2027, 12, 1, tzinfo=timezone.utc))) == ErrorCode.E_UNTRUSTED
    assert code_of(lambda: verify(m, now=datetime(2026, 11, 1, tzinfo=timezone.utc))) == ErrorCode.E_UNTRUSTED


def test_naive_now_refused():
    assert code_of(lambda: verify(signed(), now=datetime(2027, 1, 1))) == ErrorCode.E_INTERNAL


def test_revoked_fails_by_fingerprint_and_model_revision():
    m = signed()
    fp = mf.manifest_fingerprint(m)
    for rid in (fp, "sha256:" + fp, "test-publisher/tiny-dense-4l@rev-0001"):
        assert code_of(lambda: verify(m, revoked={rid})) == ErrorCode.E_UNTRUSTED
    verify(m, revoked={"other/model@rev"})


def test_sign_validates_by_default():
    m = gen.base_manifest()
    m["partitions"][2]["layer_range"] = [3, 4]
    assert code_of(lambda: mf.sign_manifest(m, gen.TEST_ONLY_KEY_SEED, "k")) == ErrorCode.E_MALFORMED


def test_bad_private_key_refused():
    assert code_of(lambda: mf.sign_manifest(gen.base_manifest(), b"short", "k")) == ErrorCode.E_UNTRUSTED


# ----------------------------------------------------------------- sémantique


@pytest.mark.parametrize("rng", [[3, 4], [1, 4], [2, 2], [4, 2], [2, 5]])
def test_layer_gap_overlap_inverted_beyond_fail(rng):
    def mut(m):
        m["partitions"][2]["layer_range"] = rng
    assert code_of(lambda: verify(resign_mutated(mut))) == ErrorCode.E_MALFORMED


def test_layer_tiling_missing_tail():
    def mut(m):
        m["architecture"]["layers"] = 5
    assert code_of(lambda: verify(resign_mutated(mut))) == ErrorCode.E_MALFORMED


def test_partitions_unordered_still_tile():
    def mut(m):
        m["partitions"] = list(reversed(m["partitions"]))
    verify(resign_mutated(mut))


@pytest.mark.parametrize("where", [
    lambda m: m.__setitem__("trust_remote_code", False),
    lambda m: m["license"].__setitem__("Trust-Remote-Code", True),
    lambda m: m["tensors"][1]["quantization"]["params"].__setitem__("trust_remote_code", 1),
])
def test_trust_remote_code_rejected_anywhere(where):
    m = gen.base_manifest()
    where(m)
    assert code_of(lambda: mf.validate_manifest(m)) == ErrorCode.E_MALFORMED


def test_boundary_mismatch_fails():
    def mut(m):
        m["partitions"][3]["boundary_in"][0]["dtype"] = "f16"
    assert code_of(lambda: verify(resign_mutated(mut))) == ErrorCode.E_MALFORMED


def _add_side(shape, dtype="bf16"):
    def mut(m):
        for p in m["partitions"]:
            for k in ("boundary_in", "boundary_out"):
                if k in p:
                    p[k].append({"name": "side_x", "shape": shape, "dtype": dtype, "role": "side"})
    return mut


def test_side_tensor_within_25_percent_accepted():
    # principal : 64 × 16 bits = 1024 ; position 64 bits ; annexe 12 × 16 = 192 → 256 = 25 %
    verify(resign_mutated(_add_side(["tokens", 12])))


@pytest.mark.parametrize("shape", [["tokens", 13], ["tokens", "tokens"], ["tokens", "seq", 1], [64]])
def test_side_tensor_too_large_or_unbounded_fails(shape):
    assert code_of(lambda: verify(resign_mutated(_add_side(shape)))) == ErrorCode.E_MALFORMED


def test_main_boundary_dtype_must_be_native():
    def mut(m):
        m["runtime_compatibility"][0]["native_boundary_dtype"] = "f16"
    assert code_of(lambda: verify(resign_mutated(mut))) == ErrorCode.E_MALFORMED


@pytest.mark.parametrize("mut", [
    lambda m: m["architecture"].update(family="transformer"),
    lambda m: m["architecture"].update(layers=True),
    lambda m: m.update(manifest_schema_version=2),
    lambda m: m["storage"].update(container_format="pickle"),
    lambda m: m["tokenizer"]["chat_template"].update(kind="jinja"),
    lambda m: m.pop("license"),
    lambda m: m["partitions"][0].update(layer_range=[0, 1]),
    lambda m: m["partitions"][0].pop("boundary_out"),
    lambda m: m["tensors"][0].update(partition_id="nope"),
    lambda m: m["partitions"][1].update(depends_on=["block-0000-0002"]),
    lambda m: m["partitions"].append(copy.deepcopy(m["partitions"][0])),
    lambda m: m["activation_compression"].update(outlier_channels=[64]),
    lambda m: m.update(expires_at="2026-11-01T00:00:00Z"),
    lambda m: m.update(expires_at="2027-13-01T00:00:00Z"),
    lambda m: m["partitions"][1].update(merkle_root="sha256:" + "0" * 64),
])
def test_semantic_and_schema_rejections(mut):
    m = gen.base_manifest()
    mut(m)
    m = mf.sign_manifest(m, gen.TEST_ONLY_KEY_SEED, gen.TEST_ONLY_KEY_ID, validate=False)
    assert code_of(lambda: verify(m)) == ErrorCode.E_MALFORMED


def test_non_object_and_deep_nesting_rejected():
    assert code_of(lambda: mf.validate_manifest([1])) == ErrorCode.E_MALFORMED
    deep: dict = {}
    cur = deep
    for _ in range(100):
        cur["a"] = {}
        cur = cur["a"]
    assert code_of(lambda: mf.validate_manifest(deep)) == ErrorCode.E_MALFORMED


# ----------------------------------------------------------------- chargement JSON


def test_load_manifest_guards():
    assert code_of(lambda: mf.load_manifest(b'{"a":1,"a":2}')) == ErrorCode.E_MALFORMED
    assert code_of(lambda: mf.load_manifest(b'{"a":NaN}')) == ErrorCode.E_MALFORMED
    assert code_of(lambda: mf.load_manifest(b"[]")) == ErrorCode.E_MALFORMED
    assert code_of(lambda: mf.load_manifest(b"\xff")) == ErrorCode.E_MALFORMED
    assert code_of(lambda: mf.load_manifest(b"[" * 100000)) == ErrorCode.E_MALFORMED
    assert code_of(lambda: mf.load_manifest(b" " * 11, max_bytes=10)) == ErrorCode.E_LIMIT


# ----------------------------------------------------------------- Merkle


def _node(a: str, b: str) -> str:
    return "sha256:" + hashlib.sha256(b"\x01" + bytes.fromhex(a[7:]) + bytes.fromhex(b[7:])).hexdigest()


def test_merkle_odd_node_is_promoted():
    data = gen.pattern_bytes(5000, 0)
    h = mf.chunk_hashes(data, 1024)
    assert len(h) == 5 and h[0] == "sha256:" + hashlib.sha256(data[:1024]).hexdigest()
    expected = _node(_node(_node(h[0], h[1]), _node(h[2], h[3])), h[4])
    assert mf.merkle_root(h) == expected
    assert mf.merkle_root(h[:1]) == h[0]
    assert mf.merkle_root(h[:3]) == _node(_node(h[0], h[1]), h[2])
    assert mf.merkle_root(h + [h[4]]) != mf.merkle_root(h)  # pas de duplication implicite


def test_merkle_rejects_empty_and_bad_hashes():
    assert code_of(lambda: mf.merkle_root([])) == ErrorCode.E_MALFORMED
    assert code_of(lambda: mf.merkle_root(["md5:00"])) == ErrorCode.E_MALFORMED
    assert code_of(lambda: mf.chunk_hashes(b"", 1024)) == ErrorCode.E_MALFORMED
    assert code_of(lambda: mf.chunk_hashes(b"x", 0)) == ErrorCode.E_MALFORMED


def test_default_chunk_size_is_4_mib():
    assert mf.DEFAULT_CHUNK_SIZE == 4 * 1024 * 1024
    assert len(mf.chunk_hashes(b"\0" * (4 * 1024 * 1024 + 1))) == 2


def test_verify_chunk_detects_tamper_and_length():
    m = gen.base_manifest()
    p = m["partitions"][1]
    data = gen.pattern_bytes(p["size_bytes"], 1)
    for i in range(len(p["chunk_hashes"])):
        mf.verify_partition_chunk(p, i, data[i * 1024:(i + 1) * 1024])
    bad = bytearray(data[:1024])
    bad[10] ^= 0xFF
    assert code_of(lambda: mf.verify_chunk(0, bytes(bad), p["chunk_hashes"])) == ErrorCode.E_MANIFEST_MISMATCH
    assert code_of(lambda: mf.verify_partition_chunk(p, 2, data[2048:2049])) == ErrorCode.E_MANIFEST_MISMATCH
    assert code_of(lambda: mf.verify_chunk(3, data[:1024], p["chunk_hashes"])) == ErrorCode.E_MALFORMED
    assert code_of(lambda: mf.verify_chunk(-1, data[:1024], p["chunk_hashes"])) == ErrorCode.E_MALFORMED
    assert mf.expected_chunk_len(p, 2) == 2500 - 2048


def test_verify_file_against_partition(tmp_path):
    p = gen.base_manifest()["partitions"][2]
    data = gen.pattern_bytes(p["size_bytes"], 2)
    f = tmp_path / "part.bin"
    f.write_bytes(data)
    mf.verify_file_against_partition(f, p)
    assert mf.file_chunk_hashes(f, 1024) == p["chunk_hashes"]

    tampered = bytearray(data)
    tampered[-1] ^= 1
    f.write_bytes(bytes(tampered))
    assert code_of(lambda: mf.verify_file_against_partition(f, p)) == ErrorCode.E_MANIFEST_MISMATCH
    f.write_bytes(data + b"\0")
    assert code_of(lambda: mf.verify_file_against_partition(f, p)) == ErrorCode.E_MANIFEST_MISMATCH
    f.write_bytes(data)
    q = dict(p, merkle_root="sha256:" + "1" * 64)
    assert code_of(lambda: mf.verify_file_against_partition(f, q)) == ErrorCode.E_MANIFEST_MISMATCH


# ----------------------------------------------------------------- conformité


INDEX = json.loads((VEC_DIR / "index.json").read_text(encoding="utf-8"))


def test_index_covers_required_cases():
    expects = {c["expect"] for c in INDEX["cases"]}
    assert {"ok", "E_MANIFEST_MISMATCH", "E_UNTRUSTED", "E_MALFORMED"} <= expects
    assert INDEX["trusted_keys"] == {k: v.hex() for k, v in KEYS.items()}


@pytest.mark.parametrize("case", INDEX["cases"], ids=lambda c: c["file"])
def test_conformance_vector(case):
    m = mf.load_manifest((VEC_DIR / case["file"]).read_bytes())
    now = datetime.strptime(INDEX["now"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    keys = {k: bytes.fromhex(v) for k, v in INDEX["trusted_keys"].items()}
    if case["expect"] == "ok":
        assert mf.verify_manifest(m, keys, case["revoked_ids"], now) == mf.manifest_fingerprint(m)
    else:
        with pytest.raises(ManifestError) as ei:
            mf.verify_manifest(m, keys, case["revoked_ids"], now)
        assert ei.value.code.value == case["expect"]


@pytest.mark.parametrize("vec", INDEX["merkle_vectors"], ids=lambda v: f"{v['data_len']}")
def test_merkle_vectors(vec):
    data = gen.pattern_bytes(vec["data_len"], vec["pattern_k"])
    assert mf.chunk_hashes(data, vec["chunk_size"]) == vec["chunk_hashes"]
    assert mf.merkle_root(vec["chunk_hashes"]) == vec["merkle_root"]


def test_generator_is_deterministic_and_matches_committed_vectors():
    rendered = gen.render()
    assert rendered == gen.render()
    on_disk = {p.name for p in VEC_DIR.glob("*.json")}
    assert on_disk == set(rendered)
    for name, data in rendered.items():
        assert (VEC_DIR / name).read_bytes() == data, name


# ----------------------------------------------------------------- régressions (revue T-012)


@pytest.mark.parametrize("mut", [
    lambda m: m["architecture"].update(layers=float(m["architecture"]["layers"])),
    lambda m: m["partitions"][0].update(chunk_size=float(m["partitions"][0]["chunk_size"])),
    lambda m: m["partitions"][1].update(layer_range=[0.0, 2]),
], ids=["layers_float", "chunk_size_float", "layer_range_float"])
def test_integral_float_refused_as_integer(mut):
    # 10.0 n'est pas un entier : pas de cast silencieux, pas d'ambiguïté canonique
    assert code_of(lambda: verify(resign_mutated(mut))) == ErrorCode.E_MALFORMED


@pytest.mark.parametrize("mut", [
    lambda m: m.update(model_id=m["model_id"] + "\n"),
    lambda m: m["partitions"][0].update(tensor_set_hash=m["partitions"][0]["tensor_set_hash"] + "\n"),
    lambda m: m["license"].update(id="MIT\x00"),
    lambda m: m["tensors"][0]["quantization"].update(params={"a\n": 1}),
], ids=["model_id_nl", "hash_nl", "nul", "key_nl"])
def test_control_characters_refused(mut):
    # le « $ » des motifs JSON Schema accepte un \n final avec re.search
    assert code_of(lambda: verify(resign_mutated(mut))) == ErrorCode.E_MALFORMED


def test_dependency_cycle_refused():
    def mut(m):
        a, b = m["partitions"][1], m["partitions"][2]
        a["depends_on"] = [b["partition_id"]]
        b["depends_on"] = [a["partition_id"]]
    assert code_of(lambda: verify(resign_mutated(mut))) == ErrorCode.E_MALFORMED


def test_acyclic_dependencies_accepted():
    m = gen.base_manifest()
    m["partitions"][2]["depends_on"] = [m["partitions"][1]["partition_id"], "embedding"]
    verify(signed(m))


def test_load_rejects_overflowing_float():
    assert code_of(lambda: mf.load_manifest(b'{"a":1e999}')) == ErrorCode.E_MALFORMED
    assert code_of(lambda: mf.load_manifest(b'{"a":-1e999}')) == ErrorCode.E_MALFORMED


def test_verify_argument_types_checked():
    m = signed()
    assert code_of(lambda: mf.verify_manifest(m, KEYS, (), "2027-01-01")) == ErrorCode.E_INTERNAL
    assert code_of(lambda: mf.verify_manifest(m, KEYS, mf.manifest_fingerprint(m), NOW)) \
        == ErrorCode.E_INTERNAL
    assert code_of(lambda: mf.verify_manifest(m, list(KEYS.items()), (), NOW)) \
        == ErrorCode.E_INTERNAL
