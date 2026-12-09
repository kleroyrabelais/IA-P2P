"""Qualification de nœud : KAT signé, quarantaine, expiration, non-transférabilité (§5.7, §16.4 (f))."""

import base64
import copy
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from p2pinfer import qualification as q
from p2pinfer.engine import TorchReferenceEngine
from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.model import PartitionSpec

ROOT = Path(__file__).resolve().parents[1]
KAT_DIR = ROOT / "conformance" / "kat"
NOW = datetime(2027, 1, 1, tzinfo=timezone.utc)


def _load_gen():
    spec = importlib.util.spec_from_file_location("gen_kat", ROOT / "conformance" / "gen_kat.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen = _load_gen()
INDEX = json.loads((KAT_DIR / "index.json").read_text(encoding="utf-8"))
TRUSTED = {k: bytes.fromhex(v) for k, v in INDEX["trusted_keys"].items()}
NODE_A = Ed25519PrivateKey.from_private_bytes(bytes([1] * 32))
NODE_B = Ed25519PrivateKey.from_private_bytes(bytes([2] * 32))
PUB_A, PUB_B = NODE_A.public_key(), NODE_B.public_key()


def ref(dtype="float32"):
    return json.loads((KAT_DIR / f"reference_{dtype}.json").read_text(encoding="utf-8"))


def code(fn, *a, **k):
    with pytest.raises(P2PError) as e:
        fn(*a, **k)
    return e.value.code


_OUTPUT_DEPENDENT = {"output", "signatures"}


def test_vectors_reproducible():
    """Tout ce qui ne dépend pas des noyaux CPU est reproduit à l'octet près ; la sortie, elle,
    l'est bit à bit sur la machine de génération, sinon doit passer le KAT dans la tolérance."""
    files = gen.build()
    assert sorted(files) == sorted(p.name for p in KAT_DIR.glob("*.json"))
    assert gen.dump(files["index.json"]) == (KAT_DIR / "index.json").read_text(encoding="utf-8")
    for name, obj in files.items():
        stored = json.loads((KAT_DIR / name).read_text(encoding="utf-8"))
        if gen.dump(obj) == gen.dump(stored) or name == "index.json":
            continue
        # autre CPU / build torch de la même classe grossière : pas d'égalité exigée sur la sortie
        assert {k: v for k, v in obj.items() if k not in _OUTPUT_DEPENDENT} == \
            {k: v for k, v in stored.items() if k not in _OUTPUT_DEPENDENT}, name
        res = q.run_kat(q.load_kat_engine(stored["model"]["dtype"]), q.KAT_PARTITION, stored,
                        TRUSTED, NOW, NODE_A)
        assert res["passed"] is True, (name, res["reason"])


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_kat_pass_bitwise(dtype):
    r = ref(dtype)
    assert q.verify_kat_reference(r, TRUSTED)
    e = q.load_kat_engine(dtype)
    res = q.run_kat(e, q.KAT_PARTITION, r, TRUSTED, NOW, NODE_A)
    assert res["passed"] is True and res["status"] == q.QUALIFIED and res["match"] == "bitwise"
    assert res["numerical_class"] == f"torch-ref-0.1/cpu/{dtype}/batch1-fixed"
    assert res["output_sha256"] == r["output"]["sha256"]
    assert res["expires_at"] == "2027-01-02T00:00:00Z"
    assert q.is_admissible(res, NOW, PUB_A)
    assert q.is_admissible(res, NOW + timedelta(hours=23, minutes=59), PUB_A)
    assert q.demonstrated_class(res, NOW, PUB_A) == res["numerical_class"]
    assert q.qualification_state(res, NOW, PUB_A, require_bitwise=True) == q.QUALIFIED
    assert q.is_admissible(res, NOW, PUB_A, require_bitwise=True)
    assert q.demonstrated_class(res, NOW, PUB_A, require_bitwise=True) == res["numerical_class"]


def test_kat_weights_and_input_exact_in_bf16():
    for dt in ("float32", "bfloat16"):
        sd = q.kat_state_dict(q.KAT_CONFIGS[dt])
        sd64 = q.kat_state_dict(q.KAT_CONFIGS["float32"])
        assert all(torch.equal(sd[k].to(torch.float64), sd64[k].to(torch.float64)) for k in sd)
    x32 = q.kat_input(q.KAT_CONFIGS["float32"], q.KAT_PARTITION)["residual_stream"]
    x16 = q.kat_input(q.KAT_CONFIGS["bfloat16"], q.KAT_PARTITION)["residual_stream"]
    assert torch.equal(x32, x16.to(torch.float32))


def test_mismatch_quarantine():
    e = q.load_kat_engine("float32")
    with torch.no_grad():  # nœud défaillant : un poids altéré après chargement
        e.partition.layers[0]["attn.q_proj.weight"][0, 0] += 0.5
    res = q.run_kat(e, q.KAT_PARTITION, ref(), TRUSTED, NOW, NODE_A)
    assert res["passed"] is False and res["status"] == q.QUARANTINE and res["match"] == "mismatch"
    assert res["numerical_class"] is None and res["reason"] == "sortie hors tolérance"
    assert q.qualification_state(res, NOW, PUB_A) == q.QUARANTINE
    assert q.qualification_state(res, NOW, PUB_A, require_bitwise=True) == q.QUARANTINE
    assert not q.is_admissible(res, NOW, PUB_A)
    assert q.demonstrated_class(res, NOW, PUB_A) is None


def test_tolerance_match():
    r = copy.deepcopy(ref())
    t = r["output"]["tensors"][0]
    _, x = q._tensor_from_json(t)
    x = x.clone()
    x[0, 0] += 1e-6
    t["hex"] = x.contiguous().view(torch.uint8).numpy().tobytes().hex()
    r["output"]["sha256"] = q.tensor_sha256({t["name"]: x})
    r = _resign(r)
    res = q.run_kat(q.load_kat_engine("float32"), q.KAT_PARTITION, r, TRUSTED, NOW, NODE_A)
    assert res["passed"] is True and res["match"] == "tolerance" and 0 < res["max_abs_error"] <= 1e-4
    assert q.qualification_state(res, NOW, PUB_A) == q.QUALIFIED
    assert q.is_admissible(res, NOW, PUB_A)
    assert q.demonstrated_class(res, NOW, PUB_A) == res["numerical_class"]
    assert q.qualification_state(res, NOW, PUB_A, require_bitwise=True) == q.REJECTED
    assert not q.is_admissible(res, NOW, PUB_A, require_bitwise=True)
    assert q.demonstrated_class(res, NOW, PUB_A, require_bitwise=True) is None
    assert q.qualification_state(res, NOW + q.DEFAULT_VALIDITY, PUB_A, require_bitwise=True) == q.EXPIRED
    assert code(q.qualification_state, res, NOW, PUB_A, require_bitwise="false") == ErrorCode.E_INTERNAL


def _resign(r):
    return q.mf.sign_manifest({k: v for k, v in r.items() if k != "signatures"},
                              gen.TEST_ONLY_KAT_KEY_SEED, gen.TEST_ONLY_KAT_KEY_ID, validate=False)


def _sign_result(res, key=NODE_A):
    body = {k: v for k, v in res.items() if k != "signature"}
    body["signature"] = base64.b64encode(key.sign(q._canonical(body, "signature"))).decode()
    return body


class _CountingEngine:
    """Enveloppe comptant les exécutions du KAT."""

    def __init__(self, e):
        self.e, self.calls = e, 0
        self.partition = e.partition

    def kat_class(self):
        return self.e.kat_class()

    def numerical_class(self):
        return self.e.numerical_class()

    def self_test(self, *a, **k):
        self.calls += 1
        return self.e.self_test(*a, **k)


def test_reference_validated_before_execution():
    # Référence signée mais incohérente (empreinte ≠ tenseurs, sortie mal formée) : refus avant exécution
    bad_sha = copy.deepcopy(ref())
    bad_sha["output"]["sha256"] = "0" * 64
    bad_out = copy.deepcopy(ref())
    bad_out["output"]["tensors"] = [dict(bad_out["output"]["tensors"][0], dtype="int64")]
    dup = copy.deepcopy(ref())
    dup["output"]["tensors"] = dup["output"]["tensors"] * 2
    empty = copy.deepcopy(ref())
    empty["output"]["tensors"] = []
    for r in (bad_sha, bad_out, dup, empty):
        e = _CountingEngine(q.load_kat_engine("float32"))
        assert code(q.run_kat, e, q.KAT_PARTITION, _resign(r), TRUSTED, NOW, NODE_A) == ErrorCode.E_MALFORMED
        assert e.calls == 0
    e = _CountingEngine(q.load_kat_engine("float32"))
    assert q.run_kat(e, q.KAT_PARTITION, ref(), TRUSTED, NOW, NODE_A)["passed"] and e.calls == 1


def test_self_signed_inconsistent_result_rejected():
    # Le nœud signe lui-même un résultat incohérent : rejeté malgré une signature valide
    bad = q.run_kat(TorchReferenceEngine(), q.KAT_PARTITION, ref(), TRUSTED, NOW, NODE_A)
    good = q.run_kat(q.load_kat_engine("float32"), q.KAT_PARTITION, ref(), TRUSTED, NOW, NODE_A)
    variants = [
        dict(bad, passed=True, status=q.QUALIFIED),                       # match = mismatch
        dict(good, numerical_class="autre/classe"),                       # classe ≠ kat_class
        dict(good, max_abs_error=0.5),                                    # bitwise avec écart
        dict(good, match="mismatch"),
        dict(good, output_sha256=None),
        dict(good, kat_reference="xyz"),
        dict(bad, numerical_class=good["kat_class"]),                     # échec avec classe
    ]
    assert q.is_admissible(_sign_result(good), NOW, PUB_A)
    for v in variants:
        s = _sign_result(v)
        assert code(q.verify_qualification, s, PUB_A) == ErrorCode.E_MALFORMED
        assert q.qualification_state(s, NOW, PUB_A) == q.REJECTED


def test_trusted_references_binding():
    r = ref()
    fp = q.verify_kat_reference(r, TRUSTED)
    res = q.run_kat(q.load_kat_engine("float32"), q.KAT_PARTITION, r, TRUSTED, NOW, NODE_A)
    assert res["kat_reference"] == fp
    assert q.is_admissible(res, NOW, PUB_A, trusted_references={fp: r["numerical_class"]})
    assert not q.is_admissible(res, NOW, PUB_A, trusted_references={})
    assert not q.is_admissible(res, NOW, PUB_A, trusted_references={fp: "autre/classe"})
    assert q.demonstrated_class(res, NOW, PUB_A, trusted_references={}) is None
    assert q.demonstrated_class(res, NOW, PUB_A, trusted_references={}, require_bitwise=True) is None


@pytest.mark.parametrize("setup,reason", [
    (lambda: (q.load_kat_engine("bfloat16"), q.KAT_PARTITION), "configuration de modèle différente"),
    (lambda: (TorchReferenceEngine(), q.KAT_PARTITION), "partition de référence non chargée"),
    (lambda: (q.load_kat_engine("float32"), PartitionSpec(0, 2, True)), "partition différente de la référence"),
    (lambda: (q.load_kat_engine("float32", PartitionSpec(0, 2, True)), PartitionSpec(0, 2, True)),
     "partition différente de la référence"),
])
def test_wrong_setup_quarantine(setup, reason):
    e, spec = setup()
    res = q.run_kat(e, spec, ref(), TRUSTED, NOW, NODE_A)
    assert res["status"] == q.QUARANTINE and res["reason"] == reason
    assert not q.is_admissible(res, NOW, PUB_A)


def test_expired_not_admissible():
    res = q.run_kat(q.load_kat_engine("float32"), q.KAT_PARTITION, ref(), TRUSTED, NOW, NODE_A)
    assert q.qualification_state(res, NOW + timedelta(hours=24), PUB_A) == q.EXPIRED
    assert not q.is_admissible(res, NOW + timedelta(days=3), PUB_A)
    # résultat daté du futur : rejeté
    assert q.qualification_state(res, NOW - timedelta(hours=1), PUB_A) == q.REJECTED


def test_validity_cannot_exceed_24h():
    with pytest.raises(P2PError):
        q.run_kat(q.load_kat_engine("float32"), q.KAT_PARTITION, ref(), TRUSTED, NOW, NODE_A,
                  validity=timedelta(hours=25))
    res = q.run_kat(q.load_kat_engine("float32"), q.KAT_PARTITION, ref(), TRUSTED, NOW, NODE_A)
    res["expires_at"] = "2027-01-05T00:00:00Z"  # prolongation (signature cassée de toute façon)
    assert q.qualification_state(res, NOW + timedelta(days=2), PUB_A) == q.REJECTED


def test_forged_result_rejected():
    res = q.run_kat(q.load_kat_engine("float32"), q.KAT_PARTITION, ref(), TRUSTED, NOW, NODE_A)
    bad = q.run_kat(TorchReferenceEngine(), q.KAT_PARTITION, ref(), TRUSTED, NOW, NODE_A)
    forged_q = dict(bad, passed=True, status=q.QUALIFIED, numerical_class=res["numerical_class"],
                    reason=None, match="bitwise")
    assert not q.is_admissible(forged_q, NOW, PUB_A)
    assert code(q.verify_qualification, forged_q, PUB_A) == ErrorCode.E_UNTRUSTED
    sig = bytearray(base64.b64decode(res["signature"]))
    sig[0] ^= 1
    tampered = dict(res, signature=base64.b64encode(bytes(sig)).decode())
    assert q.qualification_state(tampered, NOW, PUB_A) == q.REJECTED
    assert q.qualification_state(dict(res, signature="!!"), NOW, PUB_A) == q.REJECTED
    assert q.qualification_state({"passed": True}, NOW, PUB_A) == q.REJECTED
    assert q.qualification_state(dict(res, extra=1), NOW, PUB_A) == q.REJECTED


def test_not_transferable():
    res = q.run_kat(q.load_kat_engine("float32"), q.KAT_PARTITION, ref(), TRUSTED, NOW, NODE_A)
    assert q.is_admissible(res, NOW, PUB_A)
    assert not q.is_admissible(res, NOW, PUB_B)
    assert code(q.verify_qualification, res, PUB_B) == ErrorCode.E_UNTRUSTED
    # B remplace la clé publique par la sienne : la signature de A ne vaut plus
    stolen = dict(res, node_public_key=q.public_key_hex(PUB_B))
    assert not q.is_admissible(stolen, NOW, PUB_B)


def test_forged_reference_rejected():
    r = ref()
    r["output"]["sha256"] = "1" * 64
    assert code(q.verify_kat_reference, r, TRUSTED) == ErrorCode.E_UNTRUSTED
    assert code(q.run_kat, q.load_kat_engine("float32"), q.KAT_PARTITION, r, TRUSTED, NOW,
                NODE_A) == ErrorCode.E_UNTRUSTED
    other = {"other": Ed25519PrivateKey.from_private_bytes(bytes([9] * 32)).public_key()}
    assert code(q.verify_kat_reference, ref(), other) == ErrorCode.E_UNTRUSTED
    assert code(q.verify_kat_reference, dict(ref(), extra=1), TRUSTED) == ErrorCode.E_MALFORMED
    assert code(q.verify_kat_reference, dict(ref(), kat_version=2), TRUSTED) == ErrorCode.E_VERSION
    assert code(q.verify_kat_reference, dict(ref(), signatures=[]), TRUSTED) == ErrorCode.E_UNTRUSTED


def test_untrusted_tensor_decoding():
    t = ref()["input"]
    assert code(q._tensor_from_json, dict(t, dtype="float16")) == ErrorCode.E_MALFORMED
    assert code(q._tensor_from_json, dict(t, shape=[4, 65])) == ErrorCode.E_MALFORMED
    assert code(q._tensor_from_json, dict(t, shape=[1 << 30, 1 << 30])) == ErrorCode.E_MALFORMED
    assert code(q._tensor_from_json, dict(t, hex="zz" * (len(t["hex"]) // 2))) == ErrorCode.E_MALFORMED
    assert code(q._tensor_from_json, dict(t, shape=[True, 64])) == ErrorCode.E_MALFORMED


def test_self_test_kat_input_validated():
    e = q.load_kat_engine("float32")
    x = q.kat_input(e.partition.config, e.partition.spec)
    assert e.self_test(kat_input=x).sha256 == ref()["output"]["sha256"]
    with pytest.raises(P2PError) as ei:
        e.self_test(kat_input={"residual_stream": x["residual_stream"].to(torch.bfloat16)})
    assert ei.value.code == ErrorCode.E_NUMERIC_CLASS
    with pytest.raises(P2PError):
        e.self_test(kat_input={"token_ids": torch.zeros(4, dtype=torch.int64)})
    with pytest.raises(P2PError):
        e.self_test(kat_input={"residual_stream": torch.full((4, 64), float("nan"))})
    with pytest.raises(P2PError):
        e.self_test(kat_input={"residual_stream": torch.zeros(64, 64)})  # > max_context


def test_now_must_be_aware():
    with pytest.raises(P2PError):
        q.run_kat(q.load_kat_engine("float32"), q.KAT_PARTITION, ref(), TRUSTED,
                  datetime(2027, 1, 1), NODE_A)
