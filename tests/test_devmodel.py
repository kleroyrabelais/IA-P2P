"""Manifeste signé du modèle de référence et vérification au démarrage d'un worker (CDC §6.3, §6.4, §7.6)."""

from __future__ import annotations

import json

import pytest
import torch

from p2pinfer import devmodel
from p2pinfer.devmodel import (
    DEV_KEY_ID, build_dev_manifest, dev_fingerprint, dev_manifest, dev_trusted_keys, required_partitions,
    serialize_partition, verify_partition_weights,
)
from p2pinfer.engine import TorchReferenceEngine
from p2pinfer.errors import ErrorCode, P2PError
from p2pinfer.manifest import (
    chunk_hashes, manifest_fingerprint, merkle_root, sign_manifest, validate_manifest, verify_manifest,
)
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict
from p2pinfer.protocol import negotiate
from p2pinfer.worker import StageWorker, launch_worker, local_fingerprint, make_hello

CFG = ModelConfig()
SEED = 7
OTHER_SEED = bytes.fromhex("0bad" * 16)  # clé hors liste de confiance (test)


@pytest.fixture(autouse=True)
def _restore_torch_state():
    threads, det = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(det)


@pytest.fixture
def no_load(monkeypatch):
    """Enregistre tout chargement dans le moteur (doit rester vide en cas de refus)."""
    calls = []
    orig = TorchReferenceEngine.load_partition

    def spy(self, *a, **kw):
        calls.append(a)
        return orig(self, *a, **kw)
    monkeypatch.setattr(TorchReferenceEngine, "load_partition", spy)
    return calls


def _code(fn):
    with pytest.raises(P2PError) as ei:
        fn()
    return ei.value.code


# --------------------------------------------------------------------------- manifeste


@pytest.mark.parametrize("cfg", [CFG, ModelConfig(n_layers=3, dtype="bfloat16", tie_embeddings=False)],
                         ids=["f32-tied", "bf16-untied"])
def test_dev_manifest_is_schema_valid_signed_and_merkle_exact(cfg):
    m = dev_manifest(cfg, SEED)
    validate_manifest(m)
    assert verify_manifest(m, dev_trusted_keys()) == dev_fingerprint(cfg, SEED) == manifest_fingerprint(m)
    layers = sorted((p for p in m["partitions"] if p["role"] == "layers"), key=lambda p: p["layer_range"][0])
    assert [p["layer_range"] for p in layers] == [[i, i + 1] for i in range(cfg.n_layers)]
    w = init_state_dict(cfg, SEED)
    by_part: dict[str, list[str]] = {}
    for t in m["tensors"]:
        by_part.setdefault(t["partition_id"], []).append(t["name"])
    for p in m["partitions"]:
        data = serialize_partition(w, by_part[p["partition_id"]])
        assert len(data) == p["size_bytes"]
        assert merkle_root(chunk_hashes(data, p["chunk_size"])) == p["merkle_root"]
    head = next(p for p in m["partitions"] if p["role"] == "output_head")
    assert ("depends_on" in head) == cfg.tie_embeddings


def test_fingerprint_is_deterministic_and_depends_on_weights():
    assert dev_fingerprint(CFG, SEED) == manifest_fingerprint(build_dev_manifest(CFG, SEED))
    assert local_fingerprint(CFG, SEED) == dev_fingerprint(CFG, SEED)
    assert dev_fingerprint(CFG, SEED) != dev_fingerprint(CFG, SEED + 1)
    assert dev_fingerprint(CFG, SEED) != dev_fingerprint(ModelConfig(n_layers=4), SEED)
    assert dev_manifest(CFG, SEED) is not dev_manifest(CFG, SEED)  # copies indépendantes


def test_required_partitions_include_tied_embedding_for_head():
    m = dev_manifest(CFG, SEED)
    ids = [p["partition_id"] for p in required_partitions(m, PartitionSpec(4, 6, False, True))]
    assert ids == ["layer-0004", "layer-0005", "output-head", "embedding"]
    ids = [p["partition_id"] for p in required_partitions(m, PartitionSpec(0, 2, True, False))]
    assert ids == ["embedding", "layer-0000", "layer-0001"]


# --------------------------------------------------------------------------- worker


def test_worker_hello_carries_manifest_fingerprint():
    w = StageWorker(CFG, SEED, 0, CFG.n_layers)
    assert w.hello.manifest_sha256 == w.fingerprint == manifest_fingerprint(w.manifest)


def test_tampered_weights_refused_before_execution(no_load):
    w = init_state_dict(CFG, SEED)
    w["layers.4.mlp.up_proj.weight"][3, 5] += 1e-3
    assert _code(lambda: StageWorker(CFG, SEED, 3, CFG.n_layers, weights=w)) is ErrorCode.E_MANIFEST_MISMATCH
    assert no_load == []
    # une partition non chargée par cet étage n'est pas concernée
    StageWorker(CFG, SEED, 0, 3, next_hop=("127.0.0.1", 9), weights=w)
    assert len(no_load) == 1


def test_tampered_tied_embedding_refused_on_head_stage(no_load):
    w = init_state_dict(CFG, SEED)
    w["embed_tokens.weight"][0, 0] = 0.0
    assert _code(lambda: StageWorker(CFG, SEED, 3, CFG.n_layers, weights=w)) is ErrorCode.E_MANIFEST_MISMATCH
    assert no_load == []


def test_missing_or_reshaped_weights_refused(no_load):
    w = init_state_dict(CFG, SEED)
    del w["layers.3.attn.q_proj.weight"]
    assert _code(lambda: StageWorker(CFG, SEED, 3, CFG.n_layers, weights=w)) is ErrorCode.E_MANIFEST_MISMATCH
    w = init_state_dict(CFG, SEED)
    w["norm.weight"] = w["norm.weight"].to(torch.bfloat16)
    assert _code(lambda: verify_partition_weights(dev_manifest(CFG, SEED), CFG,
                                                  PartitionSpec(3, 6, False, True), w)) is ErrorCode.E_MANIFEST_MISMATCH
    assert no_load == []


def test_untrusted_signer_refused(no_load):
    m = sign_manifest(build_dev_manifest(CFG, SEED), OTHER_SEED, "test-only-other-key")
    assert _code(lambda: StageWorker(CFG, SEED, 0, CFG.n_layers, manifest=m)) is ErrorCode.E_UNTRUSTED
    # clé de dev retirée de la liste de confiance
    assert _code(lambda: StageWorker(CFG, SEED, 0, CFG.n_layers,
                                     trusted_keys={"autre": devmodel.dev_public_key(OTHER_SEED)})) \
        is ErrorCode.E_UNTRUSTED
    assert no_load == []


def test_tampered_or_revoked_manifest_refused(no_load):
    m = dev_manifest(CFG, SEED)
    m["architecture"]["max_context"] = 64  # modifié après signature
    assert _code(lambda: StageWorker(CFG, SEED, 0, CFG.n_layers, manifest=m)) is ErrorCode.E_MANIFEST_MISMATCH
    fp = dev_fingerprint(CFG, SEED)
    assert _code(lambda: StageWorker(CFG, SEED, 0, CFG.n_layers, revoked_ids=[fp])) is ErrorCode.E_UNTRUSTED
    assert no_load == []


def test_manifest_for_other_config_refused(no_load):
    m = dev_manifest(ModelConfig(n_layers=4), SEED)
    assert _code(lambda: StageWorker(CFG, SEED, 0, CFG.n_layers, manifest=m)) is ErrorCode.E_MANIFEST_MISMATCH
    assert no_load == []


def test_mismatched_fingerprint_refused_at_handshake():
    w = StageWorker(CFG, SEED, 0, CFG.n_layers)
    peer = make_hello(CFG, dev_fingerprint(CFG, SEED + 1), w.numeric_class, 4)
    assert _code(lambda: negotiate(w.hello, peer)) is ErrorCode.E_MANIFEST_MISMATCH


def test_subprocess_worker_refuses_untrusted_manifest(tmp_path):
    m = sign_manifest(build_dev_manifest(CFG, SEED), OTHER_SEED, "test-only-other-key")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(m), encoding="utf-8")
    dev_keys = tmp_path / "dev_keys.json"
    dev_keys.write_text(json.dumps({DEV_KEY_ID: devmodel.dev_public_key().hex()}))
    with pytest.raises(P2PError) as ei:
        launch_worker(SEED, 0, CFG.n_layers, extra_args=["--manifest", str(path), "--trusted-keys", str(dev_keys)])
    assert ei.value.code is ErrorCode.E_UNTRUSTED
    assert "--trusted-keys" not in str(ei.value)  # refus par la signature, pas par la règle CLI
    # même manifeste, signataire ajouté à la liste de confiance : accepté
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps({"test-only-other-key": devmodel.dev_public_key(OTHER_SEED).hex()}))
    wp = launch_worker(SEED, 0, CFG.n_layers, extra_args=["--manifest", str(path), "--trusted-keys", str(keys)])
    wp.stop()
    assert DEV_KEY_ID not in json.loads(keys.read_text())


# --------------------------------------------------------------------------- régressions (revue T-021)


def test_external_manifest_without_trusted_keys_is_refused(tmp_path):
    """Un manifeste fourni sans liste de confiance n'hérite pas de la clé de dev publique."""
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(dev_manifest(CFG, SEED)), encoding="utf-8")
    with pytest.raises(P2PError) as ei:
        launch_worker(SEED, 0, CFG.n_layers, extra_args=["--manifest", str(path)])
    assert ei.value.code is ErrorCode.E_UNTRUSTED


class _Unstable(dict):
    """Rend un tenseur différent à partir de la n-ième lecture (chargeur paresseux, fichier modifié)."""

    def __init__(self, base, tamper_after):
        super().__init__(base)
        self.reads: dict[str, int] = {}
        self.tamper_after = tamper_after

    def __getitem__(self, k):
        self.reads[k] = self.reads.get(k, 0) + 1
        t = dict.__getitem__(self, k).clone()
        if self.reads[k] > self.tamper_after:
            t += 1.0
        return t

    def get(self, k, default=None):
        return self[k] if k in self else default


def test_verified_bytes_are_the_loaded_bytes(no_load):
    """Pas de fenêtre vérification -> chargement : chaque tenseur est lu une fois puis copié."""
    base = init_state_dict(CFG, SEED)
    w = _Unstable(base, tamper_after=1)
    StageWorker(CFG, SEED, 3, CFG.n_layers, weights=w)
    (_, _, loaded), = no_load
    assert set(w.reads.values()) == {1}
    for name, t in loaded.items():
        assert torch.equal(t, base[name]), name
    # le sous-ensemble rendu est une copie : modifier la source après coup n'y change rien
    src = init_state_dict(CFG, SEED)
    got = verify_partition_weights(dev_manifest(CFG, SEED), CFG, PartitionSpec(3, 6, False, True), src)
    src["norm.weight"] += 1.0
    assert torch.equal(got["norm.weight"], base["norm.weight"])


def test_non_dense_weight_refused_explicitly(no_load):
    w = init_state_dict(CFG, SEED)
    w["norm.weight"] = w["norm.weight"].to_sparse()
    assert _code(lambda: StageWorker(CFG, SEED, 3, CFG.n_layers, weights=w)) is ErrorCode.E_UNSUPPORTED
    assert no_load == []
