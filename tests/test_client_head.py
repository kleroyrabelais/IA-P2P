import pytest
import torch

from p2pinfer.client_head import ClientHead, required_bytes
from p2pinfer.devmodel import dev_fingerprint, dev_manifest, dev_trusted_keys
from p2pinfer.engine import TorchReferenceEngine
from p2pinfer.errors import P2PError, ErrorCode
from p2pinfer.model import ModelConfig, PartitionSpec, init_state_dict
from p2pinfer.sampling import SamplingParams, sample_option_a

SID = bytes(16)


def setup_head(cfg, missing=False, budget=None, wrong=False):
    weights = init_state_dict(cfg, 78)
    if missing:
        del weights["norm.weight"]
    return ClientHead(cfg, dev_manifest(cfg, 78), dev_trusted_keys(), weights,
                      dev_fingerprint(cfg, 79 if wrong else 78),
                      required_bytes(cfg) if budget is None else budget)


@pytest.mark.parametrize("tied", [True, False])
def test_head_parity(tied):
    cfg = ModelConfig(tie_embeddings=tied)
    client = setup_head(cfg)
    oracle = TorchReferenceEngine()
    oracle.load_partition(cfg, PartitionSpec(0, cfg.n_layers, True, True), init_state_dict(cfg, 78))
    x = torch.linspace(-1, 1, cfg.d_model)[None]
    packet = client.frame(x, SID, 3, 1)
    logits = oracle.output_head(x)["logits"][0]
    assert torch.equal(logits, client.logits(packet, SID, 3, 1))
    for temp in (0., .7):
        params = SamplingParams(seed=345, temperature=temp, allowed_mask=b"\x7f"*32,
                                repetition_penalty=1.2, top_p=.9)
        history = [0, 1, 2, 3]
        assert client.sample(packet, SID, 3, 1, params, history) == sample_option_a(
            logits, params, SID, 1, history)
    client.close()
    with pytest.raises(P2PError):
        client.logits(packet, SID, 3, 1)


def test_refuse_before_inference():
    cfg = ModelConfig()
    with pytest.raises(P2PError) as err:
        setup_head(cfg, budget=required_bytes(cfg)-1)
    assert err.value.code == ErrorCode.E_NO_CAPACITY
    for kw in (dict(missing=True), dict(wrong=True)):
        with pytest.raises(P2PError):
            setup_head(cfg, **kw)


def test_refuse_bad_frame():
    cfg = ModelConfig()
    client = setup_head(cfg)
    x = torch.zeros(1, cfg.d_model)
    packet = client.frame(x, SID, 3, 1)
    for data in (packet[:-1], packet+b"!", b"X"+packet[1:], packet[:-4]+b"\xff"*4,
                 client.frame(x, SID, 2, 1), client.frame(x, SID, 3, 2),
                 client.frame(x, b"x"*16, 3, 1)):
        with pytest.raises(P2PError):
            client.logits(data, SID, 3, 1)
    with pytest.raises(P2PError):
        client.frame(x.fill_(float("nan")), SID, 3, 1)
