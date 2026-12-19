"""T-360 sur CPU : petits KV, faux moteur à l'interface de QwenM1Engine, sans poids ni CUDA."""
import json
import os
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from bench import t360_kv_tiers as t360
from bench.m1_common import dump_compact
from p2pinfer.engine import Phase
from p2pinfer.errors import AdmissionError, EngineError, ErrorCode
from p2pinfer.journal import ReplayIdentity
from p2pinfer.model import PartitionSpec
from p2pinfer.qwen_m1 import QwenM1Config, QwenM1Engine, _cache, _Session

LAYERS, N = 2, 6
windows = pytest.mark.skipif(os.name != "nt", reason="fichier sans cache propre à Windows")


class FakeEngine:
    """Le KV dépend des tokens, les logits de tout le KV : une reprise fausse se voit."""
    kv_truncate = QwenM1Engine.kv_truncate
    kv_release = QwenM1Engine.kv_release

    def __init__(self):
        self.spec = PartitionSpec(0, LAYERS, True, False)
        self.cfg = SimpleNamespace(vocab_size=50)
        self.kv_budget_bytes = 1 << 30
        self._sessions, self._lock = {}, threading.RLock()
        self.fingerprint = "a" * 64
        self.model = SimpleNamespace(model=self._model, lm_head=self._head)

    def _head(self, x):
        assert x.shape[:2] == (1, 1)              # dernière position seulement ; forward n'y passe pas
        return x

    def replay_identity(self):
        return ReplayIdentity(QwenM1Config(), self.spec, self.fingerprint, "cpu-test")

    def kv_reserve(self, sid, context):
        size = LAYERS * context * t360.POSITION
        if sum(s.nbytes for s in self._sessions.values()) + size > self.kv_budget_bytes:
            raise EngineError(ErrorCode.E_NO_CAPACITY, "budget")
        self._sessions[sid] = _Session(_cache(LAYERS, context, "cpu"), context, size, threading.Event())

    def _model(self, input_ids, past_key_values, use_cache):
        t = input_ids.shape[1]
        for i, layer in enumerate(past_key_values.layers):
            k = (input_ids.view(1, 1, t, 1) + i + 1).to(torch.bfloat16).expand(1, 4, t, 128)
            layer.update(k, -k)
        total = sum(layer.keys.float().sum() for layer in past_key_values.layers)
        return SimpleNamespace(last_hidden_state=total.to(torch.bfloat16).expand(1, t, 3))

    @torch.inference_mode()
    def forward(self, sid, boundary, position, phase):
        s = self._sessions[sid]
        assert position == s.length == s.cache.layers[0].length
        assert phase == (Phase.DECODE if position else Phase.PREFILL)
        ids = boundary["token_ids"]
        out = self._model(ids.unsqueeze(0), s.cache, True).last_hidden_state[0]
        s.length += len(ids)
        return {"logits": out}


class OtherKernels(FakeEngine):
    """Un Prefill de N + 1 tokens donne un KV et des logits voisins, pas identiques."""

    def _model(self, input_ids, past_key_values, use_cache):
        out = super()._model(input_ids, past_key_values, use_cache)
        if input_ids.shape[1] == N + 1:
            for layer in past_key_values.layers:
                layer.storage += 1
            out.last_hidden_state = out.last_hidden_state * 2
        return out


class MemoryFile:
    """Remplace le disque pour altérer, tronquer ou inspecter les octets écrits."""

    def __init__(self, size):
        self.data, self.closed = bytearray(size), False

    def write(self, offset, buffer, size):
        self.data[offset:offset + size] = buffer[:size]

    def read(self, offset, buffer, size):
        if offset + size > len(self.data):
            raise EngineError(ErrorCode.E_UNTRUSTED, "fichier KV tronqué")
        buffer[:size] = bytes(self.data[offset:offset + size])

    def close(self):
        self.closed = True


@pytest.fixture
def saved():
    """Session descendue en RAM, puis retirée du moteur."""
    engine, t = FakeEngine(), t360.Chrono()
    ids = t360.prompts(1, N, 50)[0]
    ref = t360.Reference(engine, "s", ids, N + 1)
    buffers = t360.Buffers(LAYERS, N, "cpu", 1, False)
    meta = t360.save(engine, "s", buffers.slots[0], buffers.stage, t)
    engine.kv_release("s")
    return SimpleNamespace(engine=engine, ref=ref, buffers=buffers, slot=buffers.slots[0], meta=meta, t=t)


def seal(x):
    files = []

    def opener(size):
        files.append(MemoryFile(size))
        return files[-1]

    sealed = t360.seal(x.meta, x.slot, x.buffers.io, opener, x.t)
    return sealed, files[0]


def test_round_trip_is_bit_exact_and_encrypted(saved):
    x = saved
    plain = bytes(x.slot.layer(0))
    sealed, file = seal(x)
    other, other_file = seal(x)
    assert len(file.data) == LAYERS * t360.stride(N) and len(file.data) % t360.SECTOR == 0
    assert plain[:32] not in file.data and file.data != other_file.data   # clé neuve à chaque descente
    x.slot.zero()
    t360.unseal(sealed, x.meta, x.slot, x.buffers.io, x.t)
    assert bytes(x.slot.layer(0)) == plain
    t360.load(x.engine, x.meta, x.slot, x.buffers.stage, N + 1, x.t)
    assert x.engine._sessions["s"].length == N
    x.ref.check(x.engine, t360.decode(x.engine, "s", x.ref.token, N))
    sealed.close()
    assert file.closed and not any(sealed.key)
    assert not x.buffers.stage.any()


@pytest.mark.parametrize("case", ["bit", "tag", "swap", "short", "session", "identity", "length"])
def test_bad_file_is_refused_and_erased(saved, case):
    x = saved
    sealed, file = seal(x)
    x.slot.zero()
    meta, step = x.meta, t360.stride(N)
    if case == "bit":
        file.data[step + 5] ^= 1                  # deuxième couche : la première est déjà en clair
    if case == "tag":
        sealed.tags[1] = bytes(16)
    if case == "swap":
        file.data[:step], file.data[step:] = file.data[step:], file.data[:step]
        sealed.tags.reverse()
    if case == "short":
        del file.data[step:]
    if case == "session":
        meta = replace(meta, session="autre")
    if case == "identity":
        meta = replace(meta, identity=replace(meta.identity, model_fingerprint="b" * 64))
    if case == "length":
        meta = replace(meta, n=N - 1)
    with pytest.raises(EngineError) as err:
        t360.unseal(sealed, meta, x.slot, x.buffers.io, x.t)
    assert err.value.code == (ErrorCode.E_MALFORMED if case == "length" else ErrorCode.E_UNTRUSTED)
    assert not x.slot.raw.any() and not x.engine._sessions


@pytest.mark.parametrize("case", ["nan", "-nan", "inf", "-inf", "identity", "length", "copy"])
def test_load_refuses_before_session_exists(saved, case, monkeypatch):
    x, meta = saved, saved.meta
    if case in ("nan", "-nan", "inf", "-inf"):
        bits = {"nan": 0x7FC0, "-nan": -0x40, "inf": 0x7F80, "-inf": -0x80}[case]
        x.slot.kv.view(torch.int16)[1, 0, 0, 0, 0, 0] = bits
        monkeypatch.setattr(x.engine, "kv_reserve", lambda *a: pytest.fail("réservation avant vérification"))
    if case == "identity":
        x.engine.fingerprint = "b" * 64
    if case == "length":
        meta = replace(meta, n=N + 1)
    if case == "copy":                            # panne pendant la copie : la réservation est rendue
        real = x.engine.kv_reserve

        def broken(sid, context):
            real(sid, context)
            x.engine._sessions[sid].cache.layers[1].crop = None
        monkeypatch.setattr(x.engine, "kv_reserve", broken)
        monkeypatch.setattr(x.engine, "kv_release", lambda sid: x.engine._sessions.pop(sid))
    with pytest.raises(TypeError if case == "copy" else EngineError):
        t360.load(x.engine, meta, x.slot, x.buffers.stage, N + 1, x.t)
    assert not x.engine._sessions and not x.buffers.stage.any()


def test_finite_accepts_extreme_values(saved):
    saved.slot.kv[0, 0, 0, 0, 0, :2] = torch.tensor([torch.finfo(torch.bfloat16).max, -0.0])
    saved.slot.kv[0, 0, 0, 0, 0, 2] = torch.finfo(torch.bfloat16).min
    assert saved.slot.finite()


def test_write_failure_closes_file(saved):
    files = []

    class Full(MemoryFile):
        def write(self, *args):
            raise EngineError(ErrorCode.E_INTERNAL, "disque")

    def opener(size):
        files.append(Full(size))
        return files[-1]

    with pytest.raises(EngineError):
        t360.seal(saved.meta, saved.slot, saved.buffers.io, opener, saved.t)
    assert files[0].closed


def test_reference_detects_wrong_kv(saved):
    x = saved
    x.slot.kv[0, 0, 0, 0, 0, 0] += 1              # valeur finie, mais fausse
    t360.load(x.engine, x.meta, x.slot, x.buffers.stage, N + 1, x.t)
    with pytest.raises(EngineError, match="différente"):
        x.ref.check(x.engine, x.ref.logits)


def test_direct_recompute_restores_reference(saved):
    """Un seul Prefill, aucun Decode, puis le KV de référence revient bit à bit."""
    x, engine = saved, OtherKernels()
    engine.forward = lambda *a: pytest.fail("Decode séparé")
    logits = x.ref.recompute_direct(engine, x.t)
    assert engine._sessions["s"].length == N + 1 and not t360.same_bits(logits, x.ref.logits)
    x.ref.restore(engine, logits)
    assert x.ref.gap == x.ref.logits.float().abs().max()
    del engine.forward
    x.ref.check(engine, t360.decode(engine, "s", x.ref.token, N))


def test_protocol_a():
    engine = OtherKernels()
    out = t360.protocol_a(engine, (N, 4), 2, 1, MemoryFile, "cpu", False)
    assert not engine._sessions and set(out) == {"6", "4"}
    arms = out["6"]["bras"]
    assert set(arms) == set(t360.ARMS) and all(len(a["reprises_ms"]) == 2 for a in arms.values())
    assert "p95" not in arms["ram"]["reprise"]
    none = {"reprise": "non évalué", "bilan": "non évalué"}
    assert out["6"]["verdicts"]["nvme"] == {"contre_recalcul_direct": none, "contre_recalcul": none}
    assert out["6"]["ecart_logits_max_recalcul_direct"] > 0 == out["4"]["ecart_logits_max_recalcul_direct"]
    assert "decode" in arms["recalcul"] and "decode" not in arms["recalcul_direct"]
    assert {"descente/copie", "descente/chiffrement", "descente/ecriture", "remontee/lecture",
            "remontee/dechiffrement", "remontee/verification", "remontee/reservation",
            "remontee/copie"} <= set(arms["nvme"]["details_mediane"])
    assert "descente" not in arms["recalcul"] and "remontee" not in arms["vram"]


def test_verdict_uses_each_recompute():
    """Le cas du relevé E1 à 128 positions : le Decode évitable inverserait la conclusion."""
    ms = dict(vram=22, ram=30, nvme=35, recalcul_direct=22, recalcul=45, recalcul_moteur=50)
    rows = {arm: [dict(reprise=v + i / 100, bilan=v + i / 100) for i in range(30)] for arm, v in ms.items()}
    verdict = t360.summarize(rows)["verdicts"]["ram"]
    assert verdict["contre_recalcul_direct"]["reprise"] == "recalculer"
    assert verdict["contre_recalcul"]["reprise"] == "restaurer"


def test_protocol_b_budgets_and_origins():
    engine = OtherKernels()
    files = []

    def opener(size):
        files.append(MemoryFile(size))
        return files[-1]

    out = t360.protocol_b(engine, N, 24, 3, opener, "cpu", False)
    assert not engine._sessions and files and all(f.closed for f in files)
    p = out["politiques"]
    count = {name: {o: v["acces"] for o, v in x["origines"].items()} for name, x in p.items()}
    assert len({c["vram"] for c in count.values()}) == 1          # même ordre, même budget VRAM
    assert count["vram"]["ram"] == count["vram"]["nvme"] == count["vram+ram"]["nvme"] == 0
    assert count["vram+ram"]["ram"] == count["vram+ram+nvme"]["ram"] > 0
    assert count["vram+ram+nvme"]["nvme"] > 0 and count["vram+ram+nvme"]["recalcul"] == 0
    for x in p.values():
        o = x["octets"]
        assert o["vram_reservee_pic"] == o["vram_budget"] == 4 * LAYERS * (N + 1) * t360.POSITION
        assert o["ram_reservee_pic"] <= o["ram_allouee"] and o["nvme_reserve_pic"] <= o["nvme_budget"]
        assert o["total_alloue"] == o["vram_budget"] + o["ram_allouee"] + o["nvme_budget"]
    assert "VRAM seulement" in out["verdict"]["portee"]
    assert out["verdict"]["comparaison"]["vram+ram"]["rapport_memoire_totale"] > 1
    assert out["octets_hors_total"]["references_gpu"] == 8 * LAYERS * N * t360.POSITION
    json.loads(dump_compact(out))


def test_pool_failure_cleans_every_tier():
    engine = FakeEngine()
    files = []

    class Corrupt(MemoryFile):
        def read(self, offset, buffer, size):
            super().read(offset, buffer, size)
            buffer[0] ^= 1

    def opener(size):
        files.append(Corrupt(size))
        return files[-1]

    with pytest.raises(EngineError) as err:
        t360.protocol_b(engine, N, 24, 1, opener, "cpu", False)
    assert err.value.code == ErrorCode.E_UNTRUSTED
    assert not engine._sessions and files and all(f.closed for f in files)


def test_tier_refuses_over_budget():
    erased = []
    tier = t360.Tier(1, 10, erased.append)
    tier.put("a", lambda: "A")
    with pytest.raises(AdmissionError):
        tier.put("b", lambda: pytest.fail("écriture avant réservation"))
    tier.close()
    assert erased == ["A"] and tier.budget.used() == 0 and tier.peak == 10


def test_decide_and_stats():
    low, high = [1 + i / 100 for i in range(30)], [2 + i / 100 for i in range(30)]
    assert t360.decide(low, high) == "restaurer"
    assert t360.decide(high, low) == "recalculer"
    assert t360.decide(low, low) == "indécis"
    assert t360.decide(low[:29], high) == "non évalué"
    assert "p95" not in t360.stats(low[:29])
    assert t360.stats(list(range(101)))["p95"] == 95
    assert t360.REPS >= t360.MIN_P95 <= t360.ACCESSES * t360.ROUNDS


def test_compare_needs_every_round():
    def policy(total, size=1):
        return dict(total_ms=total, acces_ms=dict(n=90), octets=dict(total_alloue=size))

    def speed(total):
        return t360.compare_policies({"vram": policy([10, 11, 12]), "x": policy(total, 3)})["x"]

    assert speed([7, 8, 9]) == dict(contre_vram_seule="plus rapide", gain_temps=11 / 8, rapport_memoire_totale=3)
    assert speed([7, 8, 10])["contre_vram_seule"] == "indécis"
    assert speed([13, 14, 15])["contre_vram_seule"] == "plus lente"
    assert speed([7, 8])["contre_vram_seule"] == "non évalué"


@windows
def test_direct_file(tmp_path):
    import mmap
    t360.probe_unbuffered(tmp_path)
    buffer = mmap.mmap(-1, t360.SECTOR)
    buffer[:4] = b"abcd"
    file = t360.DirectFile(tmp_path, t360.SECTOR)
    try:
        assert len(os.listdir(tmp_path)) == 1
        file.write(0, buffer, t360.SECTOR)
        buffer[:4] = bytes(4)
        file.read(0, buffer, t360.SECTOR)
        assert buffer[:4] == b"abcd"
        with pytest.raises(EngineError) as err:
            file.read(t360.SECTOR, buffer, t360.SECTOR)
        assert err.value.code == ErrorCode.E_UNTRUSTED
    finally:
        file.close()
    assert not os.listdir(tmp_path)
    with pytest.raises(EngineError) as err:
        t360.DirectFile(tmp_path / "absent", t360.SECTOR)
    assert err.value.code == ErrorCode.E_UNSUPPORTED


@windows
def test_protocol_a_on_disk(tmp_path):
    t360.protocol_a(FakeEngine(), (N,), 1, 0, lambda size: t360.DirectFile(tmp_path, size), "cpu", False)
    assert not os.listdir(tmp_path)


def test_disk_must_be_nvme(monkeypatch, tmp_path):
    monkeypatch.setattr(t360, "_run", lambda *a: '{"FriendlyName":"X","BusType":"SATA"}')
    with pytest.raises(EngineError):
        t360.disk_info(tmp_path)


def test_report_path_is_checked_before_measuring(monkeypatch, tmp_path):
    monkeypatch.setattr(t360, "run", lambda args: pytest.fail("mesure lancée"))
    for path in (tmp_path / "absent" / "x.json", tmp_path):
        with pytest.raises(SystemExit):
            t360.main(["--report", str(path)])
