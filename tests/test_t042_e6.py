"""T-042 : corpus, choix des canaux, sommes de qualité et passage TTFT, sans GPU ni WSL."""
import json
import math
import queue
import socket
import subprocess
import threading
from types import SimpleNamespace

import pytest
import torch

from bench import t042_quality as quality, t042_ttft as ttft
from bench.m1_common import dump_compact
from bench.t042_quality import CALIBRATION, CONTROL, CUT, MIXED, MODES, NAIVE, NATIVE, NGRAM, WIDTH
from p2pinfer.prefill_codec import MixedProfile

SHA = "ab" * 32
CHANNELS = (3, 700)
PROFILES = {NATIVE: None, NAIVE: MixedProfile(SHA, CUT, WIDTH, ()), MIXED: MixedProfile(SHA, CUT, WIDTH, CHANNELS)}


def test_pinned_corpus():
    try:
        subprocess.run(["git", "cat-file", "-e", quality.COMMIT], cwd=quality.ROOT, check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("historique git absent")
    for name in quality.CORPUS:
        assert quality.read_corpus(name)


def test_altered_corpus_is_refused(monkeypatch):
    monkeypatch.setattr(quality.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b"autre"))
    with pytest.raises(ValueError, match="empreinte"):
        quality.read_corpus(CALIBRATION)


def test_suites_are_disjoint_and_overlap_is_refused():
    plan = quality.Plan(calibration=2, per_document=1, positions=40, decode=4)
    documents = {name: tuple(range(1000 * i, 1000 * i + 200)) for i, name in enumerate((CALIBRATION, *CONTROL))}
    # Titre commun : la suite de contrôle doit être décalée.
    documents[CONTROL[0]] = documents[CALIBRATION][:NGRAM] + documents[CONTROL[0]]
    calibration, control, starts = quality.build_suites(documents, plan)
    assert [len(s) for s in calibration] == [41, 41] and [len(s) for s in control] == [45] * 4
    assert starts[CONTROL[0]] == [quality.STRIDE] and starts[CONTROL[1]] == [0]
    grams = [quality.ngrams(s) for s in calibration + control]
    assert len(set().union(*grams)) == sum(map(len, grams))
    # Document réduit à un extrait de la calibration : aucune suite possible.
    documents[CONTROL[2]] = documents[CALIBRATION][:45]
    with pytest.raises(ValueError, match="13-gramme"):
        quality.build_suites(documents, plan)


def test_channels_and_budget_choice():
    assert quality.rank_channels(torch.tensor([1.0, 5.0, 2.0, 5.0])) == [1, 3, 2, 0]
    rows = [dict(channels=8, kl_mean=0.2), dict(channels=32, kl_mean=0.1), dict(channels=128, kl_mean=0.1)]
    assert quality.choose(rows) == 32
    assert quality.choose([dict(channels=8, refused="E_LIMIT"), rows[2]]) == 128
    assert quality.choose([dict(channels=8, refused="E_LIMIT")]) is None


def test_quality_sums_match_direct_computation():
    rng = torch.Generator().manual_seed(1)
    ref, other = (torch.randn(70, 11, generator=rng).bfloat16() for _ in range(2))
    targets = torch.randint(0, 11, (70,), generator=rng)
    row = quality.summarize([quality.compare(ref[:66], other[:66], targets[:66], "cpu"),
                             quality.compare(ref[66:], other[66:], targets[66:], "cpu")])
    p, q = ref.double().log_softmax(-1), other.double().log_softmax(-1)
    each = torch.nn.functional.kl_div(q, p, reduction="none", log_target=True).sum(-1)
    assert row["kl_mean"] == pytest.approx(each.mean().item())
    assert row["kl_worst_suite"] == pytest.approx(max(each[:66].mean().item(), each[66:].mean().item()))
    assert row["perplexity"] == pytest.approx(math.exp(torch.nn.functional.nll_loss(q, targets).item()))
    assert row["top1_agreement"] == pytest.approx((p.argmax(-1) == q.argmax(-1)).double().mean().item())
    same = quality.summarize([quality.compare(ref, ref, targets, "cpu")])
    assert same["kl_mean"] == same["perplexity_abs_diff"] == 0 and same["top1_agreement"] == 1


class FakeStage:
    """Étage sans GPU : résidu ou logits fixés par l'entrée, avec contrôle des positions et du KV."""

    fingerprint = SHA

    def __init__(self, head, peak=None):
        self.head, self.peak, self.length, self.calls = head, peak, None, 0
        self.matrix = torch.randn(WIDTH, 50, generator=torch.Generator().manual_seed(3)) / 60

    def kv_reserve(self, _sid, _context):
        assert self.length is None
        self.length = 0

    def kv_release(self, _sid):
        self.length = None

    def forward(self, _sid, boundary, position, phase):
        (x,) = boundary.values()
        assert position == self.length and (phase is ttft.EnginePhase.PREFILL) == (position == 0)
        self.length += len(x)
        self.calls += 1
        if not self.head:
            x = torch.nn.functional.normalize(x.float()) * 60  # comme la norme finale d'un vrai modèle
            return {"logits": (x @ self.matrix).bfloat16()}
        y = torch.stack([torch.randn(WIDTH, generator=torch.Generator().manual_seed(int(t))) for t in x])
        y[:, 9] *= 500  # un canal aberrant : l'INT8 naïf doit y perdre, pas le mode mixte
        if self.peak:
            y[0, 9] = self.peak
        return {"residual_stream": y.bfloat16()}


@pytest.fixture
def cpu_compare(monkeypatch):
    original = quality.compare
    monkeypatch.setattr(quality, "compare", lambda a, b, c: original(a, b, c, "cpu"))


def quality_report(profile, budgets, modes, plan):
    """Rapport tel que main() l'écrit, relu depuis son JSON."""
    return json.loads(dump_compact(quality.build_report(
        trial=False, gpu="carte", numeric_class="classe", starts={}, counts=(1, 1), plan=plan, budgets=budgets,
        profile=profile, modes=modes, measure_s=1.0), digits=9))


def test_calibration_then_control(cpu_compare, tmp_path):
    plan = quality.Plan(calibration=1, per_document=1, positions=6, decode=3)
    head, tail = FakeStage(True), FakeStage(False)
    profile, budgets = quality.calibrate(head, tail, [tuple(range(7))])
    assert 9 in profile.outliers and [r["channels"] for r in budgets] == list(quality.BUDGETS)
    modes = quality.control_run(head, tail, [tuple(range(20, 30))], profile, plan)
    native, naive, mixed = (modes[m] for m in MODES)
    assert native["prefill"]["kl_mean"] == native["decode"]["kl_mean"] == 0
    assert naive["prefill"]["kl_mean"] > 10 * mixed["prefill"]["kl_mean"] > 0
    assert mixed["prefill"]["positions"] == 6 and mixed["decode"]["positions"] == 3
    report = quality_report(profile, budgets, modes, plan)
    assert report["quality"]["verdict"] == "non évalué" and report["quality"]["thresholds"] is None
    limits = " ".join(report["limits"])
    assert "absents du manifeste M1 signé" in limits and "un seul GPU" in limits
    path = tmp_path / "rapport.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert quality.load_profile(path, SHA) == profile


def test_peak_beyond_fp16_is_published(cpu_compare, tmp_path):
    plan = quality.Plan(calibration=1, per_document=1, positions=6, decode=3)
    head, tail = FakeStage(True, peak=70_000), FakeStage(False)
    profile, budgets = quality.calibrate(head, tail, [tuple(range(7))])
    assert profile is None and [r["refused"] for r in budgets] == ["E_LIMIT"] * 3
    modes = quality.control_run(head, tail, [tuple(range(20, 30))], profile, plan, budgets[0]["refused"])
    assert modes[MIXED] == {"refused": "E_LIMIT", "during": "calibration"}
    assert modes[NATIVE]["prefill"]["kl_mean"] == 0 < modes[NAIVE]["prefill"]["kl_mean"]
    report = quality_report(profile, budgets, modes, plan)
    assert report["profile"] is None and len(report["budgets"]) == 3
    path = tmp_path / "rapport.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="E_LIMIT"):
        quality.load_profile(path, SHA)


def test_peak_seen_only_by_the_control(cpu_compare):
    plan = quality.Plan(calibration=1, per_document=1, positions=6, decode=3)
    modes = quality.control_run(FakeStage(True, peak=70_000), FakeStage(False), [tuple(range(20, 30))],
                                MixedProfile(SHA, CUT, WIDTH, (3, 9)), plan)
    assert modes[MIXED] == {"refused": "E_LIMIT", "during": "contrôle", "suite": 0}


def test_frozen_profile_is_bound(tmp_path):
    path = tmp_path / "profil.json"

    def write(trial=False, mixed=None, **change):
        record = quality.profile_record(PROFILES[MIXED]) | change
        path.write_text(json.dumps({"trial": trial, "profile": record, "modes": {MIXED: mixed or {}}}), encoding="utf-8")

    write()
    assert quality.load_profile(path, SHA) == PROFILES[MIXED]
    with pytest.raises(ValueError, match="manifeste"):
        quality.load_profile(path, "cd" * 32)
    write(channels=[3, 701])
    with pytest.raises(ValueError, match="incompatible"):
        quality.load_profile(path, SHA)
    write(mixed={"refused": "E_LIMIT", "during": "contrôle", "suite": 3})
    with pytest.raises(ValueError, match="refusé"):
        quality.load_profile(path, SHA)
    write(trial=True)
    assert quality.load_profile(path, SHA, trial=True) == PROFILES[MIXED]
    with pytest.raises(ValueError, match="essai"):
        quality.load_profile(path, SHA)


@pytest.fixture
def lab():
    pytest.importorskip("noise")
    near, far = ttft.open_channels(*socket.socketpair())
    seen, results = [], queue.Queue()

    def infer(_, x):
        seen.append(x)
        return 7

    thread = threading.Thread(target=ttft.serve_tail, args=(far, None, PROFILES, (8, 20), results, infer), daemon=True)
    thread.start()
    yield SimpleNamespace(near=near, seen=seen, results=results)
    near.close()
    thread.join(10)
    far.close()
    assert not thread.is_alive()


def test_passage_over_noise(lab):
    head, tail, ids = FakeStage(True), FakeStage(False), torch.arange(20)
    source = quality.run_stage(head, "token_ids", ids)[0]
    for mode in MODES:
        row, token = ttft.passage(lab.near, head, tail, ids, mode, PROFILES, lab.results)
        received, size = lab.seen.pop(), ttft.payload_bytes(PROFILES, mode, 20)
        assert token == 7 and head.length is None and tail.length is None
        assert row["payload_bytes"] == size
        # Deux octets de longueur et seize d'étiquette par enregistrement Noise.
        assert row["sent_bytes"] == ttft.HEADER.size + 18 + size + 18 * math.ceil(size / 65519)
        assert sum(row[k] for k in ttft.STEPS) == pytest.approx(row["ttft_ms"])
        assert torch.equal(received, source) == (mode == NATIVE)
    assert ttft.payload_bytes(PROFILES, NAIVE, 20) < ttft.payload_bytes(PROFILES, MIXED, 20) < 20 * WIDTH * 2


def test_unknown_length_stops_the_tail(lab):
    head, tail = FakeStage(True), FakeStage(False)
    with pytest.raises(RuntimeError, match="second étage") as caught:
        ttft.passage(lab.near, head, tail, torch.arange(9), NATIVE, PROFILES, lab.results)
    assert "hors banc" in str(caught.value.__cause__)
    assert head.length is None and tail.length is None and not lab.seen


def test_only_the_last_position_reaches_the_head():
    shapes = []

    def lm_head(x):
        shapes.append(tuple(x.shape))
        return x

    session = SimpleNamespace(length=0, cache=None)
    body = lambda inputs_embeds, **_: SimpleNamespace(last_hidden_state=inputs_embeds)  # noqa: E731
    engine = SimpleNamespace(_lock=threading.Lock(), _sessions={ttft.SID: session},
                             model=SimpleNamespace(model=body, lm_head=lm_head))
    x = torch.zeros(5, 4)
    x[-1, 2] = 1
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, "cuda", lambda self: self)
        assert ttft.first_token(engine, x) == 2
    assert shapes == [(1, 1, 4)] and session.length == 5


def test_forecast_link_and_time_criterion():
    raw = ttft.payload_bytes(PROFILES, NATIVE, 512)
    assert raw == 512 * WIDTH * 2
    assert ttft.serial_ms(raw) == pytest.approx(raw * 8 / 20_000, rel=0.06)
    assert ttft.predict(100, raw) == pytest.approx(130 + ttft.serial_ms(raw))
    good = {"rtt_ms_median": 30.2, "mbit_measured": 19.1}
    assert ttft.check_link(good) is good
    for bad in ({"rtt_ms_median": 60}, {"mbit_measured": 95}):
        with pytest.raises(RuntimeError):
            ttft.check_link(good | bad)
    assert ttft.time_criterion(PROFILES, NAIVE, 512, 10)["met"]
    assert not ttft.time_criterion(PROFILES, MIXED, 512, 1000)["met"]


def test_summary_reports_gain_and_raw_samples():
    def run(total):
        return dict.fromkeys(ttft.STEPS, total / 6) | dict(ttft_ms=total, payload_bytes=10, sent_bytes=12)

    samples = {(512, m): [run(t), run(t + 2)] for m, t in zip(MODES, (200.0, 100.0, 120.0))}
    rows = ttft.summarize(samples, {c: 100.0 for c in samples}, dict.fromkeys(samples, True), PROFILES)
    assert [r["ttft_median_ms"] for r in rows] == [201, 101, 121]
    assert "ttft_gain_ms" not in rows[0] and rows[2]["ttft_gain_ms"] == 80
    assert rows[1]["ttft_ms"] == [100, 102] and rows[1]["relative_error"] == pytest.approx(0.01)
    report = json.loads(dump_compact(ttft.build_report(
        trial=False, gpu="carte", numeric_class="classe", profile=PROFILES[MIXED], links=({}, {}, {}),
        netem={"kernel": "noyau", "congestion": "cubic"}, packets={}, gpu_states=[], blocks=2, bare_runs=1,
        order=[[2, 0, 1], [1, 2, 0]], rows=rows)))
    assert report["decision"]["mode"] == "NONE" and report["order"][0] == [2, 0, 1]
    assert report["quality"]["verdict"] == "non évalué" and report["quality"]["thresholds"] is None
    limits = " ".join(report["limits"])
    for text in ("absents du manifeste M1 signé", "un seul GPU", "lien simulé", "connexion TCP unique"):
        assert text in limits
    assert "sans terme de démarrage lent" in report["forecast"]
