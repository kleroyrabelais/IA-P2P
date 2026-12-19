"""Agent Rust (T-055) : parité des quotas avec ``p2pinfer.host_quota`` et recette courte du binaire.

Les vecteurs ``tests/data/agent_quota_vectors.json`` sont calculés par les fonctions Python et relus
par les tests Rust (``agent/src/quota.rs``). Les régénérer : ``py tests/test_agent_quota.py``.

Les tests du binaire sont ignorés s'il n'est pas compilé (``cargo build`` dans ``agent/``, ou chemin
dans ``P2PINFER_AGENT``).
"""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "bench"):
    sys.path.insert(0, str(_p))

import t055_agent_quota as bench  # noqa: E402

from p2pinfer.errors import P2PError  # noqa: E402
from p2pinfer.host_quota import (  # noqa: E402
    QuotaSpec, cgroup_cpu_max, check_ram_covers_vram, windows_cpu_affinity, windows_cpu_rate,
)
from p2pinfer.memory import GIB, MIB  # noqa: E402

VECTORS = ROOT / "tests" / "data" / "agent_quota_vectors.json"
SMT8 = [0b11 << (2 * i) for i in range(8)]
SMT4 = SMT8[:4]
HYBRID = [0b11, 0b1100, 1 << 4, 1 << 5, 1 << 6, 1 << 7]   # 2 cœurs SMT et 4 cœurs simples


def expected(fn, *args):
    try:
        return fn(*args)
    except P2PError as exc:
        return {"error": exc.code.value}


def build_vectors() -> dict:
    percents = (0.01, 1, 2.675, 6.25, 12.5, 25, 30, 33.335, 37.5, 50, 93.75, 99, 100)
    affinity = [(pct, cores, masks) for pct in percents
                for cores, masks in ((8, SMT4), (8, []), (16, SMT8), (16, []), (8, HYBRID))]
    affinity += [(50, 8, bad) for bad in ([0b11, 0b110, 0b11111000], [0b11], SMT8, [0] + SMT4)]
    affinity += [(50, 64, []), (100, 64, []), (50, 1, []), (50, 65, []), (99.9, 128, []), (100, 128, []), (25, 0, [])]
    cpu_max = [(pct, cores) for pct in percents + (0.5, 0.1) for cores in (1, 4, 8, 16, 65536)]
    cpu_max += [(10, 0), (10, 65537)]
    cpu_max += [(91.66666666666667, 12), (39.682539682539684, 63)]   # un ULP d'écart à la lecture change le quota
    quotas = [{}, {"cpu_percent": 25}, {"cpu_percent": 0.01, "ram_bytes": 16 * MIB, "vram_bytes": MIB},
              {"cpu_percent": None, "ram_bytes": 1 << 50, "vram_bytes": None}]
    quotas += [{"cpu_percent": v} for v in (True, "50", [], 0, -5, 0.009, 100.01)]
    quotas += [{"ram_bytes": v} for v in (True, "1", 1.5e9, 0, -1, 16 * MIB - 1, (1 << 50) + 1)]
    quotas += [{"vram_bytes": v} for v in (False, 0, MIB - 1, 2.0)]
    floor = 12 * GIB + 4 * GIB + GIB
    ram = [({"ram_bytes": r, "vram_bytes": 4 * GIB}, plat) for r in (floor, floor - 1) for plat in ("windows", "linux")]
    ram += [({"ram_bytes": GIB}, "windows"), ({"vram_bytes": 4 * GIB}, "windows")]
    return {
        "cpu_rate": [{"cpu_percent": p, "attendu": windows_cpu_rate(p)} for p in percents + (0.015, 0.025, 12.345)],
        "affinity": [{"cpu_percent": p, "logical_cores": n, "core_masks": m,
                      "attendu": expected(windows_cpu_affinity, p, n, m)} for p, n, m in affinity],
        "cpu_max": [{"cpu_percent": p, "logical_cores": n, "attendu": expected(cgroup_cpu_max, p, n)}
                    for p, n in cpu_max],
        "quota": [{"quota": q, "attendu": expected(lambda q=q: QuotaSpec(**q).to_dict())} for q in quotas],
        "ram_covers_vram": [{"quota": q, "platform": p, "host_ram_bytes": 12 * GIB,
                             "attendu": expected(check_ram_covers_vram, QuotaSpec(**q), 12 * GIB, p)} for q, p in ram],
    }


def test_shared_vectors_match_python():
    assert json.loads(VECTORS.read_text(encoding="utf-8")) == build_vectors()


def test_bench_refuses_a_binary_older_than_its_sources(tmp_path, monkeypatch, capsys):
    (tmp_path / "src" / "sub").mkdir(parents=True)
    files = [tmp_path / n for n in ("Cargo.toml", "Cargo.lock", "src/main.rs", "src/sub/x.rs")]
    binary = tmp_path / "agent.exe"
    for f in (*files, binary):
        f.touch()
        os.utime(f, (1000, 1000))
    assert bench.newer_sources(binary, tmp_path) == []
    for f in files:
        os.utime(f, (1001, 1001))
        assert bench.newer_sources(binary, tmp_path) == [f.relative_to(tmp_path).as_posix()]
        os.utime(f, (1000, 1000))
    os.utime(binary, (1, 1))   # plus ancien que les vraies sources du dépôt
    monkeypatch.setenv("P2PINFER_AGENT", str(binary))
    with pytest.raises(SystemExit):
        bench.main([])
    assert "src/main.rs" in capsys.readouterr().err


# --- binaire ----------------------------------------------------------------------------------------

AGENT = bench.find_agent()
needs_agent = pytest.mark.skipif(
    AGENT is None or bool(bench.newer_sources(AGENT)),
    reason="binaire de l'agent absent ou plus ancien que ses sources (cargo build dans agent/, ou P2PINFER_AGENT)")


@pytest.fixture
def agent():
    try:
        with bench.Agent(AGENT, lock_timeout_s=60) as a:
            yield a
    except bench.Refused as exc:
        if exc.code == "E_UNSUPPORTED":
            pytest.skip("confinement indisponible ici (cgroup non délégué)")
        raise


def worker_args(start=0, end=4):
    return {"python": sys.executable, "pythonpath": str(ROOT / "src"),
            "args": ["--seed", "7", "--start", str(start), "--end", str(end)]}


@needs_agent
def test_inventory_without_argument_is_unchanged():
    out = subprocess.run([str(AGENT)], capture_output=True, timeout=30, check=True).stdout
    report = json.loads(out)
    assert list(sorted(report)) == ["cpu", "gpu", "ram", "schema_version"] and report["schema_version"] == 1
    assert report["cpu"]["logical_cores"] == os.cpu_count()


@needs_agent
@pytest.mark.parametrize("quota, code", [
    ({"cpu_percent": 0}, "E_LIMIT"), ({"ram_bytes": True}, "E_MALFORMED"), ({"vram_bytes": GIB}, "E_UNSUPPORTED"),
])
def test_invalid_quota_is_refused_before_launch(agent, quota, code):
    with pytest.raises(bench.Refused) as e:
        agent.start("w", quota=quota, **worker_args())
    assert e.value.code == code
    with pytest.raises(bench.Refused):
        agent.stats("w")


@needs_agent
def test_real_workers_serve_under_quota_then_stop(agent):
    pytest.importorskip("torch")
    from p2pinfer.model import ModelConfig
    from p2pinfer.pipeline_client import PipelineClient, PipelineConfig
    from p2pinfer.sampling import SamplingParams

    n = ModelConfig().n_layers
    quota = {"cpu_percent": 25, "ram_bytes": 4 * GIB}
    a, b = (agent.start(i, quota=quota, **worker_args(0, n)) for i in "ab")
    if sys.platform == "win32":
        assert int(a["affinity_mask"], 16) & int(b["affinity_mask"], 16) == 0
    tokens = []
    for w in (a, b):
        with PipelineClient(PipelineConfig.for_local_model(ModelConfig(), 7, w["port"], timeout_s=20)) as c:
            got = []
            c.generate([1, 2, 3], 4, SamplingParams(temperature=0.0), on_token=lambda i, t: got.append(t))
            tokens.append(got)
    assert tokens[0] == tokens[1] and len(tokens[0]) == 4
    assert agent.stats("a")["cpu_time_s"] > 0
    report = agent.stop("a")
    assert report["complete"] and report["kv_reserved_bytes"] == 0
    assert [s["step"] for s in report["steps"]] == list(bench.STOP_STEPS)
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", a["port"]), timeout=1)
    assert agent.close() == {"event": "shutdown", "remaining": 0}   # arrête aussi « b »


@needs_agent
def test_real_worker_refusal_is_relayed(agent):
    pytest.importorskip("torch")
    with pytest.raises(bench.Refused) as e:
        agent.start("w", quota={}, **worker_args(3, 2))
    assert e.value.code.startswith("E_") and "worker refusé" in str(e.value)


if __name__ == "__main__":
    VECTORS.parent.mkdir(exist_ok=True)
    rows = ",\n".join(f'"{k}":[\n' + ",\n".join(json.dumps(c) for c in cases) + "\n]" for k, cases in build_vectors().items())
    VECTORS.write_text("{\n" + rows + "\n}\n", encoding="utf-8", newline="\n")
