"""T-055 : recette des quotas de l'agent Rust (``p2pinfer-agent supervise``), CDC §5.3 et §5.5.

Mêmes critères que T-046 (``t046_quota_recette.THRESHOLDS``), fixés avant la mesure (``CRITERIA``) :
médiane CPU ≤ plafond + 5 points sur 2 s à partir du début de la charge. Tout passe par le binaire.

* Windows : vrais workers ``python -m p2pinfer.worker``. La charge CPU ou RAM tourne dans le
  processus du worker, démarrée par un ``sitecustomize`` temporaire placé dans ``PYTHONPATH``.
* WSL2, où torch est absent : faux worker qui parle le même protocole (``ready``, ``drain``,
  ``drained``), déclaré dans le rapport. WSL2 ne vaut pas recette d'un Linux natif.

Environ une minute et demie sous Windows, une minute sous WSL2, machine calme ::

    py bench/t055_agent_quota.py --out bench/results/t055_agent_quota_windows11.json
    systemd-run --user --scope -p Delegate=yes python3 bench/t055_agent_quota.py --out ...   # Linux

``--essai`` joue une répétition de chaque scénario, pour vérifier le banc : rapport non publiable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench"))

from m1_common import dump_compact  # noqa: E402
from t046_cpu_window import machine_load  # noqa: E402
from t046_quota_recette import THRESHOLDS, dist, git_commit, host_info, is_wsl, os_info, run_text  # noqa: E402

from p2pinfer.host_quota import STOP_STEPS  # noqa: E402
from p2pinfer.memory import GIB  # noqa: E402

WINDOWS = sys.platform == "win32"
SECONDS = 2.0
CORES = os.cpu_count() or 1
SEED = 7
CRITERIA = {
    "cpu": f"médiane ≤ plafond + {THRESHOLDS['cpu_tolerance_points']} points sur {SECONDS} s depuis le début de la "
           "charge ; non évalué si la charge n'atteint pas la moitié du plafond",
    "pair": "même critère pour chacun des deux workers simultanés ; masques d'affinité disjoints (Windows)",
    "ram": ("MemoryError à chaque essai, worker vivant, pic du job ≤ plafond × 1,05" if WINDOWS else
            "worker tué par l'OOM du cgroup à chaque essai, memory.peak ≤ plafond") + ", agent et worker voisin vivants",
    "stop": "quatre étapes complètes dans l'ordre, 0 processus restant, port fermé, 0 octet de KV ; durées publiées, "
            "aucune promise",
    "agent_death": "agent tué en charge : worker mort en moins de 10 s",
}

# Charge commandée par le banc sur une connexion TCP locale ; s'exécute dans le processus du worker.
LOAD = '''
import hashlib, os, socket, threading, time

def cpu(f, seconds, n):
    block, count, gate = bytes(1 << 20), [0] * n, threading.Barrier(n + 1)
    def work(i):
        gate.wait()
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            hashlib.sha256(block)
            count[i] += 1
    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(n)]
    [t.start() for t in threads]
    gate.wait()
    f.write("go\\n"); f.flush()
    [t.join() for t in threads]
    f.write(f"done {sum(count)}\\n"); f.flush()

def ram(f, step, limit):
    blocks = []
    try:
        while len(blocks) * step < limit:
            b = bytearray(step)
            b[::4096] = b"\\x01" * len(range(0, step, 4096))
            blocks.append(b)
        out = "allocated"
    except MemoryError:
        out = "memory_error"
    n = len(blocks) * step
    blocks.clear()
    f.write(f"{out} {n}\\n"); f.flush()

def serve():
    with socket.create_connection(("127.0.0.1", int(os.environ["T055_LOAD_PORT"]))) as s, s.makefile("rw") as f:
        for line in f:
            name, a, b = line.split()
            cpu(f, float(a), int(b)) if name == "cpu" else ram(f, int(a), int(b))

def start():
    threading.Thread(target=serve, daemon=True).start()
'''
SITECUSTOMIZE = '''
import sys
if "p2pinfer.worker" in sys.orig_argv:
    import t055_load
    t055_load.start()
'''
FAKE_WORKER = '''
import json, os, socket, sys
import t055_load
t055_load.start()
s = socket.create_server(("127.0.0.1", 0))
say = lambda **kw: print(json.dumps(kw), flush=True)
say(event="ready", host="127.0.0.1", port=s.getsockname()[1], partition=[0, 4])
for line in sys.stdin:
    if line.strip() == "drain":
        s.close()
        steps = ("close_admissions", "cancel_compute", "release_allocations")
        say(event="drained", complete=True, sessions=0, kv_reserved_bytes=0,
            steps=[{"step": n, "ok": True, "duration_ms": 0.0, "error": None} for n in steps])
os._exit(0)
'''


class Refused(Exception):
    """Refus explicite de l'agent."""

    def __init__(self, event: dict) -> None:
        self.code = event.get("code", "?")
        super().__init__(f"{self.code}: {event.get('message', event)}")


def find_agent() -> Optional[Path]:
    """``P2PINFER_AGENT``, sinon le binaire debug le plus récent sous ``agent/target``."""
    if env := os.environ.get("P2PINFER_AGENT"):
        if not Path(env).is_file():
            raise FileNotFoundError("P2PINFER_AGENT ne désigne pas un fichier")
        return Path(env)
    name = "p2pinfer-agent" + (".exe" if WINDOWS else "")
    found = [p for depth in ("", "*/", "*/*/") for p in (ROOT / "agent" / "target").glob(f"{depth}debug/{name}")]
    return max(found, key=lambda p: p.stat().st_mtime, default=None)


def newer_sources(binary: Path, crate: Path = ROOT / "agent") -> list[str]:
    """Sources de l'agent modifiées après la compilation de ``binary`` : il ne vient pas du code présent."""
    built = binary.stat().st_mtime
    other_os = "cgroup.rs" if WINDOWS else "job.rs"   # non compilé ici : cargo ne relie pas le binaire pour lui
    sources = [crate / "Cargo.toml", crate / "Cargo.lock", *sorted((crate / "src").rglob("*.rs"))]
    return [p.relative_to(crate).as_posix() for p in sources if p.stat().st_mtime > built and p.name != other_os]


class Agent:
    """Client d'un agent en mode ``supervise`` : une commande à la fois."""

    def __init__(self, binary: Path, lock_timeout_s: float = 0.0) -> None:
        deadline = time.monotonic() + lock_timeout_s
        while True:
            self.proc = subprocess.Popen([str(binary), "supervise"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self.events: queue.Queue = queue.Queue()
            threading.Thread(target=self._read, args=(self.proc, self.events), daemon=True).start()
            first = self.events.get(timeout=30)
            if first.get("event") == "supervising":
                return
            self.kill()
            if first.get("code") != "E_INVALID_STATE" or time.monotonic() > deadline:
                raise Refused(first)   # E_INVALID_STATE : un autre agent tient le verrou de l'hôte
            time.sleep(0.1)

    @staticmethod
    def _read(proc: subprocess.Popen, events: queue.Queue) -> None:
        for line in proc.stdout:
            events.put(json.loads(line))
        events.put({"event": "eof"})

    def request(self, timeout: float = 90, **cmd: Any) -> dict:
        self.proc.stdin.write(json.dumps(cmd).encode() + b"\n")
        self.proc.stdin.flush()
        event = self.events.get(timeout=timeout)
        if event["event"] in ("error", "eof"):
            raise Refused(event)
        return event

    def start(self, wid: str, **kw: Any) -> dict:
        return self.request(cmd="start", id=wid, **kw)

    def stats(self, wid: str) -> dict:
        return self.request(cmd="stats", id=wid)

    def stop(self, wid: str) -> dict:
        return self.request(cmd="stop", id=wid)

    def close(self) -> dict:
        """Ferme l'entrée standard : l'agent arrête tous les workers. Renvoie son dernier événement."""
        last: dict = {}
        if not self.proc.stdin.closed:
            self.proc.stdin.close()
            while (event := self.events.get(timeout=60))["event"] != "eof":
                last = event
            self.proc.wait(timeout=10)
            self.proc.stdout.close()
        return last

    def kill(self) -> None:
        self.proc.kill()
        self.proc.wait()
        self.proc.stdin.close()

    def __enter__(self) -> "Agent":
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            self.close()
        finally:
            if self.proc.poll() is None:
                self.kill()


class Loaded:
    """Un worker lancé par l'agent et sa connexion de charge."""

    listener: socket.socket      # ouvert par ``main``
    command: dict[str, Any]

    def __init__(self, agent: Agent, wid: str, quota: dict) -> None:
        self.agent, self.wid = agent, wid
        self.started = agent.start(wid, quota=quota, **self.command)
        self.listener.settimeout(30)
        self.sock, _ = self.listener.accept()
        self.sock.settimeout(60)
        self.file = self.sock.makefile("rw")

    def send(self, *words: Any) -> None:
        self.file.write(" ".join(map(str, words)) + "\n")
        self.file.flush()

    def line(self) -> list[str]:
        """Réponse de la charge ; vide si le worker est mort."""
        try:
            return self.file.readline().split()
        except ConnectionError:
            return []

    def stop(self) -> dict:
        report = self.agent.stop(self.wid)
        self.disconnect()
        return report

    def disconnect(self) -> None:
        try:
            self.file.close()
        except OSError:
            pass
        self.sock.close()


def cpu_shares(workers: list[Loaded]) -> list[float]:
    """Part CPU (% de la machine) de chaque conteneur, de « go » à « done », charges simultanées."""
    for w in workers:
        w.send("cpu", SECONDS, CORES)
    begin, shares = [], []
    for w in workers:
        if w.line() != ["go"]:
            raise RuntimeError("charge CPU : signal « go » absent")
        begin.append(w.agent.stats(w.wid))
    for w, t0 in zip(workers, begin):
        if w.line()[:1] != ["done"]:
            raise RuntimeError("charge CPU : signal « done » absent")
        t1 = w.agent.stats(w.wid)
        shares.append(100 * (t1["cpu_time_s"] - t0["cpu_time_s"]) / ((t1["t_s"] - t0["t_s"]) * CORES))
    return shares


def cpu_verdict(shares: list[float], cap: float) -> str:
    median = statistics.median(shares)
    if median < cap / 2:
        return "not_evaluated"   # charge insuffisante : le plafond n'a pas été éprouvé
    return "pass" if median <= cap + THRESHOLDS["cpu_tolerance_points"] else "fail"


def worst(verdicts: list[str]) -> str:
    return next((v for v in ("fail", "not_evaluated") if v in verdicts), "pass")


def cpu_scenario(agent: Agent, cap: float, repeats: int) -> dict:
    w = Loaded(agent, "cpu", {"cpu_percent": cap})
    shares = [cpu_shares([w])[0] for _ in range(repeats)]
    w.stop()
    return {"id": f"cpu_cap_{cap:g}", "criterion": "cpu", "quota": {"cpu_percent": cap}, "share_percent": dist(shares),
            "mechanism": w.started["mechanisms"]["cpu"], "affinity_mask": w.started["affinity_mask"],
            "verdict": cpu_verdict(shares, cap)}


def pair_scenario(agent: Agent, repeats: int) -> dict:
    cap = 25.0
    pair = [Loaded(agent, wid, {"cpu_percent": cap}) for wid in ("a", "b")]
    trials = [cpu_shares(pair) for _ in range(repeats)]
    masks = [w.started["affinity_mask"] for w in pair]
    for w in pair:
        w.stop()
    verdicts = [cpu_verdict([t[i] for t in trials], cap) for i in (0, 1)]
    disjoint = int(masks[0], 16) & int(masks[1], 16) == 0 if WINDOWS else None
    if disjoint is False:
        verdicts.append("fail")
    return {"id": "cpu_two_workers_25", "criterion": "pair", "quota": {"cpu_percent": cap}, "affinity_masks": masks,
            "masks_disjoint": disjoint, "share_percent": [dist([t[i] for t in trials]) for i in (0, 1)],
            "verdict": worst(verdicts)}


def ram_scenario(agent: Agent, repeats: int) -> dict:
    # Un vrai worker charge torch : 4 Gio, comme l'arrêt de T-046. Le faux worker garde les 512 Mio de T-046.
    cap, step = 4 * GIB if WINDOWS else THRESHOLDS["ram_cap_bytes"], THRESHOLDS["ram_step_bytes"]
    sibling = Loaded(agent, "voisin", {"cpu_percent": 10})
    outcomes, peaks = [], []
    w: Optional[Loaded] = None
    for _ in range(repeats):
        w = w or Loaded(agent, "ram", {"ram_bytes": cap, "cpu_percent": 50})
        w.send("ram", step, 2 * cap)
        answer = w.line()
        stats = agent.stats("ram")
        peaks.append(stats["peak_memory_bytes"] or 0)
        outcomes.append(answer[0] if answer else "oom_killed" if stats["oom_kills"] else "lost")
        if WINDOWS and not stats["running"]:
            outcomes[-1] = "worker_dead"
        if not stats["running"]:   # Linux : worker tué, un neuf par essai
            w.stop()
            w = None
    if w:
        w.stop()
    alive = agent.stats("voisin")["running"]
    sibling.stop()
    limit = cap * (1 + THRESHOLDS["ram_peak_tolerance"]) if WINDOWS else cap
    ok = set(outcomes) == {"memory_error" if WINDOWS else "oom_killed"} and max(peaks) <= limit and alive
    return {"id": "ram_cap", "criterion": "ram", "quota": {"ram_bytes": cap}, "step_bytes": step,
            "outcomes": {o: outcomes.count(o) for o in sorted(set(outcomes))}, "peak_bytes": dist([float(p) for p in peaks]),
            "sibling_alive": alive, "verdict": "pass" if ok else "fail"}


def generate_until(stop: threading.Event, port: int, started: threading.Event) -> None:
    """Génération continue sur le vrai worker, interrompue par son arrêt."""
    from p2pinfer.errors import P2PError
    from p2pinfer.model import ModelConfig
    from p2pinfer.pipeline_client import PipelineClient, PipelineConfig
    from p2pinfer.sampling import SamplingParams
    try:
        with PipelineClient(PipelineConfig.for_local_model(ModelConfig(), SEED, port, timeout_s=20)) as c:
            while not stop.is_set():
                c.generate([1, 2, 3], 100, SamplingParams(temperature=0.0), on_token=lambda i, t: started.set())
    except P2PError:
        pass   # lien coupé par l'arrêt : attendu


def stop_scenario(agent: Agent, repeats: int) -> dict:
    complete = leftovers = closed = in_load = 0
    kv: list[Any] = []
    totals: list[float] = []
    steps: dict[str, list[float]] = {s: [] for s in STOP_STEPS}
    for _ in range(repeats):
        w = Loaded(agent, "stop", {"cpu_percent": 50, "ram_bytes": 4 * GIB})
        started, done = threading.Event(), threading.Event()
        if WINDOWS:
            th = threading.Thread(target=generate_until, args=(done, w.started["port"], started), daemon=True)
            th.start()
            in_load += started.wait(20)
        else:
            w.send("cpu", 30, CORES)
            in_load += w.line() == ["go"]
        report = w.stop()
        done.set()
        if WINDOWS:
            th.join(20)
        complete += report["complete"] and [s["step"] for s in report["steps"]] == list(STOP_STEPS)
        leftovers += not report["released"]   # faux seulement si un processus a survécu à l'étape 4
        kv.append(report["kv_reserved_bytes"])
        for s in report["steps"]:
            steps[s["step"]].append(s["duration_ms"])
        totals.append(sum(s["duration_ms"] for s in report["steps"]))
        try:
            socket.create_connection(("127.0.0.1", w.started["port"]), timeout=1).close()
        except OSError:
            closed += 1
    ok = complete == closed == in_load == repeats and leftovers == 0 and set(kv) == {0}
    return {"id": "local_stop", "criterion": "stop", "quota": {"cpu_percent": 50, "ram_bytes": 4 * GIB}, "repeats": repeats,
            "load": "génération continue" if WINDOWS else "charge CPU (faux worker)", "stopped_in_load": in_load,
            "complete": complete, "containers_not_emptied": leftovers, "ports_closed": closed,
            "kv_reserved_bytes_max": max((k for k in kv if k is not None), default=None),
            "steps_ms": {s: {k: v for k, v in dist(x).items() if k in ("median", "max")} for s, x in steps.items()},
            "total_ms": dist(totals), "verdict": "pass" if ok else "fail"}


def death_scenario(binary: Path, repeats: int) -> dict:
    delays: list[float] = []
    for _ in range(repeats):
        agent = Agent(binary, lock_timeout_s=10)
        w = Loaded(agent, "w", {"cpu_percent": 50})
        w.send("cpu", 60, CORES)
        assert w.line() == ["go"]
        w.sock.settimeout(10)
        t0 = time.perf_counter()
        agent.kill()
        try:
            dead = not w.line()
        except TimeoutError:
            dead = False
        if dead:
            delays.append((time.perf_counter() - t0) * 1e3)
        w.disconnect()
    return {"id": "agent_death", "criterion": "agent_death", "repeats": repeats, "orphans": repeats - len(delays),
            "worker_dead_ms": dist(delays), "verdict": "pass" if len(delays) == repeats else "fail"}


def run(binary: Path, trial: bool) -> list[dict]:
    n, few = (1, 1) if trial else (5, 3)
    with Agent(binary, lock_timeout_s=10) as agent:
        out = [cpu_scenario(agent, cap, n) for cap in (25.0, 50.0)]
        out += [pair_scenario(agent, few), ram_scenario(agent, n), stop_scenario(agent, n)]
    return out + [death_scenario(binary, few)]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--essai", action="store_true", help="une répétition par scénario ; rapport non publiable")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    binary = find_agent()
    if binary is None:
        ap.error("binaire de l'agent absent : cargo build dans agent/, ou P2PINFER_AGENT")
    if newer := newer_sources(binary):
        ap.error(f"binaire plus ancien que {', '.join(newer)} : relancer cargo build dans agent/")
    load, t0 = machine_load(), time.monotonic()
    with tempfile.TemporaryDirectory() as tmp, socket.create_server(("127.0.0.1", 0)) as listener:
        (Path(tmp) / "t055_load.py").write_text(LOAD, encoding="utf-8")
        if WINDOWS:
            from p2pinfer.model import ModelConfig
            (Path(tmp) / "sitecustomize.py").write_text(SITECUSTOMIZE, encoding="utf-8")
            path, args = [tmp, str(ROOT / "src")], ["--seed", str(SEED), "--start", "0", "--end", str(ModelConfig().n_layers)]
        else:
            (Path(tmp) / "p2pinfer").mkdir()
            (Path(tmp) / "p2pinfer" / "__init__.py").touch()
            (Path(tmp) / "p2pinfer" / "worker.py").write_text(FAKE_WORKER, encoding="utf-8")
            path, args = [tmp], []
        os.environ["T055_LOAD_PORT"] = str(listener.getsockname()[1])
        Loaded.listener = listener
        Loaded.command = {"python": sys.executable, "pythonpath": os.pathsep.join(path), "args": args}
        scenarios = run(binary, a.essai)
    # Fichiers non suivis compris : un module jamais commité change aussi le binaire ou le banc.
    dirty = run_text(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "bench", "agent", ":!bench/results"])
    notes = ["Build debug de l'agent ; aucun GPU utilisé."]
    if is_wsl():
        notes.append("WSL2 ne vaut pas recette d'un Linux natif (ADR-0005).")
    if not WINDOWS:
        notes.append("Faux worker parlant le protocole du vrai (torch absent) : l'arrêt n'y mesure ni KV ni calcul réels.")
    report = {
        "schema_version": 1, "task": "T-055", "essai": a.essai, "commit": git_commit(),
        "code_dirty": None if dirty is None else bool(dirty),
        "agent_binary": binary.relative_to(ROOT).as_posix() if binary.is_relative_to(ROOT) else binary.name,
        "agent_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "os": os_info(), "host": host_info(),
        "machine_load_before_percent": load, "worker": "python -m p2pinfer.worker" if WINDOWS else "faux worker",
        "criteria": CRITERIA, "cpu_window_s": SECONDS, "duration_s": time.monotonic() - t0, "scenarios": scenarios,
        "verdict": worst([s["verdict"] for s in scenarios]), "notes": notes,
    }
    text = dump_compact(report)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    for s in scenarios:
        print(f"{s['id']:<20} {s['verdict']}")
    print(text if not a.out else f"durée {report['duration_s']:.0f} s")
    return 0 if report["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
