"""Quotas de l'hôte (T-046, CDC §5.3, §5.5) : spécification, capacités, moteurs OS, VRAM, arrêt."""

import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from p2pinfer import host_quota as hq
from p2pinfer.errors import AdmissionError, ErrorCode, P2PError
from p2pinfer.host_quota import (
    STOP_STEPS, ConfinedProcess, QuotaSpec, VramGuard, VramSample, capabilities, cgroup_cpu_max,
    check_supported, local_stop, nvidia_smi_probe, own_cgroup, windows_cpu_rate,
)
from p2pinfer.memory import GIB, MIB, display_reserve, host_budget

WINDOWS = sys.platform == "win32"
LINUX = sys.platform.startswith("linux")


def code(exc):
    return exc.value.code


# --- QuotaSpec ---------------------------------------------------------------------------------

def test_quota_spec_accepts_valid_values():
    q = QuotaSpec(cpu_percent=25, ram_bytes=512 * MIB, vram_bytes=4 * GIB)
    assert q.cpu_percent == 25.0 and isinstance(q.cpu_percent, float)
    assert q.os_limits
    assert q.to_dict() == {"cpu_percent": 25.0, "ram_bytes": 512 * MIB, "vram_bytes": 4 * GIB}
    assert not QuotaSpec().os_limits
    assert not QuotaSpec(vram_bytes=GIB).os_limits


@pytest.mark.parametrize("kw, expected", [
    ({"cpu_percent": True}, ErrorCode.E_MALFORMED),
    ({"cpu_percent": "50"}, ErrorCode.E_MALFORMED),
    ({"cpu_percent": math.nan}, ErrorCode.E_MALFORMED),
    ({"cpu_percent": math.inf}, ErrorCode.E_MALFORMED),
    ({"cpu_percent": 0}, ErrorCode.E_LIMIT),
    ({"cpu_percent": -5}, ErrorCode.E_LIMIT),
    ({"cpu_percent": 100.01}, ErrorCode.E_LIMIT),
    ({"ram_bytes": True}, ErrorCode.E_MALFORMED),
    ({"ram_bytes": 1.5e9}, ErrorCode.E_MALFORMED),
    ({"ram_bytes": 0}, ErrorCode.E_LIMIT),
    ({"ram_bytes": -1}, ErrorCode.E_LIMIT),
    ({"ram_bytes": MIB}, ErrorCode.E_LIMIT),          # sous le minimum de 16 Mio
    ({"ram_bytes": 1 << 51}, ErrorCode.E_LIMIT),
    ({"vram_bytes": 0}, ErrorCode.E_LIMIT),
    ({"vram_bytes": False}, ErrorCode.E_MALFORMED),
])
def test_quota_spec_rejects_invalid_values(kw, expected):
    with pytest.raises(AdmissionError) as e:
        QuotaSpec(**kw)
    assert code(e) is expected


def test_cpu_conversions():
    assert windows_cpu_rate(25) == 2500
    assert windows_cpu_rate(0.01) == 1
    assert windows_cpu_rate(100) == 10000
    assert cgroup_cpu_max(25, 16) == "400000 100000"
    assert cgroup_cpu_max(50, 1) == "50000 100000"
    assert cgroup_cpu_max(0.5, 1) == "5000 1000000"   # période allongée, ratio exact
    with pytest.raises(AdmissionError) as e:
        cgroup_cpu_max(0.01, 1)                        # jamais relevé en silence au minimum noyau
    assert e.value.code is ErrorCode.E_LIMIT
    with pytest.raises(AdmissionError) as e:
        cgroup_cpu_max(10, 0)
    assert code(e) is ErrorCode.E_LIMIT


def test_windows_cpu_affinity_picks_ceil_cores_one_per_physical_core_first():
    smt = [0b11 << (2 * i) for i in range(8)]                 # 8 cœurs × 2 jumeaux, 16 logiques
    m = hq.windows_cpu_affinity(50, 16, smt)
    assert bin(m).count("1") == 8 and all(bin(m & c).count("1") == 1 for c in smt)
    m25 = hq.windows_cpu_affinity(25, 16, smt)
    assert bin(m25).count("1") == 4 and m25 & 0b11 == 0          # cœurs hauts d'abord
    assert bin(hq.windows_cpu_affinity(30, 16, smt)).count("1") == 5   # ceil(4,8)
    m75 = hq.windows_cpu_affinity(75, 16, smt)
    assert bin(m75).count("1") == 12 and all(m75 & c for c in smt)     # puis les jumeaux
    assert bin(hq.windows_cpu_affinity(0.01, 16, smt)).count("1") == 1
    assert hq.windows_cpu_affinity(100, 16, smt) is None
    assert hq.windows_cpu_affinity(96, 16, smt) is None                # k = 16 : inutile


def test_windows_cpu_affinity_bad_topology_falls_back_and_many_cores_refused():
    for masks in ([], [0b11, 0b11], [0b1], [True, 0b10]):              # absente, chevauchante, incomplète
        assert hq.windows_cpu_affinity(50, 4, masks) == 0b1100        # un processeur par cœur, les plus hauts
    with pytest.raises(P2PError) as e:
        hq.windows_cpu_affinity(25, 128)
    assert code(e) == ErrorCode.E_UNSUPPORTED
    with pytest.raises(P2PError) as e:
        hq.windows_cpu_affinity(50, 0)
    assert code(e) == ErrorCode.E_LIMIT


# --- capacités et refus explicites ---------------------------------------------------------------

def test_capabilities_document_every_resource():
    for plat in ("windows", "linux", "darwin", "freebsd"):
        caps = capabilities(plat)
        assert set(caps) == {"cpu", "ram", "vram", "stop"}
        assert all(isinstance(v["limit"], str) and v["limit"] for v in caps.values())
    assert capabilities("windows")["cpu"]["mechanism"] == "job_object_cpu_rate_hard_cap+affinity"
    assert capabilities("linux")["ram"]["mechanism"].startswith("cgroup2_memory.max")
    assert capabilities("linux")["vram"]["enforced"] == "logical"
    caps = capabilities("windows")
    caps["cpu"]["enforced"] = False
    assert capabilities("windows")["cpu"]["enforced"] is True   # copie indépendante


@pytest.mark.parametrize("plat", ["darwin", "freebsd"])
def test_os_quota_unsupported_is_explicit(plat):
    with pytest.raises(AdmissionError) as e:
        check_supported(QuotaSpec(cpu_percent=10), plat)
    assert code(e) is ErrorCode.E_UNSUPPORTED
    with pytest.raises(AdmissionError) as e:
        check_supported(QuotaSpec(ram_bytes=64 * MIB), plat)
    assert code(e) is ErrorCode.E_UNSUPPORTED
    check_supported(QuotaSpec(vram_bytes=GIB), plat)  # VRAM : quota logique, pas d'OS requis
    with pytest.raises(AdmissionError) as e:
        ConfinedProcess(QuotaSpec(cpu_percent=10), platform=plat)
    assert code(e) is ErrorCode.E_UNSUPPORTED


def test_foreign_engine_is_refused():
    other = "linux" if WINDOWS else "windows"
    with pytest.raises(AdmissionError) as e:
        ConfinedProcess(QuotaSpec(cpu_percent=10), platform=other)
    assert code(e) is ErrorCode.E_UNSUPPORTED
    with pytest.raises(AdmissionError) as e:
        ConfinedProcess({"cpu_percent": 10})  # type: ignore[arg-type]
    assert code(e) is ErrorCode.E_MALFORMED


# --- arrêt local en quatre étapes ------------------------------------------------------------------

def test_local_stop_runs_four_steps_in_order_with_timings():
    calls = []
    ticks = iter(range(0, 10_000_000_000, 1_000_000))  # 1 ms par lecture d'horloge
    hooks = {name: (lambda n=name: calls.append(n)) for name in STOP_STEPS}
    report = local_stop(hooks, clock=lambda: next(ticks))
    assert calls == list(STOP_STEPS)
    assert [s.step for s in report.steps] == list(STOP_STEPS)
    assert report.complete
    assert all(s.duration_ms == 1.0 for s in report.steps)
    assert report.to_dict()["total_ms"] == 4.0


def test_local_stop_failure_is_recorded_and_destruction_still_happens():
    calls = []

    def cancel():
        raise P2PError(ErrorCode.E_INTERNAL, "calcul bloqué")

    def release():
        raise RuntimeError("secret prompt must not leak")

    report = local_stop({"close_admissions": lambda: calls.append(1), "cancel_compute": cancel,
                         "release_allocations": release, "destroy_gpu_context": lambda: calls.append(4)})
    assert calls == [1, 4]
    assert not report.complete
    errors = {s.step: s.error for s in report.steps}
    assert errors["cancel_compute"] == "E_INTERNAL"
    assert errors["release_allocations"] == "E_INTERNAL:RuntimeError"
    assert "secret" not in str(report.to_dict())


def test_local_stop_rejects_unknown_step_and_allows_missing():
    with pytest.raises(AdmissionError) as e:
        local_stop({"reboot": lambda: None})
    assert code(e) is ErrorCode.E_MALFORMED
    report = local_stop({"destroy_gpu_context": None})
    assert report.complete and len(report.steps) == 4


# --- cgroup v2 : configuration sur une arborescence simulée --------------------------------------

def fake_root(tmp_path: Path, controllers="cpu memory pids", enabled="", procs="") -> Path:
    root = tmp_path / "scope"
    root.mkdir()
    (root / "cgroup.controllers").write_text(controllers)
    (root / "cgroup.subtree_control").write_text(enabled)
    (root / "cgroup.procs").write_text(procs)
    return root


def test_own_cgroup_parsing(tmp_path):
    f = tmp_path / "cgroup"
    f.write_text("0::/user.slice/app.slice/run-x.scope\n")
    assert own_cgroup(str(f), Path("/sys/fs/cgroup")) == Path("/sys/fs/cgroup/user.slice/app.slice/run-x.scope")
    f.write_text("1:name=systemd:/x\n")
    with pytest.raises(AdmissionError) as e:
        own_cgroup(str(f))
    assert code(e) is ErrorCode.E_UNSUPPORTED
    f.write_text("0::/a/../../etc\n")
    with pytest.raises(AdmissionError) as e:
        own_cgroup(str(f))
    assert code(e) is ErrorCode.E_MALFORMED
    with pytest.raises(AdmissionError) as e:
        own_cgroup(str(tmp_path / "absent"))
    assert code(e) is ErrorCode.E_UNSUPPORTED


def test_cgroup_writes_limits_and_moves_supervisor(tmp_path):
    root = fake_root(tmp_path, procs="1234\n")
    cg = hq._LinuxCgroup(QuotaSpec(cpu_percent=25, ram_bytes=256 * MIB), root, logical_cores=16)
    assert (root / "p2pinfer-supervisor" / "cgroup.procs").read_text() == "1234"
    assert (root / "cgroup.subtree_control").read_text() == "+cpu +memory +pids"
    assert (cg.path / "memory.max").read_text() == str(256 * MIB)
    assert (cg.path / "memory.oom.group").read_text() == "1"
    assert (cg.path / "cpu.max").read_text() == "400000 100000"
    assert not (cg.path / "memory.high").exists()
    with pytest.raises(AdmissionError) as e:
        cg.kill()   # cgroup.kill absent : refus explicite
    assert code(e) is ErrorCode.E_UNSUPPORTED


def test_cgroup_missing_controller_is_unsupported(tmp_path):
    root = fake_root(tmp_path, controllers="memory pids")
    with pytest.raises(AdmissionError) as e:
        hq._LinuxCgroup(QuotaSpec(cpu_percent=25), root, logical_cores=4)
    assert code(e) is ErrorCode.E_UNSUPPORTED
    assert "cpu" in str(e.value)


def test_cgroup_stats_parsing(tmp_path):
    root = fake_root(tmp_path, enabled="cpu memory pids")
    cg = hq._LinuxCgroup(QuotaSpec(ram_bytes=64 * MIB), root, logical_cores=2)
    (cg.path / "cpu.stat").write_text("usage_usec 2500000\nuser_usec 2000000\nnr_throttled 7\n")
    (cg.path / "memory.peak").write_text("1048576\n")
    (cg.path / "memory.events").write_text("low 0\nhigh 0\nmax 3\noom 1\noom_kill 1\n")
    (cg.path / "cgroup.procs").write_text("")
    s = cg.stats()
    assert (s.cpu_time_s, s.peak_memory_bytes, s.oom_kills, s.cpu_throttled, s.active_processes) == \
        (2.5, 1048576, 1, 7, 0)


# --- moteur Windows (Job Object) -----------------------------------------------------------------

BUSY = ("import hashlib,threading,time\nb=bytes(1<<20)\n"
        "def w():\n t=time.monotonic()+{d}\n while time.monotonic()<t: hashlib.sha256(b)\n"
        "ts=[threading.Thread(target=w) for _ in range({n})]\n[t.start() for t in ts]\n[t.join() for t in ts]\n")
ALLOC = ("import sys\nxs=[]\ntry:\n for i in range({steps}):\n  b=bytearray({chunk})\n"
         "  b[::4096]=b'\\x01'*len(range(0,len(b),4096))\n  xs.append(b)\n"
         "except MemoryError:\n print('memory_error', len(xs), flush=True)\n sys.exit(3)\nprint('done', len(xs))\n")


def cpu_share(quota: QuotaSpec, seconds=1.0) -> float:
    n = os.cpu_count() or 1
    with ConfinedProcess(quota) as cp:
        t0 = time.perf_counter()
        cp.start([sys.executable, "-c", BUSY.format(d=seconds, n=n)]).wait(timeout=60)
        wall = time.perf_counter() - t0
        return cp.stats().cpu_time_s / (wall * n)


@pytest.mark.skipif(not WINDOWS, reason="Job Objects : Windows uniquement")
def test_windows_cpu_hard_cap():
    assert cpu_share(QuotaSpec(cpu_percent=10)) < 0.25   # tolérance large (machine partagée)


@pytest.mark.skipif(not WINDOWS, reason="Job Objects : Windows uniquement")
def test_windows_ram_cap_fails_allocation_and_parent_survives():
    with ConfinedProcess(QuotaSpec(ram_bytes=128 * MIB)) as cp:
        p = cp.start([sys.executable, "-c", ALLOC.format(steps=8, chunk=32 * MIB)],
                     stdout=subprocess.PIPE, text=True)
        out, _ = p.communicate(timeout=60)
        s = cp.stats()
    assert p.returncode == 3 and out.startswith("memory_error")
    assert s.peak_memory_bytes <= 128 * MIB * 1.1
    assert s.active_processes == 0


@pytest.mark.skipif(not WINDOWS, reason="Job Objects : Windows uniquement")
def test_windows_kill_on_job_close_kills_descendants():
    cp = ConfinedProcess(QuotaSpec(ram_bytes=512 * MIB))
    child = ("import subprocess,sys,time\n"
             "subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'])\n"
             "print('up', flush=True)\ntime.sleep(120)\n")
    p = cp.start([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "up"
    time.sleep(0.3)
    assert cp.stats().active_processes == 2   # enfant et petit-enfant dans le job
    cp._backend.close()                        # fermeture du handle seule : KILL_ON_JOB_CLOSE
    assert p.wait(timeout=10) is not None
    p.stdout.close()


@pytest.mark.skipif(not WINDOWS, reason="Job Objects : Windows uniquement")
def test_windows_kill_terminates_whole_job():
    with ConfinedProcess(QuotaSpec(cpu_percent=50)) as cp:
        child = ("import subprocess,sys,time\n"
                 "subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'])\ntime.sleep(120)\n")
        cp.start([sys.executable, "-c", child])
        time.sleep(0.5)
        cp.kill()
        assert cp.stats().active_processes == 0
        with pytest.raises(AdmissionError) as e:
            cp.start([sys.executable, "-c", "pass"])
        assert code(e) is ErrorCode.E_INVALID_STATE


# --- moteur Linux (cgroup v2 délégué) ------------------------------------------------------------

def linux_cgroup_or_skip(quota: QuotaSpec) -> ConfinedProcess:
    if not LINUX:
        pytest.skip("cgroup v2 : Linux uniquement")
    try:
        return ConfinedProcess(quota)
    except AdmissionError as e:
        pytest.skip(f"pas de cgroup délégué ({e.code.value}) : systemd-run --user --scope -p Delegate=yes")


def test_linux_cgroup_memory_max_ooms_only_the_worker():
    with linux_cgroup_or_skip(QuotaSpec(ram_bytes=128 * MIB)) as cp:
        p = cp.start([sys.executable, "-c", ALLOC.format(steps=8, chunk=32 * MIB)],
                     stdout=subprocess.PIPE, text=True)
        p.communicate(timeout=60)
        s = cp.stats()
    assert p.returncode == -9
    assert s.oom_kills >= 1 and s.peak_memory_bytes <= 128 * MIB


def test_linux_cgroup_cpu_max():
    if not LINUX:
        pytest.skip("cgroup v2 : Linux uniquement")
    linux_cgroup_or_skip(QuotaSpec(cpu_percent=10)).close()
    assert cpu_share(QuotaSpec(cpu_percent=10)) < 0.25


def test_linux_cgroup_kill():
    with linux_cgroup_or_skip(QuotaSpec(ram_bytes=256 * MIB)) as cp:
        p = cp.start([sys.executable, "-c", "import time; time.sleep(120)"])
        time.sleep(0.2)
        cp.kill()
        assert p.returncode is not None
        assert cp.stats().active_processes == 0


# --- VRAM ----------------------------------------------------------------------------------------

TOTAL = 32_607 * MIB   # RTX 5090 du banc


class FakeProbe:
    def __init__(self, free, own=0):
        self.free, self.own, self.fail = free, own, False

    def __call__(self):
        if self.fail:
            raise OSError("nvidia-smi absent")
        return VramSample(TOTAL, self.free, self.own)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_vram_guard_budget_uses_display_reserve_and_quota():
    reserve = display_reserve(TOTAL)
    assert reserve == -(-TOTAL // 10)          # 10 % > 1 Gio sur 32 Gio
    g = VramGuard(TOTAL, FakeProbe(TOTAL))
    assert g.capacity == TOTAL - reserve == host_budget(TOTAL)
    g = VramGuard(TOTAL, FakeProbe(TOTAL), quota=8 * GIB, committed=GIB)
    assert g.capacity == 7 * GIB


def test_vram_guard_refuses_over_budget_before_allocation():
    g = VramGuard(TOTAL, FakeProbe(TOTAL), quota=4 * GIB, clock=Clock())
    lease = g.admit("s1", 3 * GIB)
    with pytest.raises(AdmissionError) as e:
        g.admit("s2", 2 * GIB)
    assert code(e) is ErrorCode.E_NO_CAPACITY
    g.release(lease.lease_id)
    g.admit("s2", 2 * GIB)


def test_vram_guard_detects_external_pressure_refuses_and_releases():
    clock = Clock()
    probe = FakeProbe(free=TOTAL - 2 * GIB, own=2 * GIB)   # rien d'externe
    released = []
    g = VramGuard(TOTAL, probe, clock=clock, on_pressure=lambda: released.append(clock.t))
    retained = g.admit("old", GIB)
    g.budget.confirm(retained.lease_id, 0.0)
    g.budget.retain(retained.lease_id, 0.0)
    assert not g.check().pressure
    g.admit("s1", GIB)
    clock.t = 1.0
    probe.free = TOTAL - 2 * GIB - 8 * GIB                  # un autre processus prend 8 Gio
    st = g.check()
    assert st.pressure and st.since == 1.0 and st.external_bytes == 8 * GIB
    assert released == [1.0]
    assert retained.state.value == "RELEASED"               # session retenue libérée
    with pytest.raises(AdmissionError) as e:
        g.admit("s2", MIB)
    assert code(e) is ErrorCode.E_NO_CAPACITY
    # hystérésis : retomber juste sous le seuil ne suffit pas
    clock.t = 2.0
    probe.free = TOTAL - 2 * GIB - (g.state.allowed_external_bytes - MIB)
    assert g.check().pressure
    clock.t = 3.0
    probe.free = TOTAL - 2 * GIB
    assert not g.check().pressure
    g.admit("s2", MIB)
    assert [e for _, e in g.state.events] == ["pressure", "clear"]


def test_vram_guard_probe_failure_counts_as_pressure():
    probe = FakeProbe(TOTAL)
    g = VramGuard(TOTAL, probe, clock=Clock())
    probe.fail = True
    st = g.check()
    assert st.pressure and st.probe_errors == 1 and st.events[-1][1] == "probe_error:OSError"
    with pytest.raises(AdmissionError):
        g.admit("s", MIB)


def test_vram_guard_unknown_own_usage_is_estimated_from_leases():
    probe = FakeProbe(free=TOTAL - 3 * GIB, own=None)
    g = VramGuard(TOTAL, probe, clock=Clock())
    g.admit("s", 3 * GIB)
    st = g.check()
    assert st.own_source == "leases" and st.external_bytes == 0 and not st.pressure


def test_vram_guard_inconsistent_sample_is_pressure():
    g = VramGuard(TOTAL, lambda: VramSample(TOTAL + 1, 0), clock=Clock())
    assert g.check().pressure


def test_vram_guard_thread_detects_within_two_periods():
    probe = FakeProbe(TOTAL)
    g = VramGuard(TOTAL, probe, period_s=0.05)
    g.start()
    try:
        time.sleep(0.1)
        t0 = time.monotonic()
        probe.free = 0
        deadline = t0 + 2
        while not g.state.pressure and time.monotonic() < deadline:
            time.sleep(0.005)
        assert g.state.pressure
        assert g.state.since - t0 <= 2 * 0.05 + 0.1   # marge d'ordonnancement
        with pytest.raises(AdmissionError):
            g.start()
    finally:
        g.stop()


@pytest.mark.parametrize("kw", [{"period_s": 0}, {"period_s": True}, {"hysteresis_bytes": -1}])
def test_vram_guard_rejects_bad_parameters(kw):
    with pytest.raises(AdmissionError):
        VramGuard(TOTAL, FakeProbe(TOTAL), **kw)


def test_nvidia_smi_probe_parsing():
    calls = []

    class Out:
        def __init__(self, s):
            self.stdout = s

    def run(cmd, **kw):
        calls.append(cmd)
        if any("query-gpu" in c for c in cmd):
            return Out("32607, 30000\n")
        return Out("111, 500\n222, [N/A]\n")

    s = nvidia_smi_probe(0, pid=111, run=run)()
    assert s == VramSample(32607 * MIB, 30000 * MIB, 500 * MIB)
    assert nvidia_smi_probe(0, pid=222, run=run)().own_bytes is None   # WDDM : inconnu, déclaré
    assert nvidia_smi_probe(0, run=run)().own_bytes is None
    with pytest.raises(AdmissionError):
        nvidia_smi_probe(-1)


GPU_TESTS = os.environ.get("P2P_GPU_TESTS") == "1"


@pytest.mark.skipif(not GPU_TESTS, reason="tests GPU : P2P_GPU_TESTS=1 (GPU libre requis)")
def test_cuda_bounded_arena_refuses_beyond_budget():  # pragma: no cover - exige CUDA
    script = ("import torch, sys\nsys.path.insert(0, sys.argv[1])\n"
              "from p2pinfer.host_quota import cap_torch_allocator\n"
              "cap_torch_allocator(256 << 20)\n"
              "a = torch.empty(128 << 20, dtype=torch.uint8, device='cuda')\n"
              "try:\n torch.empty(256 << 20, dtype=torch.uint8, device='cuda')\n"
              "except torch.cuda.OutOfMemoryError:\n print('refused')\n")
    src = str(Path(hq.__file__).resolve().parents[1])
    out = subprocess.run([sys.executable, "-c", script, src], capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "refused"


@pytest.mark.skipif(not WINDOWS, reason="Job Objects : Windows uniquement")
def test_windows_job_affinity_applied_to_confined_process():
    n = os.cpu_count() or 1
    if n < 2:
        pytest.skip("un seul processeur logique")
    probe = ("import ctypes\nfrom ctypes import wintypes\nk=ctypes.WinDLL('kernel32')\n"
             "p=ctypes.c_size_t();s=ctypes.c_size_t()\n"
             "k.GetProcessAffinityMask(wintypes.HANDLE(-1),ctypes.byref(p),ctypes.byref(s))\nprint(p.value)\n")
    with ConfinedProcess(QuotaSpec(cpu_percent=50)) as cp:
        assert cp.mechanisms["cpu"] == "job_object_cpu_rate_hard_cap+affinity"
        out, _ = cp.start([sys.executable, "-c", probe], stdout=subprocess.PIPE, text=True).communicate(timeout=60)
    assert bin(int(out)).count("1") == math.ceil(n / 2)
