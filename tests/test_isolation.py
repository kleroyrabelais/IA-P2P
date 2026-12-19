import sys

import pytest

from p2pinfer import isolation


@pytest.mark.skipif(sys.platform not in ("linux", "win32"), reason="Linux or Windows")
def test_real_cpu_worker(monkeypatch):
    roots = []
    name = "_windows" if sys.platform == "win32" else "_linux"
    launch = getattr(isolation, name)

    def record(root, port):
        roots.append(root)
        return launch(root, port)

    monkeypatch.setattr(isolation, name, record)
    report = isolation.run_probe()
    assert not report["accepted"]
    if sys.platform == "win32":
        assert report["appcontainer"] and report["capabilities"] == 0
        assert report["connect"] in ("timeout", 10013)
    else:
        assert report["landlock_abi"] >= 3
        assert report["socket"] == report["connect"] == 1
    assert report["cache"] == 0 and report["cpu"] == 38
    assert report["read"] == report["write"] == 13
    assert report["cleanup"] and len(roots) == 1 and not roots[0].exists()


@pytest.mark.parametrize("key,value", [
    ("socket", 0), ("connect", 0), ("connect", 111), ("connect", -1),
    ("read", 2), ("write", 0), ("cache", 13),
])
def test_unexpected_results_are_refused(monkeypatch, key, value):
    def fake(root, port):
        (root / "cache/output").write_bytes(bytes([38]))
        result = dict(cache=0, read=13, write=13, socket=1, connect=1)
        result[key] = value
        return result

    monkeypatch.setattr(isolation, "_linux", fake)
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(isolation.IsolationRefused):
        isolation.run_probe()


def test_cleanup_after_launch_failure(monkeypatch):
    roots = []

    def fail(root, port):
        roots.append(root)
        raise TimeoutError

    monkeypatch.setattr(isolation, "_windows", fail)
    monkeypatch.setattr(isolation, "_linux", fail)
    with pytest.raises(TimeoutError):
        isolation.run_probe()
    assert len(roots) == 1 and not roots[0].exists()


@pytest.mark.parametrize("failure", ["accepted", "capability", "connected", "unknown"])
def test_windows_requires_all_controls(monkeypatch, failure):
    def fake(root, port):
        (root / "cache/output").write_bytes(bytes([38]))
        if failure == "accepted":
            isolation.socket.create_connection(("127.0.0.1", port), timeout=2).close()
        return dict(cache=0, read=13, write=13, appcontainer=True, socket=0,
                    capabilities=int(failure == "capability"),
                    connect={"connected": 0, "unknown": 10061}.get(failure, "timeout"))

    monkeypatch.setattr(isolation, "_windows", fake)
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(isolation.IsolationRefused):
        isolation.run_probe()
