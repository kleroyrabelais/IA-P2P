"""T-064: run the fixed repository probe only. No general command execution API."""
import ctypes as c
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import secrets
from contextlib import ExitStack

_WORKER = Path(__file__).resolve().parents[2] / "scripts/isolation_worker.py"


def _linux(root, port):
    result = subprocess.run(
        [sys.executable, "-ISB", _WORKER, str(port)], cwd=root, env={},
        stdin=subprocess.DEVNULL, capture_output=True, timeout=10,
    )
    if result.returncode:
        raise RuntimeError(f"Linux probe failed ({result.returncode}): "
                           + result.stderr.decode(errors="replace")[-512:])
    abi, cache, read, write, creation, connect = map(int, result.stdout.split())
    if abi < 3:
        raise RuntimeError("Landlock ABI < 3")
    return {"landlock_abi": abi, "cache": cache, "read": read, "write": write,
            "socket": creation, "connect": connect}


def _windows(root, port):
    from ctypes import wintypes as w
    import os
    import shutil

    ptr, dword, size = c.c_void_p, w.DWORD, c.c_size_t
    kernel = c.WinDLL("kernel32", use_last_error=True)
    adv = c.WinDLL("advapi32", use_last_error=True)
    user = c.WinDLL("userenv", use_last_error=True)

    def bind(fn, *args):
        fn.argtypes = args
        fn.restype = dword
        return fn

    def check(ok):
        if not ok:
            raise c.WinError(c.get_last_error())

    class Caps(c.Structure):
        _fields_ = [("sid", ptr), ("groups", ptr), ("count", dword), ("reserved", dword)]

    class Startup(c.Structure):
        _fields_ = [("cb", dword), ("reserved", ptr), ("desktop", ptr), ("title", ptr),
                    ("settings", dword * 8), ("show", w.WORD), ("length", w.WORD),
                    ("data", ptr), ("streams", ptr * 3), ("attributes", ptr)]

    class Process(c.Structure):
        _fields_ = [("process", ptr), ("thread", ptr), ("pid", dword), ("tid", dword)]

    runtime = root / "runtime"
    runtime.mkdir()
    base = Path(sys.base_prefix)
    version = "python%d%d" % sys.version_info[:2]
    for name in ("python.exe", version + ".dll", "vcruntime140.dll", "DLLs/_socket.pyd"):
        shutil.copyfile(base / name, runtime / Path(name).name)
    if (base / "vcruntime140_1.dll").exists():
        shutil.copyfile(base / "vcruntime140_1.dll", runtime / "vcruntime140_1.dll")
    shutil.copytree(base / "Lib/encodings", runtime / "encodings",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (runtime / (version + "._pth")).write_bytes(b".\n")
    shutil.copyfile(_WORKER, runtime / "worker.py")
    system = Path(os.environ["SystemRoot"]) / "System32"
    with ExitStack() as cleanup:
        name = "P2PInfer.Probe." + secrets.token_hex(12)
        sid = ptr()
        create_profile = bind(user.CreateAppContainerProfile, w.LPCWSTR, w.LPCWSTR, w.LPCWSTR,
                              ptr, dword, ptr)
        hr = create_profile(name, name, name, None, 0, c.byref(sid))
        if hr:
            raise RuntimeError(f"AppContainer profile {hr:#x}")

        def delete_profile():
            hr = bind(user.DeleteAppContainerProfile, w.LPCWSTR)(name)
            if hr:
                raise RuntimeError(f"AppContainer cleanup {hr:#x}: {name}")

        cleanup.callback(delete_profile)
        cleanup.callback(adv.FreeSid, sid)
        string = w.LPWSTR()
        check(bind(adv.ConvertSidToStringSidW, ptr, ptr)(sid, c.byref(string)))
        cleanup.callback(kernel.LocalFree, string)

        def grant(path, rights):
            subprocess.run([system / "icacls.exe", path, "/grant", "*" + string.value + ":" + rights],
                           check=True, stdout=subprocess.DEVNULL, timeout=10)

        grant(root, "RX")
        grant(runtime, "(OI)(CI)RX")
        grant(root / "cache", "(OI)(CI)M")
        subprocess.run([system / "icacls.exe", root / "cache", "/setintegritylevel", "(OI)(CI)L"],
                       check=True, stdout=subprocess.DEVNULL, timeout=10)
        startup = Startup(cb=c.sizeof(Startup))
        needed = size()
        init = bind(kernel.InitializeProcThreadAttributeList, ptr, dword, dword, ptr)
        init(None, 1, 0, c.byref(needed))
        attrs = c.create_string_buffer(needed.value)
        check(init(attrs, 1, 0, c.byref(needed)))
        cleanup.callback(kernel.DeleteProcThreadAttributeList, attrs)
        startup.attributes = c.addressof(attrs)
        caps = Caps(sid, None, 0, 0)
        update = bind(kernel.UpdateProcThreadAttribute, ptr, dword, size, ptr, size, ptr, ptr)
        check(update(attrs, 0, 0x20009, c.byref(caps), c.sizeof(caps), None, None))
        proc = Process()
        exe = str(runtime / "python.exe")
        cmd = c.create_unicode_buffer(subprocess.list2cmdline(
            [exe, "-ISB", str(runtime / "worker.py"), str(port)]))
        environment = {k: os.environ[k] for k in ("SystemRoot", "USERPROFILE", "LOCALAPPDATA",
                       "APPDATA", "ProgramData", "SystemDrive", "windir") if k in os.environ}
        environment.update(TEMP=str(root / "cache"), TMP=str(root / "cache"), PATH=str(system))
        env = c.create_unicode_buffer("".join(f"{k}={v}\0" for k, v in
                                      sorted(environment.items(), key=lambda item: item[0].lower())))
        create = bind(kernel.CreateProcessW, w.LPCWSTR, ptr, ptr, ptr, w.BOOL, dword,
                      ptr, w.LPCWSTR, ptr, ptr)
        check(create(exe, cmd, None, None, False, 0x08080404, env, str(root),
                     c.byref(startup), c.byref(proc)))
        close = bind(kernel.CloseHandle, ptr)
        cleanup.callback(close, proc.process)
        cleanup.callback(close, proc.thread)
        wait = bind(kernel.WaitForSingleObject, ptr, dword)
        try:
            token = ptr()
            check(bind(adv.OpenProcessToken, ptr, dword, ptr)(proc.process, 8, c.byref(token)))
            cleanup.callback(close, token)
            yes, used = dword(), dword()
            query = bind(adv.GetTokenInformation, ptr, dword, ptr, dword, ptr)
            check(query(token, 29, c.byref(yes), c.sizeof(yes), c.byref(used)))
            if yes.value != 1:
                raise RuntimeError("AppContainer absent")
            groups = c.create_string_buffer(8192)
            check(query(token, 30, groups, c.sizeof(groups), c.byref(used)))
            if used.value < 4 or dword.from_buffer(groups).value:
                raise RuntimeError("unexpected capabilities")
            if bind(kernel.ResumeThread, ptr)(proc.thread) != 1:
                raise RuntimeError("ResumeThread failed")
            if wait(proc.process, 15000) != 0:
                raise TimeoutError("restricted worker")
        finally:
            if wait(proc.process, 0) != 0:
                check(bind(kernel.TerminateProcess, ptr, dword)(proc.process, 1))
                if wait(proc.process, 5000) != 0:
                    raise RuntimeError("worker still running")
        exitcode = dword()
        check(bind(kernel.GetExitCodeProcess, ptr, ptr)(proc.process, c.byref(exitcode)))
        code = exitcode.value
        if code >> 28 != 3:
            raise RuntimeError(f"restricted probe failed: {code:#x}")
        return {"appcontainer": True, "capabilities": 0, "cache": 0, "read": 13, "write": 13,
                "socket": code >> 14 & 16383, "connect": "timeout" if code & 16383 == 16383 else code & 16383}


def run_probe():
    """Return observed OS codes. Raise on any unexpected observation or cleanup failure."""
    if sys.platform not in ("linux", "win32"):
        raise RuntimeError("unsupported platform")
    windows = sys.platform == "win32"
    with tempfile.TemporaryDirectory(prefix="t064-") as directory, socket.socket() as server:
        root = Path(directory)
        cache = root / "cache"
        cache.mkdir()
        (cache / "input").write_bytes(bytes((2, 3, 5)))
        output = cache / "output"
        output.write_bytes(b"\0")
        outside = root / "outside"
        outside.write_bytes(b"control")
        with outside.open("r+b") as control:
            if control.read() != b"control":
                raise RuntimeError("file control failed")
        server.bind(("127.0.0.1", 0))
        server.listen(2)
        server.settimeout(2)
        address = server.getsockname()
        with socket.create_connection(address, timeout=2):
            server.accept()[0].close()
        report = (_windows if windows else _linux)(root, address[1])
        server.settimeout(0.25)
        try:
            client, _ = server.accept()
        except TimeoutError:
            report["accepted"] = False
        else:
            client.close()
            report["accepted"] = True
        server.settimeout(2)
        with socket.create_connection(address, timeout=2) as control_client:
            client, peer = server.accept()
            client.close()
            if peer != control_client.getsockname():
                report["accepted"] = True
        if output.read_bytes() != bytes([38]) or outside.read_bytes() != b"control":
            raise RuntimeError("invalid CPU result or changed control")
    if root.exists():
        raise RuntimeError("cleanup failed")
    report.update(cpu=38, cleanup=True)
    expected = dict(cache=0, read=13, write=13, accepted=False)
    if windows:
        expected.update(appcontainer=True, capabilities=0)
        if report["connect"] not in (10013, "timeout") or report["socket"] not in (0, 10013):
            raise IsolationRefused(report)
    else:
        expected.update(socket=1, connect=1)
    if any(report[k] != value for k, value in expected.items()):
        raise IsolationRefused(report)
    return report


class IsolationRefused(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__("isolation refused", report)


if __name__ == "__main__":
    try:
        print(json.dumps(run_probe(), sort_keys=True))
    except IsolationRefused as exc:
        print(json.dumps(dict(exc.report, refused=True), sort_keys=True))
        sys.exit(1)
