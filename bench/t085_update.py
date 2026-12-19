"""Recette CPU locale T-085, sans réseau ni exécution des charges."""
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p2pinfer.signed_update import Installation, MANIFEST, STAGES, UpdateError, manifest

SIZE = 256 * 1024


def run():
    signer = Ed25519PrivateKey.generate()
    public = signer.public_key()

    def package(version):
        data = bytes([version]) * SIZE
        header = manifest("stable", version, data)
        return header + signer.sign(header) + data

    old, new = package(1), package(2)
    timings = []
    for operation in ("install", "restore"):
        for stage in STAGES:
            with TemporaryDirectory() as folder:
                root = Path(folder)
                app = Installation(root, public)
                app.install(old, initial=True)
                if operation == "restore":
                    app.install(new)
                (root / "incoming").write_bytes(new)
                child = subprocess.run(
                    [sys.executable, "-B", __file__, folder, public.public_bytes_raw().hex(),
                     operation, stage], timeout=20)
                if child.returncode != 85:
                    raise RuntimeError((operation, stage, child.returncode))
                start = perf_counter_ns()
                recovered = Installation(root, public).recover()
                timings.append((perf_counter_ns() - start) / 1e6)
                expect_new = (operation == "install") == (stage == "committed")
                if recovered.package != (new if expect_new else old):
                    raise RuntimeError((operation, stage))
                if stage != "committed":
                    if operation == "install":
                        app.install(new)
                    else:
                        app.restore()
                if app.recover().package != (new if operation == "install" else old):
                    raise RuntimeError("reprise")
    with TemporaryDirectory() as folder:
        app = Installation(Path(folder), public)
        app.install(old, initial=True)
        app.install(new)
        revoked = Installation(app.root, public, revoked=frozenset({1}))
        third = package(3)
        invalid = third[:MANIFEST.size] + bytes(64) + third[MANIFEST.size + 64:]
        for action, code in (
            (lambda: app.install(invalid), "E_UNTRUSTED"),
            (lambda: app.install(old), "E_VERSION"),
            (revoked.restore, "E_VERSION"),
        ):
            try:
                action()
            except UpdateError as exc:
                if str(exc) != code or app.recover().package != new:
                    raise
            else:
                raise RuntimeError("refus manquant")
        app.restore()
        if app.recover().package != old:
            raise RuntimeError("restauration")
    print(json.dumps(dict(payload_bytes=SIZE, interruptions=len(timings), refusals=3,
                          authorized_restore=1, median_ms=round(median(timings), 3),
                          max_ms=round(max(timings), 3))))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        _, folder, key, operation, stage = sys.argv
        root = Path(folder)
        app = Installation(root, Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)))

        def interrupt(current):
            if current == stage:
                os._exit(85)

        if operation == "install":
            app.install((root / "incoming").read_bytes(), checkpoint=interrupt)
        else:
            app.restore(checkpoint=interrupt)
