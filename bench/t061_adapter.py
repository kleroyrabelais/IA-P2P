"""T-061. Qualification §9.2 sur une même partition M1 signée en processus isolé."""
import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

import torch

from p2pinfer.engine import Phase
from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.manifest import load_manifest, MAX_MANIFEST_BYTES
from p2pinfer.qwen_m1 import QwenM1Engine
from p2pinfer.qwen_signed import validate

START, END = 10, 14
CHECKS = ("partial_load", "positioned_forward", "native_boundary", "kv_truncate",
          "introspection", "cancel_release")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def expect(code, fn):
    try:
        fn()
    except EngineError as exc:
        if exc.code == code:
            return
        raise
    raise RuntimeError("refus attendu absent")


def probe(folder):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    with (folder / "manifest.json").open("rb") as f:
        manifest = load_manifest(f.read(MAX_MANIFEST_BYTES + 1))
    # Le trousseau appartient au jeu d'essai local préalablement vérifié.
    keys = json.loads((folder / "trusted-keys.json").read_bytes())
    trusted = {k: bytes.fromhex(v) for k, v in keys.items()}
    digest, parts = validate(manifest, trusted, START, END)
    known = Path(__file__).parent / "results/signed_qwen_cuda.json"
    require(digest == json.loads(known.read_bytes())["manifest_sha256"], "M1 hors référence")
    weights = sum(2 * math.prod(shape) for _, names in parts for shape in names.values())
    require(torch.cuda.mem_get_info()[0] >= weights + (2 << 30), "VRAM disponible insuffisante")
    e = QwenM1Engine(folder, START, END, manifest=manifest, trusted_keys=trusted)
    caps = e.capabilities()
    before = e.telemetry_report()
    require(before["partition"] == [START, END] and before["weights_bytes"] == weights
            and 0 < weights < manifest["memory"]["weights_bytes"], "chargement incorrect")
    require(caps["numerical_class"] == e.replay_identity().numeric_class
            and caps["native_boundary_dtype"] == "bfloat16" and caps["kv_truncate"]
            and caps["deterministic"], "métadonnées incohérentes")
    sid = "probe"
    rng = torch.Generator().manual_seed(42)
    x = torch.randn((18, e.cfg.d_model), generator=rng).bfloat16()

    def forward(data, position):
        phase = Phase.DECODE if position else Phase.PREFILL
        result = e.forward(sid, {"residual_stream": data}, position, phase)["residual_stream"]
        require(result.dtype == data.dtype and result.shape == data.shape
                and torch.isfinite(result).all(), "frontière incompatible")
        return result

    e.kv_reserve(sid, 18)
    buffers = [layer.storage for layer in e._sessions[sid].cache.layers]
    try:
        forward(x[:16], 0)
        expect(ErrorCode.E_INVALID_STATE, lambda: forward(x[16:17], 15))
        original = forward(x[16:17], 16)
        filled = e.telemetry_report()
        require(filled["kv_used_tokens"] == 17 and filled["kv_reserved_bytes"] == 18 * (END-START) * 2048,
                "réservation KV incorrecte")
        e.kv_truncate(sid, 16)
        require(all(not b[:, :, :, 16:].count_nonzero() for b in buffers), "suffixe conservé")
        replay = forward(x[16:17], 16)
        require(torch.equal(original.view(torch.uint8), replay.view(torch.uint8)), "rejeu divergent")
        # Annuler après le calcul de la première couche, pendant le forward réel.
        hook = e.model.model.layers[0].register_forward_hook(lambda *_: e.cancel(sid))
        try:
            expect(ErrorCode.E_CANCELLED, lambda: forward(x[17:], 17))
        finally:
            hook.remove()
        require(e.telemetry_report()["kv_used_tokens"] == 17
                and all(not b[:, :, :, 17:].count_nonzero() for b in buffers), "annulation incomplète")
    finally:
        e.kv_release(sid)
    after = e.telemetry_report()
    require(after == before and all(not b.count_nonzero() for b in buffers), "KV non purgé")
    return dict(task="T-061", manifest_sha256=digest, gpu=torch.cuda.get_device_name(),
                scope="signed internal M1 partition, synthetic BF16 boundary, single CUDA child",
                capabilities=caps, before=before, filled=filled, after=after,
                wrong_position="E_INVALID_STATE", cancelled="E_CANCELLED",
                suffix_zeroed=True, replay_bit_exact=True, released_zeroed=True)


def child(folder, pipe):
    with pipe:
        pipe.send(probe(folder))


def run(folder):
    ctx = mp.get_context("spawn")
    rx, tx = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=child, args=(folder, tx))
    with rx, tx:
        proc.start()
        tx.close()
        try:
            require(rx.poll(180), "délai de qualification dépassé")
            result = rx.recv()
            proc.join(30)
            require(proc.exitcode == 0, "sortie CUDA incomplète")
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join()
            proc.close()
    return dict(result, child_exitcode=0, checks=dict.fromkeys(CHECKS, True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.report.write_text(json.dumps(run(args.folder), indent=2) + "\n", encoding="utf-8")
