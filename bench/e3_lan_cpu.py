"""T-039. Comparaison CPU avec un seul appairage du banc T-038."""
import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import torch

from scripts.test_lan_cpu import CUT, MODEL, address, local_ip, principal
from p2pinfer.pipeline_client import PipelineClient, PipelineConfig
from p2pinfer.protocol import PrivacyProfile
from p2pinfer.sampling import SamplingParams
from p2pinfer.worker import launch_worker


def compare(pipes):
    params = SamplingParams(temperature=0.0)
    prompt = list(range(1, 33))
    rows = {name: [] for name in pipes}
    calibration = {}
    for trial, count in enumerate((8, 24, 64, 64, 64, 64)):
        sid = os.urandom(16)
        outputs = {}
        for name in (list(pipes) if trial % 2 == 0 else list(reversed(pipes))):
            result = pipes[name].generate(prompt, count, params, session_id=sid)
            outputs[name] = result.tokens
            m = result.metrics
            if (result.cancelled or len(result.tokens) != count or len(m.itl_s) != count - 1
                    or len(m.bytes_sent_per_hop) != (1 if name == "single" else 2)):
                raise RuntimeError("génération ou topologie incomplète")
            row = m.summary()
            # Retirer le Prefill pour le modèle de coût du Decode.
            row["decode_compute_s"] = [median(c[1:]) for c in m.compute_s_per_stage]
            row["decode_overhead_s"] = [median(h[1:]) for h in m.overhead_s_per_hop]
            if trial == 1:
                calibration[name] = row
            elif trial > 1:
                rows[name].append(row)
        if any(out != outputs["single"] for out in outputs.values()):
            raise RuntimeError("divergence avec le modèle CPU complet")
        print(f"Passe {trial+1}/6 validée ({count} sorties).", flush=True)
    summary = {}
    for name, samples in rows.items():
        ref = calibration[name]
        predicted = sum(ref["decode_compute_s"]) + sum(ref["decode_overhead_s"])
        observed = median(r["itl_p50_s"] for r in samples)
        summary[name] = dict(ttft_ms=1000 * median(r["ttft_s"] for r in samples),
                             itl_ms=1000 * observed, p95_ms=1000 * median(r["itl_p95_s"] for r in samples),
                             decode_per_s=median(r["decode_tokens_per_s"] for r in samples),
                             predicted_itl_ms=1000 * predicted, relative_error=abs(observed / predicted - 1),
                             overhead_ms=[1000 * median(r["decode_overhead_s"][i] for r in samples)
                                          for i in range(len(ref["decode_overhead_s"]))])
    return dict(task="T-039", scope="development CPU, single / local split / private link",
                torch=str(torch.__version__), same_as_reference=True, calibration=calibration,
                samples=rows, summary=summary)


def experiment(remote):
    with ExitStack() as stack:
        def local(start, end, nxt=None):
            worker = launch_worker(7, start, end, next_hop=nxt)
            stack.callback(worker.stop)
            return worker

        def pipe(worker):
            cfg = PipelineConfig.for_local_model(MODEL, 7, worker.port, privacy=PrivacyProfile.TRUSTED)
            return stack.enter_context(PipelineClient(cfg))

        single = pipe(local(0, MODEL.n_layers))
        last = local(CUT, MODEL.n_layers)
        split = pipe(local(0, CUT, (last.host, last.port)))
        return compare(dict(single=single, split=split, lan=remote))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("peer", type=address)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.peer == local_ip(args.peer):
        parser.error("IP du second PC requise")
    result = principal(args.peer, experiment=experiment)
    print(json.dumps(result["summary"], indent=2))
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
