"""Pipeline local à deux processus (profil 0, CDC §1.6 / §16.5) : génère puis affiche les métriques.

Exemple : ``py scripts/run_local_pipeline.py --cut 3 --tokens 16 --temperature 0.8``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p2pinfer.errors import P2PError  # noqa: E402
from p2pinfer.model import ModelConfig  # noqa: E402
from p2pinfer.pipeline_client import PipelineClient, PipelineConfig, reference_generate  # noqa: E402
from p2pinfer.sampling import SamplingParams  # noqa: E402
from p2pinfer.worker import launch_worker  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7, help="graine des poids du modèle minuscule")
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--cut", type=int, default=3, help="k : partitions [0,k) et [k,L)")
    ap.add_argument("--prompt", default="1,2,3,4,5", help="ids de tokens séparés par des virgules")
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--sampling-seed", type=int, default=1234)
    ap.add_argument("--check", action="store_true", help="compare à la génération monolithique")
    a = ap.parse_args(argv)

    cfg = ModelConfig(n_layers=a.n_layers)
    if not 0 < a.cut < cfg.n_layers:
        ap.error("--cut doit être dans ]0, n_layers[")
    prompt = [int(t) for t in a.prompt.split(",") if t.strip()]
    params = SamplingParams(temperature=a.temperature, top_k=a.top_k, top_p=a.top_p, seed=a.sampling_seed)
    sid = bytes(range(16))
    w1 = w0 = None
    try:
        w1 = launch_worker(a.seed, a.cut, cfg.n_layers, n_layers=cfg.n_layers)
        w0 = launch_worker(a.seed, 0, a.cut, n_layers=cfg.n_layers, next_hop=(w1.host, w1.port))
        with PipelineClient(PipelineConfig.for_local_model(cfg, a.seed, w0.port)) as client:
            res = client.generate(prompt, a.tokens, params, session_id=sid)
        out = {"tokens": res.tokens, "state": res.state["state"], "metrics": res.metrics.summary()}
        if a.check:
            ref = reference_generate(cfg, a.seed, prompt, a.tokens, params, sid)
            out["identical_to_monolithic"] = ref == res.tokens
        print(json.dumps(out, indent=2))
        return 0 if out.get("identical_to_monolithic", True) else 1
    except P2PError as e:
        print(json.dumps({"error": e.code.value, "message": str(e)}), file=sys.stderr)
        return 2
    finally:
        for w in (w0, w1):
            if w is not None:
                w.stop()


if __name__ == "__main__":
    sys.exit(main())
