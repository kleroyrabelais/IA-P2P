"""E5 sur M1 (T-041, CDC v9 §3.5, §9.5, §17.2 E5) : coût des options de sortie A, B, C, D.

Usage (extra e2, PyTorch CUDA) ::

    py bench/e5_head_options.py H:/LLM/models/Qwen/Qwen2.5-7B-Instruct > bench/results/e5_qwen_7b_rtx5090.json

Tous les chemins partent du même état caché ``h`` (entrée de la normalisation finale, dernière
position d'un Prefill réel de ``--context`` tokens). On chronomètre, borné par
``torch.cuda.synchronize`` et ``perf_counter_ns`` :

* A : tête (normalisation + ``lm_head``) et tirage sur le dernier nœud ; retour de l'identifiant.
  Deux variantes : glouton sur GPU, et ``sample_option_a`` (T = 0,7, top-p = 0,9, CPU float64).
* B : tête, top-k (k = 64) et constante de normalisation (logsumexp) sur le nœud ; le client
  choisit parmi les k.
* C : tête sur le nœud, logits complets copiés vers l'hôte ; tirage exact par le client.
* D : ``h`` copié vers l'hôte ; le client applique normalisation, tête et tirage, sur GPU (simulé
  sur le même GPU : pas un second hôte) et sur CPU en BF16 et en FP32 (autre classe numérique).

Le transfert réseau n'est pas mesuré (un seul hôte) : il est **estimé** à partir des octets utiles
(``head_return_bytes``) et des octets de trame encodés par ``p2pinfer.protocol``. La bande passante
mémoire GPU et CPU est mesurée pour confronter l'estimateur ``output_head_compute_s`` du §3.5.
Le rapport (JSON compact < 50 Ko) ne contient ni token ni activation.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.e1_itl_baseline import statistics  # noqa: E402
from bench.m1_common import (QWEN_D, QWEN_LAYERS, QWEN_VOCAB, deterministic_cuda, dump_compact,  # noqa: E402
                             e2_module, gpu_state, ids_sha256, provenance, random_prompt)
from p2pinfer.memory import (head_return_bytes, output_head_bytes, output_head_compute_s,  # noqa: E402
                             transfer_time_s)

K = 64
RATES_BPS = (20e6, 100e6, 1e9)
TOLERANCE = 0.25           # estimation confirmée si |mesuré / estimé − 1| ≤ 25 %
CDC = {"V": 128_000, "d": 8192, "b": 2, "bw_Bps": 500e9}  # hypothèses du tableau §3.5


def option_bytes(vocab: int, d: int, b: int, k: int = K) -> dict[str, int]:
    """Octets utiles du retour par token et par option (§3.5, ``head_return_bytes``)."""
    return {o: head_return_bytes(o, vocab, d, b, k) for o in "ABCD"}


def transfer_table(useful: dict[str, int], rates: Sequence[float] = RATES_BPS) -> dict[str, dict[str, float]]:
    """Durée de sérialisation des octets utiles (ms), **estimée** : un seul hôte, aucun réseau."""
    return {o: {f"{r / 1e6:g}Mbit/s": transfer_time_s(n, r) * 1000 for r in rates} for o, n in useful.items()}


def verdict_ratio(ratio: float, tol: float = TOLERANCE) -> str:
    return "confirmé" if abs(ratio - 1) <= tol else "corrigé"


def rms_norm(h: Any, weight: Any, eps: float) -> Any:
    """Normalisation RMS de Qwen2 (calcul en FP32, retour au dtype d'entrée), comme HF."""
    import torch

    x = h.to(torch.float32)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return weight * x.to(h.dtype)


def topk_select(values: Any, indices: Any) -> int:
    """Choix glouton du client parmi les k candidats (B) : identique à l'argmax complet."""
    return int(indices[int(values.argmax())])


def measure(ops: dict[str, Callable[[], Any]], sync: Callable[[], None], warmup: int, runs: int,
            iters: int, seed: int, clock: Callable[[], int] = time.perf_counter_ns) -> dict[str, list[list[float]]]:
    """Séries de ``iters`` appels par opération ; ordre des opérations mélangé à chaque série."""
    names = list(ops)
    out: dict[str, list[list[float]]] = {n: [] for n in names}
    for rep in range(warmup + runs):
        order = names[:]
        random.Random(seed * 7919 + rep).shuffle(order)
        for n in order:
            series = []
            for _ in range(iters):
                sync()
                t0 = clock()
                ops[n]()
                sync()
                series.append((clock() - t0) / 1e6)
            if rep >= warmup:
                out[n].append(series)
    return out


def summarize(samples: dict[str, list[list[float]]], seed: int) -> dict[str, dict]:
    res = {}
    for n, s in samples.items():
        st = statistics(s, seed)
        st.pop("runs_ms")  # rapport compact : statistiques seulement
        res[n] = st
    return res


def bandwidth_Bps(copy: Callable[[], None], nbytes: int, sync: Callable[[], None], reps: int = 5,
                  clock: Callable[[], int] = time.perf_counter_ns) -> float:
    """Débit mémoire effectif d'une copie (lecture + écriture = 2 × octets), meilleure de ``reps``."""
    best = float("inf")
    copy()
    for _ in range(reps):
        sync()
        t0 = clock()
        copy()
        sync()
        best = min(best, (clock() - t0) / 1e9)
    return 2 * nbytes / best


def return_frames(vocab: int, d: int, k: int = K) -> dict[str, int]:
    """Octets de trame du retour encodés par ``p2pinfer.protocol`` (pas de format filaire B normatif)."""
    import numpy as np

    from p2pinfer.protocol import Frame, MessageType, Phase, encode_frame, tensor_from_array

    def size(*tensors: Any) -> int:
        return len(encode_frame(Frame(MessageType.ACTIVATION, phase=Phase.DECODE,
                                      tensors=tuple(tensor_from_array(i + 1, t) for i, t in enumerate(tensors)))))
    import torch
    return {"A": size(np.zeros(1, np.int64)),
            "B": size(np.zeros(k, np.int32), torch.zeros(k, dtype=torch.bfloat16), np.zeros(1, np.float32)),
            "C": size(torch.zeros(vocab, dtype=torch.bfloat16)),
            "D": size(torch.zeros(1, d, dtype=torch.bfloat16))}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--cpu-threads", type=int, default=0, help="0 = valeur par défaut de torch")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    if not 1 <= a.context <= 4096 or a.runs < 30 or a.warmup < 1 or a.iters < 1:
        ap.error("contexte dans [1, 4096], runs ≥ 30, warmup ≥ 1, iters ≥ 1")

    deterministic_cuda(a.seed)
    import torch

    from p2pinfer.sampling import SamplingParams, sample_option_a

    if a.cpu_threads:
        torch.set_num_threads(a.cpu_threads)
    prov = provenance(a.folder)
    gpu_start = gpu_state()
    model = e2_module().load_stage(a.folder, 0, QWEN_LAYERS)
    norm, head = model.model.norm, model.lm_head
    eps = norm.variance_epsilon
    prompt = random_prompt(a.context, QWEN_VOCAB, a.seed)
    box: dict[str, Any] = {}
    hook = norm.register_forward_hook(lambda m, inp, out: box.__setitem__("h", inp[0][:, -1:].detach().clone()))
    with torch.inference_mode():
        model.model(input_ids=torch.tensor([prompt], device="cuda"), use_cache=False)
    hook.remove()
    h = box["h"]  # [1, 1, d] BF16
    sync = torch.cuda.synchronize
    sid = bytes(16)
    p_sample = SamplingParams(temperature=0.7, top_p=0.9, seed=a.seed)
    p_greedy = SamplingParams(temperature=0.0, seed=a.seed)
    w_cpu_bf16 = head.weight.detach().to("cpu")
    w_cpu_f32 = w_cpu_bf16.float()
    n_cpu_bf16 = norm.weight.detach().to("cpu")
    n_cpu_f32 = n_cpu_bf16.float()
    h_cpu = h.to("cpu")
    h_spec = h.expand(1, 5, QWEN_D).contiguous()

    with torch.inference_mode():
        def gpu_logits() -> Any:
            return head(rms_norm(h, norm.weight, eps))[0, -1]

        ref_logits = gpu_logits()
        greedy = int(ref_logits.argmax())
        logits_cpu = ref_logits.cpu()

        def cpu_logits(w: Any, nw: Any, x: Any) -> Any:
            return torch.nn.functional.linear(rms_norm(x, nw, eps), w)[0, -1]

        def b_node() -> tuple:
            z = gpu_logits()
            v, i = torch.topk(z, K)
            return v.cpu(), i.cpu(), torch.logsumexp(z.float(), 0).cpu()

        b_out = b_node()
        ops: dict[str, Callable[[], Any]] = {
            "head_gpu": gpu_logits,
            "A_node_greedy": lambda: int(gpu_logits().argmax()),
            "A_node_sample": lambda: sample_option_a(gpu_logits(), p_sample, sid, 0),
            "B_node": b_node,
            "B_client": lambda: topk_select(b_out[0], b_out[1]),
            "C_node": lambda: gpu_logits().cpu(),
            "C_client_sample": lambda: sample_option_a(logits_cpu, p_sample, sid, 0),
            "D_node": lambda: h.cpu(),
            "D_client_gpu": lambda: int(head(rms_norm(h_cpu.to("cuda"), norm.weight, eps))[0, -1].argmax()),
            "D_client_cpu_bf16": lambda: int(cpu_logits(w_cpu_bf16, n_cpu_bf16, h_cpu).argmax()),
            "D_client_cpu_f32": lambda: int(cpu_logits(w_cpu_f32, n_cpu_f32, h_cpu.float()).argmax()),
            "spec_head_1_position": lambda: head(h[:, -1:]),
            "spec_head_5_positions": lambda: head(h_spec),
        }
        stats = summarize(measure(ops, sync, a.warmup, a.runs, a.iters, a.seed), a.seed)

        # Exactitude (§9.5) : B glouton = argmax complet ; D sur CPU = autre classe numérique.
        cpu16 = cpu_logits(w_cpu_bf16, n_cpu_bf16, h_cpu).float()
        cpu32 = cpu_logits(w_cpu_f32, n_cpu_f32, h_cpu.float())
        exact = {
            "A_greedy_equals_argmax": sample_option_a(ref_logits, p_greedy, sid, 0) == greedy,
            "B_greedy_equals_argmax": topk_select(b_out[0], b_out[1]) == greedy,
            "B_logprob_max_abs_err": float((b_out[0].float() - b_out[2]
                                            - torch.log_softmax(logits_cpu.float(), 0)[b_out[1]]).abs().max()),
            "C_greedy_equals_argmax": sample_option_a(logits_cpu, p_greedy, sid, 0) == greedy,
            "D_cpu_bf16_top1_agrees": int(cpu16.argmax()) == greedy,
            "D_cpu_bf16_max_abs_vs_gpu": float((cpu16 - logits_cpu.float()).abs().max()),
            "D_cpu_f32_top1_agrees": int(cpu32.argmax()) == greedy,
            "D_cpu_f32_max_abs_vs_gpu": float((cpu32 - logits_cpu.float()).abs().max()),
        }

        nbytes = 1 << 31
        src = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        dst = torch.empty_like(src)
        bw_gpu = bandwidth_Bps(lambda: dst.copy_(src), nbytes, sync)
        del src, dst
        torch.cuda.empty_cache()
        csrc = torch.empty(nbytes, dtype=torch.uint8)
        cdst = torch.empty_like(csrc)
        bw_cpu = bandwidth_Bps(lambda: cdst.copy_(csrc), nbytes, lambda: None)
        del csrc, cdst

    head_bytes = output_head_bytes(QWEN_VOCAB, QWEN_D, 2)
    est_gpu = output_head_compute_s(head_bytes, bw_gpu) * 1000
    est_cpu16 = output_head_compute_s(head_bytes, bw_cpu) * 1000
    est_cpu32 = output_head_compute_s(output_head_bytes(QWEN_VOCAB, QWEN_D, 4), bw_cpu) * 1000
    est_cpu_q8 = output_head_compute_s(output_head_bytes(QWEN_VOCAB, QWEN_D, 1), bw_cpu) * 1000
    med = {n: s["median_ms"] for n, s in stats.items()}
    useful = option_bytes(QWEN_VOCAB, QWEN_D, 2)
    frames = return_frames(QWEN_VOCAB, QWEN_D)
    transfer = transfer_table(useful)
    checks = {
        "T_head_gpu": {"measured_ms": med["head_gpu"], "estimated_ms": est_gpu,
                       "ratio": med["head_gpu"] / est_gpu, "verdict": verdict_ratio(med["head_gpu"] / est_gpu)},
        "T_head_cpu_bf16": {"measured_ms": med["D_client_cpu_bf16"], "estimated_ms": est_cpu16,
                            "ratio": med["D_client_cpu_bf16"] / est_cpu16,
                            "verdict": verdict_ratio(med["D_client_cpu_bf16"] / est_cpu16)},
        "T_head_cpu_f32": {"measured_ms": med["D_client_cpu_f32"], "estimated_ms": est_cpu32,
                           "ratio": med["D_client_cpu_f32"] / est_cpu32,
                           "verdict": verdict_ratio(med["D_client_cpu_f32"] / est_cpu32)},
        "T_head_cpu_q8": {"status": "non évalué", "reason": "aucun noyau Q8 dans le moteur de référence",
                          "estimated_ms": est_cpu_q8},
    }
    options = {
        "A": {"head_location": "dernier nœud", "node_ms": {"greedy": med["A_node_greedy"],
                                                            "sample_option_a": med["A_node_sample"]},
              "client_ms": 0.0, "return_bytes_useful": useful["A"], "return_frame_bytes": frames["A"],
              "exactness": "exact (tirage du client reproduit par le compteur PRF)", "trust": "dernier nœud"},
        "B": {"head_location": "dernier nœud", "node_ms": med["B_node"], "client_ms": med["B_client"], "k": K,
              "return_bytes_useful": useful["B"], "return_frame_bytes": frames["B"],
              "return_frame_note": "trame hypothétique (ids I32, valeurs BF16, logsumexp F32) : "
                                   "aucun format filaire B dans le protocole",
              "exactness": "exact en glouton ; tirage approximatif ; log-probabilités exactes avec la "
                           "constante de normalisation", "trust": "dernier nœud"},
        "C": {"head_location": "dernier nœud", "node_ms": med["C_node"], "client_ms": med["C_client_sample"],
              "return_bytes_useful": useful["C"], "return_frame_bytes": frames["C"],
              "exactness": "exact", "trust": "dernier nœud (logits)"},
        "D": {"head_location": "client", "node_ms": med["D_node"],
              "client_ms": {"gpu_meme_carte": med["D_client_gpu"], "cpu_bf16": med["D_client_cpu_bf16"],
                            "cpu_f32": med["D_client_cpu_f32"]},
              "return_bytes_useful": useful["D"], "return_frame_bytes": frames["D"],
              "exactness": "GPU : même classe ; CPU : autre classe numérique (voir exactness)",
              "trust": "client (ne garantit pas la confidentialité, §9.5)"},
    }
    for o in options:
        options[o]["transfer_ms_estimated"] = transfer[o]
    report = {
        "experiment": "E5", "task": "T-041", **prov,
        "V": QWEN_VOCAB, "d": QWEN_D, "b": 2, "k": K, "context": a.context, "seed": a.seed,
        "prompt": {"kind": "ids uniformes (graine)", "sha256": ids_sha256(prompt)},
        "cpu_threads": torch.get_num_threads(), "warmup": a.warmup, "runs": a.runs, "iters_per_run": a.iters,
        "head_bytes": head_bytes, "tied_embeddings": False,
        "bandwidth_Bps": {"gpu": bw_gpu, "cpu": bw_cpu, "method": "copie de 2 Gio, 2 × octets / meilleur temps"},
        "timings_ms": stats, "head_estimate_checks": checks, "options": options, "exactness": exact,
        "speculation_shared_read": {"head_1_ms": med["spec_head_1_position"],
                                    "head_5_ms": med["spec_head_5_positions"],
                                    "ratio": med["spec_head_5_positions"] / med["spec_head_1_position"],
                                    "note": "γ = 4 : 5 positions pour une lecture de la tête (§3.5)"},
        "cdc_table_assumptions": {**CDC, "head_bytes": output_head_bytes(CDC["V"], CDC["d"], CDC["b"]),
                                  "head_ms": output_head_compute_s(output_head_bytes(CDC["V"], CDC["d"], CDC["b"]),
                                                                   CDC["bw_Bps"]) * 1000},
        "transfer_note": "estimé : un seul hôte, durées de sérialisation des octets utiles seulement",
        "gpu_start": gpu_start, "gpu_end": gpu_state(),
        "scope": "profil 0 : 1 hôte, 1 GPU ; client D simulé sur le même hôte ; réseau estimé",
    }
    a_cost = max(options["A"]["node_ms"]["greedy"], 0.0)
    smallest_return = min(useful, key=useful.get) == "A"
    report["default_option"] = {
        "option": "A", "confirmed": smallest_return and exact["A_greedy_equals_argmax"],
        "reason": "plus petit retour, même tête sur le dernier nœud que B et C, tirage exact",
        "A_node_greedy_ms": a_cost,
    }
    bad = [k for k in ("A_greedy_equals_argmax", "B_greedy_equals_argmax", "C_greedy_equals_argmax")
           if not exact[k]]
    report["verdict"] = "réussi" if not bad and report["default_option"]["confirmed"] else "échoué"
    report["reasons"] = bad
    print(dump_compact(report))
    return 0 if report["verdict"] == "réussi" else 1


if __name__ == "__main__":
    sys.exit(main())
