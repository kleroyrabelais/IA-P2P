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
(``head_return_bytes``) et des octets de trame encodés par ``p2pinfer.protocol``.

Critère de l'option par défaut (falsifiable, fondé sur les temps mesurés) : coût total par token =
nœud + sérialisation de la trame de retour (20 Mbit/s, 100 Mbit/s, 1 Gbit/s ; latence identique
pour toutes les options, un message par token) + client. A est confirmée dans un mode si, à chaque
débit, son coût total ne dépasse pas de plus de 5 % le meilleur coût des options éligibles :
toutes en glouton (B y est exact) ; A, C et D en échantillonné (le tirage de B parmi k est
approximatif, il est publié mais non éligible). D est mesurée avec un client GPU de même classe
(cas le plus favorable à D). La bande passante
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
from bench.m1_common import (QWEN_D, QWEN_LAYERS, QWEN_VOCAB, bandwidth_Bps, deterministic_cuda,  # noqa: E402
                             dump_compact, e2_module, gpu_state, ids_sha256, provenance, random_prompt)
from p2pinfer.memory import (head_return_bytes, output_head_bytes, output_head_compute_s,  # noqa: E402
                             transfer_time_s)

K = 64
RATES_BPS = (20e6, 100e6, 1e9)
TOLERANCE = 0.25           # estimation confirmée si |mesuré / estimé − 1| ≤ 25 %
DEFAULT_MARGIN = 0.05      # A confirmée si coût total ≤ (1 + 5 %) × meilleur coût éligible
CDC = {"V": 128_000, "d": 8192, "b": 2, "bw_Bps": 500e9}  # hypothèses du tableau §3.5


def option_bytes(vocab: int, d: int, b: int, k: int = K) -> dict[str, int]:
    """Octets utiles du retour par token et par option (§3.5, ``head_return_bytes``)."""
    return {o: head_return_bytes(o, vocab, d, b, k) for o in "ABCD"}


def transfer_table(useful: dict[str, int], rates: Sequence[float] = RATES_BPS) -> dict[str, dict[str, float]]:
    """Durée de sérialisation des octets utiles (ms), **estimée** : un seul hôte, aucun réseau."""
    return {o: {f"{r / 1e6:g}Mbit/s": transfer_time_s(n, r) * 1000 for r in rates} for o, n in useful.items()}


def total_costs(compute_ms: dict[str, float], frame_bytes: dict[str, int],
                rates: Sequence[float] = RATES_BPS) -> dict[str, dict[str, float]]:
    """Coût total par token (ms) et par débit : calcul nœud + client + sérialisation de la trame."""
    if set(compute_ms) - set(frame_bytes):
        raise ValueError("option sans taille de trame")
    return {f"{r / 1e6:g}Mbit/s": {o: ms + transfer_time_s(frame_bytes[o], r) * 1000
                                   for o, ms in compute_ms.items()} for r in rates}


def default_check(totals: dict[str, dict[str, float]], eligible: Sequence[str], candidate: str = "A",
                  margin: float = DEFAULT_MARGIN) -> dict:
    """A confirmée si, à chaque débit, coût(A) ≤ (1 + marge) × min(coûts éligibles)."""
    if candidate not in eligible:
        raise ValueError("le candidat doit être éligible")
    per_rate, ok = {}, True
    for rate, costs in totals.items():
        best = min(eligible, key=lambda o: costs[o])
        ratio = costs[candidate] / costs[best]
        per_rate[rate] = {"best": best, "candidate_over_best": ratio}
        ok = ok and ratio <= 1 + margin
    return {"confirmed": ok, "eligible": list(eligible), "margin": margin, "per_rate": per_rate}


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
            iters: int, seed: int, clock: Callable[[], int] = time.perf_counter_ns,
            prime_s: float = 0.0) -> dict[str, list[list[float]]]:
    """Séries de ``iters`` appels par opération ; ordre des opérations mélangé à chaque série.

    ``prime_s`` : avant chaque série, l'opération tourne sans mesure pendant ``prime_s`` secondes.
    Sans cela, une série GPU qui suit une opération CPU longue (tirage, tête CPU) trouve le GPU à
    horloge réduite : la tête mesurait alors 1,43 ms contre 0,65 ms GPU chaud (RTX 5090). Sur un
    nœud réel, la tête suit immédiatement les couches : l'état chaud est l'état représentatif.
    """
    names = list(ops)
    out: dict[str, list[list[float]]] = {n: [] for n in names}
    for rep in range(warmup + runs):
        order = names[:]
        random.Random(seed * 7919 + rep).shuffle(order)
        for n in order:
            deadline = clock() + int(prime_s * 1e9)
            while clock() < deadline:
                ops[n]()
                sync()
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
    ap.add_argument("--prime", type=float, default=0.2, help="s de préchauffe de chaque opération avant sa série")
    ap.add_argument("--cpu-threads", type=int, default=0, help="0 = valeur par défaut de torch")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    if not 1 <= a.context <= 4096 or a.runs < 30 or a.warmup < 1 or a.iters < 1 or not 0 <= a.prime <= 5:
        ap.error("contexte dans [1, 4096], runs ≥ 30, warmup ≥ 1, iters ≥ 1, prime dans [0, 5] s")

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
            "B_client_sample": lambda: int(b_out[1][sample_option_a(b_out[0], p_sample, sid, 0)]),
            "C_node": lambda: gpu_logits().cpu(),
            "C_client_greedy": lambda: sample_option_a(logits_cpu, p_greedy, sid, 0),
            "C_client_sample": lambda: sample_option_a(logits_cpu, p_sample, sid, 0),
            "D_node": lambda: h.cpu(),
            "D_client_gpu": lambda: int(head(rms_norm(h_cpu.to("cuda"), norm.weight, eps))[0, -1].argmax()),
            "D_client_gpu_sample": lambda: sample_option_a(head(rms_norm(h_cpu.to("cuda"), norm.weight, eps))[0, -1],
                                                           p_sample, sid, 0),
            "D_client_cpu_bf16": lambda: int(cpu_logits(w_cpu_bf16, n_cpu_bf16, h_cpu).argmax()),
            "D_client_cpu_f32": lambda: int(cpu_logits(w_cpu_f32, n_cpu_f32, h_cpu.float()).argmax()),
            "spec_head_1_position": lambda: head(h[:, -1:]),
            "spec_head_5_positions": lambda: head(h_spec),
        }
        stats = summarize(measure(ops, sync, a.warmup, a.runs, a.iters, a.seed, prime_s=a.prime), a.seed)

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
        "cpu_threads": torch.get_num_threads(), "prime_s_per_series": a.prime, "warmup": a.warmup, "runs": a.runs, "iters_per_run": a.iters,
        "head_bytes": head_bytes, "tied_embeddings": False,
        "bandwidth_Bps": {"gpu": bw_gpu, "cpu": bw_cpu,
                          "method": "copie de 2 Gio, 2 × octets / meilleur temps, après 0,5 s de préchauffe soutenue"},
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
    compute = {
        "greedy": {"A": med["A_node_greedy"], "B": med["B_node"] + med["B_client"],
                   "C": med["C_node"] + med["C_client_greedy"], "D": med["D_node"] + med["D_client_gpu"]},
        "sample_option_a": {"A": med["A_node_sample"], "B": med["B_node"] + med["B_client_sample"],
                            "C": med["C_node"] + med["C_client_sample"],
                            "D": med["D_node"] + med["D_client_gpu_sample"]},
    }
    totals = {mode: total_costs(c, frames) for mode, c in compute.items()}
    checks_default = {"greedy": default_check(totals["greedy"], "ABCD"),
                      "sample_option_a": default_check(totals["sample_option_a"], "ACD")}
    report["default_option"] = {
        "option": "A",
        "criterion": "coût total par token (nœud + trame de retour sérialisée au débit + client), médianes "
                     "mesurées ; A ≤ (1 + 5 %) × meilleur éligible à chaque débit ; glouton : A, B, C, D ; "
                     "échantillonné : A, C, D (tirage de B approximatif, non éligible)",
        "compute_ms": compute, "total_ms": totals, "checks": checks_default,
        "confirmed": {m: c["confirmed"] for m, c in checks_default.items()},
        "sampler_cost_ms": med["A_node_sample"] - med["A_node_greedy"],
        "sampler_note": "écart A échantillonné − A glouton : tirage sample_option_a sur CPU float64 "
                        "(vocabulaire complet), payé par toute option à tirage exact",
    }
    bad = [k for k in ("A_greedy_equals_argmax", "B_greedy_equals_argmax", "C_greedy_equals_argmax")
           if not exact[k]]
    not_confirmed = [f"option A non confirmée en mode {m}"
                     for m, ok in report["default_option"]["confirmed"].items() if not ok]
    report["verdict"] = "réussi" if not bad and not not_confirmed else "échoué"
    report["reasons"] = bad + not_confirmed
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")  # UTF-8 et LF même sous Windows
    print(dump_compact(report))
    return 0 if report["verdict"] == "réussi" else 1


if __name__ == "__main__":
    sys.exit(main())
