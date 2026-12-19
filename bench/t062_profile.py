"""Audit CPU de T-312 et, en option, du témoin E1 autonome T-052."""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from bench import t052_graph as timing
from bench import t312_logits as bench
from bench.m1_common import MAX_REPORT_BYTES, file_sha256

GRAPH_CLASS = "bf16-eager-static-graph-notf32-deterministic-b1"
REFERENCE = json.loads(bench.REFERENCE.read_bytes())
HISTORICAL = "02e9db4e2b848fb6ce77d2a33f6d480f323c67c4de77e4364acdd6828d972b76"


def require(condition, label):
    if not condition:
        raise ValueError(f"absent ou incohérent : {label}")


def same(actual, expected, label):
    # L'égalité Python confond True avec 1, même dans un dictionnaire imbriqué.
    require(json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True), label)


def number(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, label)
    return value


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "sha256")


def provenance(report):
    for key in ("model", "profile", "config_sha256", "shards_sha256", "dtype", "attn", "batch",
                "torch", "cuda", "transformers", "cublas_workspace", "physical_gpus", "processes",
                "gpu", "driver", "seed"):
        same(report[key], REFERENCE[key], key)
    same(report["torch_threads"], 1, "torch_threads")


def comparison(row, n):
    same(row["positions"], n + bench.STEPS, "positions")
    count, pre, first = row["diverging"], row["diverging_prefill"], row["first"]
    gap = number(row["max_abs_diff"], "max_abs_diff")
    require(type(count) is int and type(pre) is int and 0 <= pre <= n
            and 0 <= count - pre <= bench.STEPS, "divergences")
    same(row["logits_equal"], count == 0, "logits_equal")
    require(type(row["sequence_equal"]) is bool, "sequence_equal")
    if count:
        require(type(first) is int and (0 <= first <= n - pre if pre else
                n <= first <= n + bench.STEPS - count), "first")
    else:
        require(first is None and gap == 0, "écart sans divergence")
    # Une différence binaire (+0/-0) peut avoir un écart numérique nul.
    require(row["sequence_equal"] or (gap > 0 and (count > pre or pre > 1 or first == n - 1)),
            "séquence incompatible avec les logits")


def snapshot(values, cursors, reserved, label):
    require(isinstance(values, list) and len(values) == len(bench.COLUMNS), label)
    allocated, pool, used, tokens, kv = values
    require(all(type(x) is int and x > 0 for x in (allocated, pool, used))
            and allocated <= pool, label)
    same(tokens, cursors, label + " curseurs")
    same(kv, reserved, label + " KV")


def resources(data, n, bounds, graph, historical):
    stages = len(bounds)
    phases, checks = data["phases"], data["checks"]
    keep = n + bench.CANCEL_AT
    active = dict(opened=0, prefilled=n, running=keep, cancelled=keep)
    idle = {"released", "released_trimmed", "final_trimmed"}
    expected = set(active) | idle | {"before"}
    if graph:
        expected.update(("captured_trimmed", "destroyed_trimmed"))
        active.update(dict.fromkeys(idle | {"captured_trimmed"}, 0))
    require(set(phases) == expected, "phases")
    capacity = bench.LAYERS * (n + bench.STEPS) * bench.KV_BYTES
    for key, values in phases.items():
        snapshot(values, [active[key]] * stages if key in active else [],
                 capacity if key in active else 0, key)

    baseline = phases["captured_trimmed" if graph else "before"]
    flags = dict(suffix_zeroed=checks["suffix_zeroed"], released_zeroed=checks["released_zeroed"])
    require(all(type(x) is bool for x in flags.values()), "purge KV")
    for i, key in enumerate(("allocated", "reserved")):
        released = phases["released_trimmed" if i else "released"]
        flags[key + "_restored"] = released[i] == baseline[i] == phases["final_trimmed"][i]
        if graph:
            flags[key + "_after_destroy"] = phases["destroyed_trimmed"][i] == phases["before"][i]

    for key in (("cancel",) if graph else ("cancel", "abort_between_layers")):
        trials = data[key]
        require(isinstance(trials, list) and len(trials) == bench.CANCELS, key)
        for trial in trials:
            same(trial["layers_run"], bounds[0][1] if key == "cancel" else 1, "layers_run")
            number(trial["latency_ms"], "latency_ms")
            if graph:
                number(trial["submit_ms"], "submit_ms")
                same(trial["pending"], True, "annulation hors rejeu")

    if graph:
        require(number(data["capture_s"], "capture_s") > 0, "capture")
        same(data["device_residual"], phases["destroyed_trimmed"][2] - phases["before"][2],
             "device_residual")
        total = bench.STEPS * stages
        same(data["static_outputs"], total, "static_outputs")
        residual = data["static_outputs_nonzero_after_release"]
        require(type(residual) is int and 0 <= residual <= total, "sorties résiduelles")
        if not historical:
            pairs = data["release_nonzero"]
            require(isinstance(pairs, list) and len(pairs) == bench.CANCELS + 3, "libérations")
            for inputs, outputs in pairs:
                require(type(inputs) is int and 0 <= inputs <= stages and
                        type(outputs) is int and 0 <= outputs <= total, "buffers")
            same(residual, max(pair[1] for pair in pairs), "maximum résiduel")
            flags["static_zeroed"] = all(pair == [0, 0] for pair in pairs)
    same(checks, flags, "checks")


def performance(report, blockers):
    provenance(report)
    timing.check_reference(report, REFERENCE)
    # Le témoin autonome publié précède l'introduction du mode apparié.
    if "bench_sha256" in report or "paired" in report:
        same(report["paired"], False, "paired")
    for key, value in dict(task="T-052", experiment="E1-static",
                           numerical_class=GRAPH_CLASS, runs_per_context=timing.RUNS,
                           warmup_per_context=timing.WARMUP, same_tokens_as_e1=True).items():
        same(report[key], value, key)
    if report.get("bench_sha256") != file_sha256(Path(timing.__file__)):
        blockers.append("T-052 à remesurer avec le banc courant")
    require(set(report["contexts"]) == set(map(str, bench.CONTEXTS)), "contextes E1")
    metrics = {}
    for key, row in report["contexts"].items():
        same(row["tokens_sha256"], REFERENCE["contexts"][key]["tokens_sha256"], "tokens E1")
        same(row["deterministic"], True, "déterminisme")
        same(row["kv_bytes"], (int(key) + bench.STEPS) * bench.LAYERS * bench.KV_BYTES, "KV E1")
        for kind in ("ttft", "itl"):
            runs = row[kind]["runs_ms"]
            require(isinstance(runs, list) and len(runs) == timing.RUNS, kind)
            for run in runs:
                values = run if kind == "itl" else [run]
                require(isinstance(values, list) and len(values) == (bench.STEPS if kind == "itl" else 1)
                        and all(number(x, kind) > 0 for x in values), kind)
            q1, med, q3, p95 = np.percentile(runs, [25, 50, 75, 95])
            ratio = (q3 - q1) / med
            for field, value in dict(median_ms=med, p95_ms=p95, iqr_ms=q3-q1, iqr_over_median=ratio).items():
                require(abs(number(row[kind][field], field) - value) <= 0.00016, field)
            same(row[kind]["stable"], bool(ratio < .05), "stabilité " + kind)
            if kind == "itl":
                metrics[key] = dict(median_ms=float(med), iqr_over_median=float(ratio))
                if ratio >= .05:
                    blockers.append(f"{key} ITL instable")
    same([report["verdict"], report["reasons"]], timing.verdict(report["contexts"]), "verdict E1")
    return metrics


def audit(report, graph=None):
    """Refuse les preuves manquantes, conserve les résultats négatifs complets."""
    try:
        return _audit(report, graph)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"rapport incomplet ou mal formé : {exc}") from exc


def _audit(report, graph):
    provenance(report)
    blockers = []
    digest(report["bench_sha256"])
    historical = report["bench_sha256"] == HISTORICAL
    if report["bench_sha256"] != file_sha256(Path(bench.__file__)):
        blockers.append("T-312 à remesurer avec le banc courant")
    for key, value in dict(task="T-312", cuts=bench.CUTS, decode_steps=bench.STEPS,
                           cancel_after_decode_steps=bench.CANCEL_AT, resource_columns=bench.COLUMNS,
                           numerical_class=dict(eager=REFERENCE["numerical_class"], graph=GRAPH_CLASS)).items():
        same(report[key], value, key)
    configs = report["configs"]
    verdicts = bench.summarize(configs)
    matches = {}
    for name, config in configs.items():
        bounds = bench.bounds(None if name == "mono" else int(name))
        same(config["bounds"], bounds, name + " bornes")
        snapshot(config["loaded"], [], 0, "loaded")
        for field in ("gpu_before", "gpu_after"):
            require(isinstance(config[field], dict) and config[field], field)
        for key, row in config["contexts"].items():
            n = int(key)
            same(row["control_first"], n + bench.CONTROL_AT, "témoin")
            for field in ("input_tokens_sha256", "choices_sha256"):
                digest(row[field])
                same(row[field], configs["mono"]["contexts"][key][field], field)
            matches[key] = [row["choices_sha256"]] == REFERENCE["contexts"][key]["tokens_sha256"]
            for result in row["comparisons"].values():
                comparison(result, n)
            for mode in ("eager", "graph"):
                resources(row[mode], n, bounds, mode == "graph", historical)
            if row["graph"]["static_outputs_nonzero_after_release"]:
                blockers.append(f"{name}/{key} sorties statiques non purgées")
    same(report["choices_match_e1"], matches, "choices_match_e1")
    same(report["verdicts"], verdicts, "verdicts")
    if not all(matches.values()):
        blockers.append("choix différents de E1")
    for kind in ("logits", "sequence"):
        for name, results in verdicts[kind].items():
            blockers.extend(f"{name} {kind} {key}" for key, ok in results.items() if not ok)
    for name, modes in verdicts["resources"].items():
        for mode, flags in modes.items():
            blockers.extend(f"{name} {mode} {key}" for key, ok in flags.items() if not ok)
    if graph is None:
        blockers.append("témoin E1 autonome absent")
    metrics = performance(graph, blockers) if graph is not None else {}
    return dict(verdicts=verdicts, itl=metrics, blockers=blockers, candidate=not blockers)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "clé JSON dupliquée")
    return result


def read(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_REPORT_BYTES + 3)
    require(len(raw) <= MAX_REPORT_BYTES + 2, "taille JSON")
    report = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(report, dict), "objet JSON")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logits", type=Path)
    parser.add_argument("--graph", type=Path)
    args = parser.parse_args(argv)
    try:
        result = audit(read(args.logits), read(args.graph) if args.graph else None)
    except (ValueError, OSError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(not result["candidate"])


if __name__ == "__main__":
    raise SystemExit(main())
