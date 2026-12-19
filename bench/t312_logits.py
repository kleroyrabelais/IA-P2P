"""T-312. Logits M1 par coupure, eager contre graphes CUDA, et ressources autour d'une annulation.

Chaque configuration (monolithe, puis deux étages par coupure) tourne dans un processus enfant
qui charge ses plages de couches. Le mode eager passe par ``QwenM1Engine``. Le mode graphes
reprend le profil expérimental de T-052 (cache statique, Prefill eager, un ``CUDAGraph`` par
position de Decode), ici par étage. Les entrées Decode imposées sont les choix gloutons du
monolithe eager : à entrées égales, l'égalité de tous les choix équivaut alors à celle de la
séquence générée librement. Le banc mesure, il ne choisit pas le profil E1 (T-062).
"""
import argparse
import gc
import json
import multiprocessing as mp
import sys
import tempfile
import threading
from pathlib import Path
from time import perf_counter

import torch

from bench.m1_common import (QWEN_VOCAB, deterministic_cuda, dump_compact, e2_module, file_sha256,
                             gpu_state, ids_sha256, provenance, random_prompt)
from p2pinfer import qwen_m1
from p2pinfer.engine import Phase
from p2pinfer.errors import EngineError, ErrorCode
from p2pinfer.sampling import SamplingParams, sample_option_a

LAYERS, SEED = 28, 42
CUTS = (7, 14, 21)
CONTEXTS = (128, 512, 2048)
STEPS = 32            # entrées Decode imposées, soit 33 choix comme E1
CANCEL_AT = 8         # pas Decode confirmés avant l'annulation
CONTROL_AT = 16       # entrée Decode altérée par le témoin de sensibilité
CANCELS = 5           # sessions annulées par mode et par contexte
KV_BYTES = 2048       # octets par couche et par position
FREE_BYTES = 23 << 30
REFERENCE = Path(__file__).parent / "results/e1_qwen_7b_rtx5090.json"
COMPARISONS = ("eager_vs_mono", "graph_vs_eager", "graph_vs_mono",
               "eager_after_cancel", "graph_after_cancel")
COLUMNS = ("allocated", "reserved", "device_used", "kv_used_tokens", "kv_reserved")


def bounds(cut):
    return [(0, LAYERS)] if cut is None else [(0, cut), (cut, LAYERS)]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def cancelled_error():
    return EngineError(ErrorCode.E_CANCELLED, "session annulée")


def comparisons(name):
    """Le monolithe est son propre témoin : ses deux comparaisons à « mono » seraient vides."""
    return [key for key in COMPARISONS if name != "mono" or not key.endswith("_vs_mono")]


def greedy(logits, n):
    """Choix gloutons de la dernière position du Prefill puis de chaque Decode."""
    params = SamplingParams(temperature=0.0, seed=SEED)
    return [sample_option_a(row, params, bytes(16), i) for i, row in enumerate(logits[n - 1:])]


def compare(actual, expected, n):
    """Compare les octets de chaque position. Les deux verdicts sont indépendants."""
    if (type(n) is not int or n <= 0 or actual.shape != expected.shape or actual.ndim != 2
            or actual.shape[0] <= n or not actual.shape[1]
            or actual.dtype != torch.bfloat16 or expected.dtype != torch.bfloat16):
        raise ValueError("passages de formes ou dtypes incompatibles")
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("logits non finis")
    rows = (actual.contiguous().view(torch.int16) != expected.contiguous().view(torch.int16)).any(dim=1)
    bad = rows.nonzero().flatten().tolist()
    gap = max((float((actual[i].double() - expected[i].double()).abs().max()) for i in bad), default=0.0)
    return dict(logits_equal=not bad, sequence_equal=greedy(actual, n) == greedy(expected, n),
                positions=len(rows), diverging=len(bad), diverging_prefill=sum(i < n for i in bad),
                first=bad[0] if bad else None, max_abs_diff=gap)


def summarize(configs, cuts=CUTS, contexts=CONTEXTS, steps=STEPS):
    """Verdicts séparés. Un passage absent ou partiel est refusé, jamais ignoré."""
    if set(configs) != {"mono", *map(str, cuts)}:
        raise ValueError("configurations incomplètes")
    verdicts = dict(logits={}, sequence={}, resources={})
    for name, config in configs.items():
        if set(config["contexts"]) != set(map(str, contexts)):
            raise ValueError("contextes incomplets")
        for n in contexts:
            row = config["contexts"][str(n)]
            if set(row["comparisons"]) != set(comparisons(name)):
                raise ValueError("comparaisons incomplètes")
            for key, result in row["comparisons"].items():
                if result["positions"] != n + steps:
                    raise ValueError("positions incomplètes")
                if result["logits_equal"] != (result["diverging"] == 0):
                    raise ValueError("verdict de logits incohérent")
            if row["control_first"] != n + CONTROL_AT:
                raise ValueError("témoin de sensibilité absent ou inattendu")
        for kind in ("logits", "sequence"):
            verdicts[kind][name] = {key: all(config["contexts"][str(n)]["comparisons"][key][kind + "_equal"]
                                             for n in contexts) for key in comparisons(name)}
        verdicts["resources"][name] = {
            mode: {key: all(config["contexts"][str(n)][mode]["checks"][key] for n in contexts)
                   for key in config["contexts"][str(contexts[0])][mode]["checks"]}
            for mode in ("eager", "graph")}
    return verdicts


class EagerPipeline:
    """Moteurs du dépôt enchaînés, frontière BF16 recopiée par la RAM."""

    def __init__(self, engines, capacity):
        self.engines, self.capacity, self.cursor = engines, capacity, 0
        for engine in engines:
            engine.kv_reserve("s", capacity)

    def storages(self):
        return [layer.storage for e in self.engines for layer in e._sessions["s"].cache.layers]

    def usage(self):
        reports = [e.telemetry_report() for e in self.engines]
        return [r["kv_used_tokens"] for r in reports], sum(r["kv_reserved_bytes"] for r in reports)

    def step(self, x):
        phase = Phase.DECODE if self.cursor else Phase.PREFILL
        length = len(x)
        for engine in self.engines:
            name = "token_ids" if engine.spec.has_embedding else "residual_stream"
            (x,) = engine.forward("s", {name: x}, self.cursor, phase).values()
        self.cursor += length
        return x

    def cancel(self):
        for engine in self.engines:
            engine.cancel("s")

    def release(self):
        for engine in self.engines:
            engine.kv_release("s")


class StageGraph:
    """Un étage [start, end) : Prefill eager sur cache statique, un graphe par position de Decode."""

    def __init__(self, model, start, end, n, steps):
        self.model, self.start, self.end, self.n = model, start, end, n
        self.capacity = n + steps
        self.cache = qwen_m1._cache(end - start, self.capacity, "cuda")
        self.columns = torch.arange(self.capacity, device="cuda")
        self.visible = torch.zeros((1, 1, 1, self.capacity), dtype=torch.bfloat16, device="cuda")
        shape, dtype = ((1,), torch.long) if start == 0 else ((1, 3584), torch.bfloat16)
        self.input = torch.zeros(shape, dtype=dtype, device="cuda")
        blank = torch.zeros((n, *shape[1:]), dtype=dtype, device="cuda")
        self.steps = []
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.forward(blank, self.columns[:n])
            for pos in range(n, n + 3):
                self.forward(self.input, self.columns[pos:pos+1], self.visible[..., :pos+1])
            self.cache.reset()
            self.forward(blank, self.columns[:n])
        stream.synchronize()
        pool = torch.cuda.graph_pool_handle()
        for pos in range(n, self.capacity):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, pool=pool):
                out = self.forward(self.input, self.columns[pos:pos+1], self.visible[..., :pos+1])
            self.steps.append((graph, out))
        self.clear()
        torch.cuda.synchronize()

    def forward(self, x, positions, mask=None):
        name = "inputs_embeds" if self.start else "input_ids"
        out = self.model.model(**{name: x.unsqueeze(0)}, past_key_values=self.cache, use_cache=True,
                               cache_position=positions, attention_mask=mask).last_hidden_state
        return (self.model.lm_head(out) if self.end == LAYERS else out)[0]

    def prefill(self, x):
        return self.forward(x.cuda(), self.columns[:self.n])

    def launch(self, x, position):
        """Soumet le rejeu entier de l'étage. Aucun point d'arrêt n'existe à l'intérieur."""
        graph, out = self.steps[position - self.n]
        self.input.copy_(x)
        graph.replay()
        return out

    def crop(self, length):
        for layer in self.cache.layers:
            layer.crop(length)
        self.input.zero_()
        # Aucune sortie n'est nécessaire au rejeu suivant, même si le KV est conservé.
        for _, out in self.steps:
            out.zero_()

    def clear(self):
        self.crop(0)


class GraphPipeline:
    def __init__(self, stages, capacity):
        self.stages, self.capacity = stages, capacity
        self.cursor = 0
        self.cancelled = threading.Event()

    def storages(self):
        return [layer.storage for s in self.stages for layer in s.cache.layers]

    def usage(self):
        return [self.cursor] * len(self.stages), sum(b.numel() * 2 for b in self.storages())

    def step(self, x, launched=None):
        if self.cancelled.is_set():
            raise cancelled_error()
        if self.cursor + len(x) > self.capacity:
            raise EngineError(ErrorCode.E_LIMIT, "capacité du graphe dépassée")
        length = len(x)
        for k, stage in enumerate(self.stages):
            out = stage.launch(x, self.cursor) if self.cursor else stage.prefill(x)
            if launched is not None:
                launched(k)
            x = out.cpu()  # attend la fin du rejeu avant tout examen de l'annulation
            if self.cancelled.is_set():
                for s in self.stages:
                    s.crop(self.cursor)
                raise cancelled_error()
        self.cursor += length
        return x

    def cancel(self):
        self.cancelled.set()

    def release(self):
        """Purge KV, entrées et sorties en conservant les adresses capturées."""
        for stage in self.stages:
            stage.clear()
        self.cursor = 0
        self.cancelled.clear()


def run_session(pipe, prompt, tokens=None):
    """Prefill puis Decode. Sans ``tokens``, suit ses propres choix gloutons (témoin)."""
    n = len(prompt)
    if not n or (tokens is not None and len(tokens) != STEPS + 1):
        raise ValueError("passage incomplet")

    def checked_step(ids):
        out = pipe.step(torch.tensor(ids))
        # L'affectation PyTorch seule autorise la diffusion et les conversions implicites.
        if out.shape != (len(ids), QWEN_VOCAB) or out.dtype != torch.bfloat16:
            raise ValueError("sortie logits incompatible")
        return out

    logits = torch.empty((n + STEPS, QWEN_VOCAB), dtype=torch.bfloat16)
    logits[:n] = checked_step(prompt)
    params = SamplingParams(temperature=0.0, seed=SEED)
    for i in range(STEPS):
        token = tokens[i] if tokens else sample_option_a(logits[n + i - 1], params, bytes(16), i)
        logits[n + i] = checked_step([token])[0]
    return logits


def snapshot(pipe=None):
    torch.cuda.synchronize()
    gc.collect()
    free, total = torch.cuda.mem_get_info()
    tokens, reserved = pipe.usage() if pipe else ([], 0)
    return [torch.cuda.memory_allocated(), torch.cuda.memory_reserved(), total - free, tokens, reserved]


def trimmed(pipe=None):
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    return snapshot(pipe)


def expect_cancel(fn):
    try:
        fn()
    except EngineError as exc:
        if exc.code == ErrorCode.E_CANCELLED:
            return
        raise
    raise RuntimeError("annulation sans effet")


def zero_from(storages, position):
    return all(not b[:, :, :, position:].count_nonzero() for b in storages)


def cancel_session(pipe, prompt, tokens, trigger):
    """Annule au pas CANCEL_AT + 1, pendant un calcul lancé, puis libère."""
    n, keep = len(prompt), len(prompt) + CANCEL_AT
    phases = {"opened": snapshot(pipe)}
    pipe.step(torch.tensor(prompt))
    phases["prefilled"] = snapshot(pipe)
    for token in tokens[:CANCEL_AT]:
        pipe.step(torch.tensor([token]))
    phases["running"] = snapshot(pipe)
    buffers = pipe.storages()
    filled = all(b[:, :, :, n - 1:keep].count_nonzero() for b in buffers)
    seen = trigger(pipe, torch.tensor([tokens[CANCEL_AT]]))
    phases["cancelled"] = snapshot(pipe)
    suffix = zero_from(buffers, keep)
    prefix = all(b[:, :, :, :keep].count_nonzero() for b in buffers)
    expect_cancel(lambda: pipe.step(torch.tensor([tokens[CANCEL_AT]])))
    pipe.release()
    purged = zero_from(buffers, 0)
    require(filled and prefix, "KV vide avant libération : contrôle de purge sans objet")
    return phases, dict(suffix_zeroed=suffix, released_zeroed=purged), seen


def eager_trigger(abort):
    """Demande l'annulation après la première couche du premier étage.

    ``abort=False`` : comportement du moteur. ``abort=True`` : exception levée entre deux
    couches, possibilité de l'exécution eager que le moteur n'utilise pas aujourd'hui.
    """
    def trigger(pipe, x):
        done, start = [], []

        def hook(*_):
            done.append(1)
            if len(done) == 1:
                start.append(perf_counter())
                pipe.cancel()
                if abort:
                    raise cancelled_error()

        hooks = [layer.register_forward_hook(hook) for e in pipe.engines for layer in e.model.model.layers]
        try:
            expect_cancel(lambda: pipe.step(x))
            return dict(latency_ms=1000 * (perf_counter() - start[0]), layers_run=len(done))
        finally:
            for h in hooks:
                h.remove()
    return trigger


def graph_trigger(pipe, x):
    """Demande l'annulation dès que le rejeu du premier étage est soumis."""
    stages, seen = [], {}
    begin = perf_counter()

    def launched(k):
        stages.append(k)
        if k == 0:
            event = torch.cuda.Event()
            event.record()
            seen["pending"] = not event.query()
            seen["start"] = perf_counter()
            pipe.cancel()

    expect_cancel(lambda: pipe.step(x, launched))
    return dict(latency_ms=1000 * (perf_counter() - seen["start"]), pending=seen["pending"],
                submit_ms=1000 * (seen["start"] - begin),
                layers_run=sum(pipe.stages[k].end - pipe.stages[k].start for k in stages))


def merge(checks):
    return {key: all(c[key] for c in checks) for key in checks[0]}


def measure_eager(engines, prompt, tokens):
    capacity = len(prompt) + STEPS

    def session(fn):
        pipe = EagerPipeline(engines, capacity)
        try:
            return fn(pipe)
        finally:
            if "s" in engines[0]._sessions:
                pipe.release()

    logits = session(lambda p: run_session(p, prompt, tokens))
    tokens = tokens or greedy(logits, len(prompt))
    before = trimmed()
    trials = [session(lambda p: cancel_session(p, prompt, tokens, eager_trigger(False)))
              for _ in range(CANCELS)]
    phases = dict(before=before, **trials[0][0], released=snapshot(), released_trimmed=trimmed())
    aborts = [session(lambda p: cancel_session(p, prompt, tokens, eager_trigger(True)))
              for _ in range(CANCELS)]
    again = session(lambda p: run_session(p, prompt, tokens))
    phases["final_trimmed"] = trimmed()
    checks = merge([t[1] for t in trials + aborts])
    checks["allocated_restored"] = phases["released"][0] == before[0] == phases["final_trimmed"][0]
    checks["reserved_restored"] = phases["released_trimmed"][1] == before[1] == phases["final_trimmed"][1]
    return logits, tokens, again, dict(phases=phases, checks=checks, cancel=[t[2] for t in trials],
                                       abort_between_layers=[t[2] for t in aborts])


class AuditedGraphPipeline(GraphPipeline):
    """Comptages après chaque libération, hors latence d'annulation."""

    def __init__(self, stages, capacity):
        super().__init__(stages, capacity)
        self.residuals = []

    def release(self):
        super().release()
        self.residuals.append([
            sum(bool(s.input.count_nonzero()) for s in self.stages),
            sum(bool(out.count_nonzero()) for s in self.stages for _, out in s.steps),
        ])


def measure_graph(engines, prompt, tokens):
    n, phases = len(prompt), dict(before=trimmed())
    start = perf_counter()
    stages = [StageGraph(e.model, e.spec.start, e.spec.end, n, STEPS) for e in engines]
    capture = perf_counter() - start
    pipe = AuditedGraphPipeline(stages, n + STEPS)
    logits = run_session(pipe, prompt, tokens)
    pipe.release()
    phases["captured_trimmed"] = trimmed(pipe)
    trials = [cancel_session(pipe, prompt, tokens, graph_trigger) for _ in range(CANCELS)]
    phases.update(trials[0][0], released=snapshot(pipe), released_trimmed=trimmed(pipe))
    again = run_session(pipe, prompt, tokens)
    pipe.release()
    phases["final_trimmed"] = trimmed(pipe)
    # Témoin : une seule entrée altérée doit être détectée à sa position exacte.
    altered = list(tokens)
    altered[CONTROL_AT] = (altered[CONTROL_AT] + 1) % QWEN_VOCAB
    control = compare(run_session(pipe, prompt, altered), logits, n)["first"]
    pipe.release()
    checks = merge([t[1] for t in trials])
    idle = phases["captured_trimmed"]
    checks["allocated_restored"] = phases["released"][0] == idle[0] == phases["final_trimmed"][0]
    checks["reserved_restored"] = phases["released_trimmed"][1] == idle[1] == phases["final_trimmed"][1]
    residuals = pipe.residuals
    checks["static_zeroed"] = all(pair == [0, 0] for pair in residuals)
    del pipe, stages
    phases["destroyed_trimmed"] = trimmed()
    checks["allocated_after_destroy"] = phases["destroyed_trimmed"][0] == phases["before"][0]
    checks["reserved_after_destroy"] = phases["destroyed_trimmed"][1] == phases["before"][1]
    return logits, again, control, dict(phases=phases, checks=checks, cancel=[t[2] for t in trials],
                               capture_s=capture,
                               device_residual=phases["destroyed_trimmed"][2] - phases["before"][2], static_outputs=STEPS * len(engines),
                               release_nonzero=residuals,
                               static_outputs_nonzero_after_release=max(pair[1] for pair in residuals))


@torch.inference_mode()
def measure(folder, cut, work):
    deterministic_cuda(SEED)
    torch.set_num_threads(1)
    free = torch.cuda.mem_get_info()[0]
    require(free >= FREE_BYTES, f"23 Gio libres requis, {free >> 20} Mio disponibles")
    result = dict(bounds=bounds(cut), gpu_before=gpu_state())
    if cut is None:
        result["provenance"] = provenance(folder)
        ref = json.loads(REFERENCE.read_bytes())
        for key in ("config_sha256", "shards_sha256", "dtype", "batch", "attn", "torch", "transformers", "cuda"):
            require(result["provenance"][key] == ref[key], f"profil E1 incompatible ({key})")
    # Les empreintes des shards sont vérifiées une fois par le monolithe. Le chargeur d'E2
    # évite ensuite de recopier 15 Go par étage, le moteur reste celui du dépôt.
    qwen_m1.load_stage = e2_module().load_stage
    engines = [qwen_m1.QwenM1Engine(folder, a, b) for a, b in result["bounds"]]
    result["loaded"] = trimmed()
    full = random_prompt(max(CONTEXTS), QWEN_VOCAB, SEED)
    result["contexts"] = {}
    for n in CONTEXTS:
        prompt, path = full[:n], work / f"{n}.bf16"
        tokens = None if cut is None else json.loads((work / f"{n}.json").read_bytes())
        eager, tokens, eager_again, eager_row = measure_eager(engines, prompt, tokens)
        if cut is None:
            (work / f"{n}.json").write_text(json.dumps(tokens))
            path.write_bytes(eager.view(torch.uint8).numpy().tobytes())
        mono = torch.from_file(str(path), shared=False, size=eager.numel(),
                               dtype=torch.bfloat16).view(eager.shape)
        graph, graph_again, control, graph_row = measure_graph(engines, prompt, tokens)
        pairs = dict(eager_vs_mono=(eager, mono), graph_vs_eager=(graph, eager), graph_vs_mono=(graph, mono),
                     eager_after_cancel=(eager_again, eager), graph_after_cancel=(graph_again, graph))
        result["contexts"][str(n)] = dict(
            input_tokens_sha256=ids_sha256(prompt + tokens[:STEPS]), choices_sha256=ids_sha256(tokens),
            comparisons={key: compare(a, b, n) for key, (a, b) in pairs.items()
                         if key in comparisons("mono" if cut is None else str(cut))},
            control_first=control,
            eager=eager_row, graph=graph_row)
        print(cut, n, {k: v["diverging"] for k, v in result["contexts"][str(n)]["comparisons"].items()},
              eager_row["checks"], graph_row["checks"], file=sys.stderr, flush=True)
    result["gpu_after"] = gpu_state()
    return result


def child(folder, cut, work, pipe):
    with pipe:
        pipe.send(measure(folder, cut, work))


def isolated(folder, cut, work, timeout=1800):
    ctx = mp.get_context("spawn")
    rx, tx = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=child, args=(folder, cut, work, tx))
    with rx, tx:
        proc.start()
        tx.close()
        try:
            require(rx.poll(timeout), "délai de mesure dépassé")
            result = rx.recv()
            proc.join(60)
            require(proc.exitcode == 0, "processus de mesure en échec")
            return result
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join()


def run(folder, work):
    configs = {}
    with tempfile.TemporaryDirectory(dir=work) as temp:
        for cut in (None, *CUTS):
            configs["mono" if cut is None else str(cut)] = isolated(folder, cut, Path(temp))
    info = configs["mono"].pop("provenance")
    ref = json.loads(REFERENCE.read_bytes())["contexts"]
    rows = configs["mono"]["contexts"]
    info.update(task="T-312", engine="QwenM1Engine eager / graphes CUDA par étage (profil T-052)",
                numerical_class=dict(eager=info["numerical_class"],
                                     graph="bf16-eager-static-graph-notf32-deterministic-b1"),
                bench_sha256=file_sha256(Path(__file__)), processes=1, torch_threads=1,
                seed=SEED, cuts=CUTS, decode_steps=STEPS, cancel_after_decode_steps=CANCEL_AT,
                resource_columns=COLUMNS,
                choices_match_e1={n: [rows[n]["choices_sha256"]] == ref[n]["tokens_sha256"] for n in rows},
                scope="un GPU, batch 1, étages dans un même processus, frontière BF16 par la RAM sans trame ; "
                      "Prefill eager dans les deux modes ; décision de profil laissée à T-062")
    return dict(info, verdicts=summarize(configs), configs=configs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--work", type=Path, help="dossier des logits temporaires (environ 1 Go)")
    args = parser.parse_args()
    report = run(args.folder, args.work)
    args.report.write_text(dump_compact(report) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report["verdicts"], indent=1))
