# IA-P2P — Distributed P2P AI Inference Platform

Run language models too large for a single machine by splitting **Transformer layer ranges**
across several computers on a private network (pipeline parallelism). Specification:
[Full v9 specification proposal (French)](docs/cahier-des-charges-v9.md).

> Goal: make it possible, not faster. No WAN speed-up is promised (CDC §0.1).

## Status

**Phase 0.** On one RTX 5090, the monolithic and two-process runs of Qwen2.5-7B in BF16 produced bit-identical logits. Cross-GPU calibration awaits a second GPU class. [E2 result](bench/results/e2_qwen_7b_rtx5090.json)

**Phase 1 in progress.** Qwen2.5-7B BF16 runs on two TCP loopback workers on the RTX 5090: verified weights, bit-identical logits and KV released after disconnect ([T-037](bench/results/e2_worker_qwen_rtx5090.json)). The placement planner checks contiguous layer ranges against each host’s memory budget. The next milestone is an end-to-end M1 request on two authenticated LAN hosts, followed by an M2 run demonstrating the memory benefit.

CPU verification confirmed that all 339 tensors across 30 signed M1 partitions match the source weights exactly. On one RTX 5090, the two signed stages produced the same 9 greedy tokens as the full model ([T-053, French](docs/adr/0015-manifestes-signes-m1.md)).

The boundary journal and local M1 replay also pass bit-exact checks; automatic network recovery remains to be integrated ([T-049, French](docs/journal-frontiere.md)).

[Phase 0–6 roadmap (French)](docs/plan-des-phases.md) · [Task board](docs/TASKS.md)

## Getting started

```bash
py -m pip install -e .[dev]
py -m pytest -q
```

## Contributing (humans and AI)

Read [`AGENTS.md`](AGENTS.md): fetch before/after each step, one commit per step, push at the
end of a task.

## Structure (CDC Annex E.1)

```text
docs/          specification, decision records (adr/), tasks
schemas/       manifest JSON Schema, OpenAPI, Protobuf
conformance/   normative vectors
src/p2pinfer/ Python reference core (protocol, manifest, engine, memory, sessions)
agent/         host agent (Rust)
engine/ partitioner/ orchestrator/ client/ bench/ ops/
```

[French README](README.md)
