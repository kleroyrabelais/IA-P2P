# IA-P2P — Distributed P2P AI Inference Platform

Run language models too large for a single machine by splitting **Transformer layer ranges**
across several computers on a private network (pipeline parallelism). Specification:
[`docs/cahier-des-charges-v8.md`](docs/cahier-des-charges-v8.md) (French; the CDC v8).

> Goal: make it possible, not faster. No WAN speed-up is promised (CDC §0.1).

## Status

Phase 0 / early Phase 1: Python reference core (`src/p2pinfer`) — binary protocol, signed
manifest, counter-based randomness, memory admission, partitionable PyTorch engine, cut test.
See [`docs/TASKS.md`](docs/TASKS.md).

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