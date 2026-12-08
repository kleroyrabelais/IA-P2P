# IA-P2P — Plateforme d'inférence IA distribuée en P2P

Exécuter des modèles de langage trop gros pour une seule machine en répartissant des **plages de couches
Transformer** entre plusieurs ordinateurs d'un réseau privé (pipeline parallelism). Spécification :
[`docs/cahier-des-charges-v8.md`](docs/cahier-des-charges-v8.md).

> Finalité : rendre possible, pas accélérer. Aucun gain de vitesse WAN n'est promis (CDC §0.1).

## État

Phase 0 / début Phase 1 : cœur Python de référence (`src/p2pinfer`) — protocole binaire, manifeste signé,
aléa à compteur, admission mémoire, moteur PyTorch partitionnable, test de coupure.
Voir [`docs/TASKS.md`](docs/TASKS.md).

## Démarrer

```bash
py -m pip install -e .[dev]
py -m pytest -q
```

## Contribuer (humains et IA)

Lire [`AGENTS.md`](AGENTS.md) : fetch avant/après chaque étape, un commit par étape, push à la fin d'une tâche.

## Structure (CDC Annexe E.1)

```text
docs/          cahier des charges, fiches de décision (adr/), tâches
schemas/       JSON Schema du manifeste, OpenAPI, Protobuf
conformance/   vecteurs normatifs
src/p2pinfer/  cœur Python de référence (protocole, manifeste, moteur, mémoire, sessions)
agent/         agent hôte (Rust)
engine/ partitioner/ orchestrator/ client/ bench/ ops/
```
