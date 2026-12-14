# IA-P2P — Plateforme d'inférence IA distribuée en P2P

Exécuter des modèles de langage trop gros pour une seule machine en répartissant des **plages de couches
Transformer** entre plusieurs ordinateurs d'un réseau privé (pipeline parallelism). Spécification :
[Cahier des charges v9, proposition complète](docs/cahier-des-charges-v9.md).

> Finalité : rendre possible, pas accélérer. Aucun gain de vitesse WAN n'est promis (CDC §0.1).

## État

**Phase 0.** Sur une RTX 5090, Qwen2.5-7B en BF16 donne les mêmes logits bit à bit en monolithe et en deux processus. La calibration inter-GPU attend une seconde classe de matériel. [Résultat E2](bench/results/e2_qwen_7b_rtx5090.json)

**Phase 1 en cours.** Qwen2.5-7B BF16 fonctionne sur deux workers TCP loopback de la RTX 5090 : poids vérifiés, logits identiques au monolithe et KV libéré après déconnexion ([T-037](bench/results/e2_worker_qwen_rtx5090.json)). Le planificateur vérifie les plages de couches et le budget de chaque hôte. Le prochain jalon est une requête M1 de bout en bout sur deux machines LAN authentifiées, puis une exécution M2 qui démontre le bénéfice mémoire.

La vérification CPU des partitions M1 signées confirme que les 339 tenseurs des 30 partitions sont identiques aux sources. Sur une RTX 5090, les deux étages signés ont produit les mêmes 9 tokens gloutons que le modèle complet ([T-053](docs/adr/0015-manifestes-signes-m1.md)).

Le journal de frontière et son rejeu local sur M1 sont également validés bit à bit ; la reprise réseau automatique reste à intégrer ([T-049](docs/journal-frontiere.md)).

[Plan des phases 0 à 6](docs/plan-des-phases.md) · [Tableau des tâches](docs/TASKS.md)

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
