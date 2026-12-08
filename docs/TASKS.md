# Tableau des tâches

Statuts : `À FAIRE` · `EN COURS (IA)` · `FAIT` · `BLOQUÉ (raison)`.
Niveaux : **H** = Claude · **M** = Gemini / ChatGPT · **L** = Qwen local / tous. Voir `AGENTS.md`.
Lots de travail (WP) : CDC Annexe E.2.

## Partie 1 — Fondations Phase 0 / début Phase 1 (cœur Python)

| ID | Niv. | WP | Tâche | Réf. CDC | Statut |
| --- | --- | --- | --- | --- | --- |
| T-001 | H | — | Squelette du dépôt, règles multi-IA, tableau des tâches | Ann. E.1 | FAIT (Claude) |
| T-010 | H | WP3 | Trame d'activation binaire + HELLO/CREDIT, bornes avant allocation, codes d'erreur | §7.5, §7.6, Ann. B | EN COURS (Claude) |
| T-011 | H | WP2 | Générateur d'aléa à compteur (Philox) + échantillonneur option A | §9.6, §2.6 | EN COURS (Claude) |
| T-012 | H | WP1 | JSON Schema du manifeste, validateur, racine Merkle, signature Ed25519 | §6.3, §6.6, Ann. A | EN COURS (Claude) |
| T-013 | H | WP5 | Calcul mémoire / KV, règle M2, admission atomique par bail | §1.6, §10.1, §10.2, §20.2 | EN COURS (Claude) |
| T-014 | H | WP2 | Moteur de référence PyTorch : petit Transformer contrôlé, partitions, KV par partition, `kv_truncate` | §9.1, §9.2 | EN COURS (Claude) |
| T-015 | H | WP2 | Test de coupure E2 (monolithique vs partitions, bit à bit) | §9.7, §17.2 | EN COURS (Claude) |
| T-016 | H | WP3 | Pipeline 2 processus sur localhost (trames + handshake), option A | §16.5 | EN COURS (Claude) |
| T-017 | H | WP5 | Machine à états de session + invariants | §8.7 | EN COURS (Claude) |

## Partie 2 — Ouvertes aux autres IA

| ID | Niv. | WP | Tâche | Réf. CDC | Statut |
| --- | --- | --- | --- | --- | --- |
| T-100 | M | WP5 | Schéma OpenAPI 3.1 du plan de contrôle (`schemas/control-plane.openapi.yaml`) : création de session → plan estimé, lecture, annulation, annonces de capacités, reçus, catalogue, santé | §8.8 | À FAIRE |
| T-101 | M | WP0 | Script `bench/e1_itl_baseline.py` : 30 exécutions, 3 longueurs de contexte, médiane / p95 / IQR sur le moteur de référence (après T-014) | §16.1, §17.2 E1 | À FAIRE |
| T-102 | M | WP8 | API locale minimale compatible OpenAI (`/v1/models`, `/v1/chat/completions` + SSE) sur 127.0.0.1, clé locale, **refus explicite** des paramètres non supportés | §14.2, §9.6 | À FAIRE |
| T-103 | M | WP4 | Agent hôte Rust (`agent/`) : squelette cargo, inventaire CPU/RAM/GPU (NVML optionnel), sortie JSON | §5.1 | À FAIRE |
| T-104 | M | WP1 | CLI `partitioner` : à partir d'un `config.json` HF + safetensors, produire les partitions `[start,end)` et un manifeste conforme à T-012 | §6.2 | À FAIRE (après T-012) |
| T-105 | M | WP3 | Fuzzing du parseur de trames (hypothesis ou atheris) : aucune exception hors `ProtocolError` | §12.3 | À FAIRE (après T-010) |
| T-106 | M | WP0 | Fiche E9 : tableau Petals, exo, distributed-llama, prima.cpp, llama.cpp RPC (commit, licence, maintenance, limites) dans `docs/e9-alternatives.md` | §17.2 E9 | À FAIRE |
| T-200 | L | — | `README.en.md` : traduction anglaise du README | §14.4 | À FAIRE |
| T-201 | L | — | Glossaire `docs/glossaire.md` à partir de l'Annexe C, FR + EN | Ann. C | À FAIRE |
| T-202 | L | — | Tests supplémentaires des cas limites de `p2pinfer.memory` (valeurs de l'exemple §10.2, §3.5) | §10.2 | À FAIRE (après T-013) |
| T-203 | L | — | Fiches de décision ADR-0002.. pour chaque ligne du tableau §1.5 | §1.5 | À FAIRE |
| T-204 | L | ops | CI GitHub Actions `ops/` + `.github/workflows/tests.yml` : `pip install -e .[dev]` puis `pytest` | §17.4 | À FAIRE |
