# Tableau des tâches

Statuts : `À FAIRE` · `EN COURS (IA)` · `FAIT` · `BLOQUÉ (raison)`.
Niveaux : **H** = Fable 5.2 → Gemini 4 Neon → GPT 6.2 Astra → Opus 5.5 · **M** = Opus 5.5 → GPT 6.2 Sol → Gemini 4 Argon · **L** = GPT 6.1 Terra → Gemini 4 Hydrogen → Sonnet 5.5 → local. Voir `AGENTS.md` §3.
Lots de travail (WP) : CDC Annexe E.2.

## Partie 1 — Fondations Phase 0 / début Phase 1 (cœur Python)

| ID | Niv. | WP | Tâche | Réf. CDC | Statut |
| --- | --- | --- | --- | --- | --- |
| T-001 | H | — | Squelette du dépôt, règles multi-IA, tableau des tâches | Ann. E.1 | FAIT (Claude) |
| T-010 | H | WP3 | Trame d'activation binaire + HELLO/CREDIT, bornes avant allocation, codes d'erreur | §7.5, §7.6, Ann. B | FAIT (Claude) |
| T-011 | H | WP2 | Générateur d'aléa à compteur (Philox) + échantillonneur option A | §9.6, §2.6 | FAIT (Claude) |
| T-012 | H | WP1 | JSON Schema du manifeste, validateur, racine Merkle, signature Ed25519 | §6.3, §6.6, Ann. A | FAIT (Claude) |
| T-013 | H | WP5 | Calcul mémoire / KV, règle M2, admission atomique par bail | §1.6, §10.1, §10.2, §20.2 | FAIT (Claude) |
| T-014 | H | WP2 | Moteur de référence PyTorch : petit Transformer contrôlé, partitions, KV par partition, `kv_truncate` | §9.1, §9.2 | FAIT (Claude) |
| T-015 | H | WP2 | Test de coupure E2 (monolithique vs partitions, bit à bit) | §9.7, §17.2 | FAIT (Claude) |
| T-016 | H | WP3 | Pipeline 2 processus sur localhost (trames + handshake), option A | §16.5 | FAIT (Claude) |
| T-017 | H | WP5 | Machine à états de session + invariants | §8.7 | FAIT (Claude) |

## Partie 2 — Ouvertes aux autres IA

| ID | Niv. | WP | Tâche | Réf. CDC | Statut |
| --- | --- | --- | --- | --- | --- |
| T-100 | M | WP5 | Schéma OpenAPI 3.1 du plan de contrôle (`schemas/control-plane.openapi.yaml`) : création de session → plan estimé, lecture, annulation, annonces de capacités, reçus, catalogue, santé | §8.8 | FAIT (ChatGPT) — openapi-spec-validator (dev) vérifie la conformité OpenAPI 3.1. |
| T-101 | M | WP0 | Script `bench/e1_itl_baseline.py` : 30 exécutions, 3 longueurs de contexte, médiane / p95 / IQR sur le moteur de référence (après T-014) | §16.1, §17.2 E1 | FAIT (ChatGPT) — Extra weights (safetensors) pour les poids externes. Validation CPU synthétique, 30 séries par contexte. M1 réel à mesurer. |
| T-102 | M | WP8 | API locale minimale compatible OpenAI (`/v1/models`, `/v1/chat/completions` + SSE) sur 127.0.0.1, clé locale, **refus explicite** des paramètres non supportés | §14.2, §9.6 | FAIT (ChatGPT) — Nouvelle entrée py -m p2pinfer.local_api, option A et modèle de développement UTF-8. Tests HTTP sur loopback. |
| T-103 | M | WP4 | Agent hôte Rust (`agent/`) : squelette cargo, inventaire CPU/RAM/GPU (NVML optionnel), sortie JSON | §5.1 | FAIT (ChatGPT) — Cargo verrouille sysinfo (CPU/RAM), serde_json (sortie) et nvml-wrapper (GPU). Tests Linux avec et sans NVML. |
| T-104 | M | WP1 | CLI `partitioner` : à partir d'un `config.json` HF + safetensors, produire les partitions `[start,end)` et un manifeste conforme à T-012 | §6.2 | FAIT (ChatGPT) — Commande partitioner, extra weights réutilisé. Tests de signature, de Merkle et de restitution exacte sur deux shards. |
| T-105 | M | WP3 | Fuzzing du parseur de trames (hypothesis ou atheris) : aucune exception hors `ProtocolError` | §12.3 | FAIT (ChatGPT) — Hypothesis (dev) génère des octets et des variantes bornées des vecteurs existants. |
| T-106 | M | WP0 | Fiche E9 : tableau Petals, exo, distributed-llama, prima.cpp, llama.cpp RPC (commit, licence, maintenance, limites) dans `docs/e9-alternatives.md` | §17.2 E9 | FAIT (ChatGPT) |
| T-200 | L | — | `README.en.md` : traduction anglaise du README | §14.4 | FAIT (Qwen local) |
| T-201 | L | — | Glossaire `docs/glossaire.md` à partir de l'Annexe C, FR + EN | Ann. C | FAIT (Qwen local) |
| T-202 | L | — | Tests supplémentaires des cas limites de `p2pinfer.memory` (valeurs de l'exemple §10.2, §3.5) | §10.2 | FAIT (Qwen local) |
| T-203 | L | — | Fiches de décision ADR-0002.. pour chaque ligne du tableau §1.5 | §1.5 | FAIT (Qwen local) |
| T-204 | L | ops | CI GitHub Actions `ops/` + `.github/workflows/tests.yml` : `pip install -e .[dev]` puis `pytest` | §17.4 | FAIT (Qwen local) |

## Partie 3 — Suites issues de la relecture de la Partie 1 (Claude)

| ID | Niv. | WP | Tâche | Réf. CDC | Statut |
| --- | --- | --- | --- | --- | --- |
| T-020 | H | WP3 | Message d'ouverture de session dédié (aujourd'hui les paramètres passent en tenseurs annexes du 1er PREFILL) + code `E_PEER_LOST` récupérable | §7.6, §8.8 | FAIT (Claude) |
| T-021 | H | WP1 | Handshake fondé sur un vrai manifeste signé (T-012) au lieu de l'empreinte de dev | §6.3, §7.6 | FAIT (Claude) |
| T-022 | H | WP3 | Plafond de taille par session (§7.5) et contrôle des dtypes négociés au décodage | §7.5 | FAIT (Claude) |
| T-023 | H | WP2 | Classe numérique : valider le déterminisme du sampler entre plateformes (numpy exp) ; KAT signé | §5.7, §9.7 | FAIT (Claude) |
| T-024 | H | WP0 | Expérience E2 sur M1 réel (7–8B, safetensors) sur le GPU CUDA | §17.2 E2 | FAIT (ChatGPT) — Qwen2.5-7B BF16 sur RTX 5090, coupure 14/28. Extra e2 avec Transformers épinglé pour le forward Qwen2 contrôlé. |
| T-205 | L | — | Supprimer les `__pycache__` suivis éventuels, vérifier `.gitattributes` (LF) sur tout le dépôt | — | FAIT (Qwen local) |
| T-025 | H | WP2 | Tolérances du KAT : remplacer les valeurs provisoires (f32 1e-4, bf16 0,0625) par plancher de bruit × 2 mesuré ; séparer les nœuds « bit à bit » des nœuds « dans la tolérance » | §16.3 | BLOQUÉ (seconde classe de GPU requise) — Capture BF16 M1 sur 1 024 positions disponible. Filtre require_bitwise ajouté à qualification_state, is_admissible et demonstrated_class, avec tests. Partition KAT F32 et BF16 mesurée deux fois sur RTX 5090, sorties identiques par dtype. [Capture](../bench/results/kat_partition_rtx5090.json) reproductible avec `py bench/kat_partition_cuda.py`. Comparaison des sorties disponible avec `py bench/kat_partition_cuda.py --compare bench/results/kat_partition_rtx5090.json seconde.json`. Reprise ouverte à tout contributeur disposant d’une seconde classe de GPU. |
| T-026 | M | WP3 | Envoyer SESSION_OPEN et le 1er PREFILL sans attendre l'ACK (gain d'un aller-retour sur le TTFT), avec annulation propre en cas de refus et reprise sur le même lien | §3.2 TTFT | FAIT (GPT 6.2 Sol) |
| T-206 | L | — | Documenter dans `docs/protocole.md` la disposition binaire des trames (lire `protocol.py` + `conformance/frames/index.json`) | §16.4 | FAIT (Qwen local) |

## Partie 4 — Révision du cahier des charges

| ID | Niv. | WP | Tâche | Réf. CDC | Statut |
| --- | --- | --- | --- | --- | --- |
| T-027 | H | WP0 | Relire la v8 et rédiger la proposition complète de v9 dans docs | §1.6, §3.2, §16–20 | FAIT (ChatGPT) — [Proposition v9 complète](cahier-des-charges-v9.md), 21 chapitres et 5 annexes. Preuves du profil 0, recette LAN M1 et bénéfice mémoire M2 distingués. |

## Partie 5 — Suites de la proposition v9

| ID | Niv. | WP | Tâche | Réf. CDC | Statut |
| --- | --- | --- | --- | --- | --- |
| T-028 | M | WP5 | Plan de coupure contiguë `[start, end)` vérifié hôte par hôte (budget local, quota, engagements, frais fixes, copie de poids liés) et verdict M2 v9 : la somme des VRAM n'est qu'un premier filtre | v9 §1.6, §10.1 | FAIT (Opus 5.5) — API partagée : `host_budget`, `contiguous_plan` et `m2_plan_verdict` ajoutés à `p2pinfer.memory` ; `m2_is_valid` inchangé (premier filtre). Plan exact pour l'ordre de chaîne donné, vérifié contre une recherche exhaustive. Ordre des hôtes et coût de placement : §8.2 |
| T-029 | M | WP0 | Planifier les phases 0 à 6 et actualiser les README avec la v9 et les preuves de progression | v9 §16–19 | FAIT (ChatGPT) — [Plan des phases](plan-des-phases.md) et avancement dans les README français et anglais. |
| T-030 | H | WP8/WP3 | Brancher l’API de chat au pipeline loopback à deux workers, vérifier JSON/SSE, erreurs et annulation | v9 §14.2, plan phase 1 étape 1 | FAIT (ChatGPT) — Option HTTP `--pipeline`, API partagée `PipelineClient.iter_tokens` avec fermeture annulable. Tests HTTP JSON/SSE, erreurs avant/après en-têtes, déconnexion et réutilisation de la session sur les deux workers. |
| T-031 | M | WP5 | CLI de plan de lancement : manifeste vérifié + budgets par hôte (format libre ou inventaire de l'agent) → `contiguous_plan` / `m2_plan_verdict` → plan JSON `[start, end)` aligné sur les partitions ; option `--launch` sur loopback (modèle de dev) | v9 §1.6, §10.1, plan phase 1 étape 2 | FAIT (Opus 5.5) — Commande `launch-plan` (`py -m p2pinfer.launch_plan`), doc [orchestrator/plan-de-lancement.md](../orchestrator/plan-de-lancement.md). API partagée : nouveau module `p2pinfer.launch_plan`, point d'entrée dans `pyproject.toml`, aucune modification de `memory`. Embedding et tête solidaires des couches extrêmes (règle du worker), seule la dépendance tête → embedding est imputée, KV non attribuable refusé. `--launch` loopback limité au modèle de dev, identique au monolithe sur 2 et 3 étages ; aucun worker lancé si le plan ou le verdict M2 échoue. Contre-exemple 7+7 / 7,5+2,5 Gio testé. |
| T-032 | H | WP2/WP3 | Option A sur le pipeline : vérifier le compteur, la graine, le masque et la cohérence de l’historique des pénalités avant le forward sur chaque partition | §2.6, §9.6 | FAIT (ChatGPT) — Contrôles dans le worker, six scénarios de refus sur deux processus. |
| T-033 | H | WP3 | Vérifier les réponses de Decode et Prefill contre l’opération attendue au relais et au client, avant confirmation du token. Tester les désaccords de phase, séquence et tenseurs | §7.5, §8.7 | FAIT (ChatGPT) — Relais et client utilisent decode_token_reply. Contrôle du nombre d’étages avant confirmation ; sept scénarios vérifient le préfixe conservé. |
| T-034 | M | WP0 | E1 sur M1 réel : trois contextes, 30 séries, médiane, p95 et dispersion avec versions et empreintes | §16.1, E1 | EN COURS (Opus 5.5) — mesuré sur RTX 5090 (`bench/results/e1_qwen_7b_rtx5090.json`), verdict **échoué** : ITL médiane 25,1/25,1/25,1 ms (p95 34,1/35,2/33,8) à 128/512/2048, IQR/médiane 17,7/17,7/16,3 % ≥ 5 % ; TTFT local 26/48/219 ms ; séquences déterministes. ITL indépendante du contexte : coût CPU par token (HF eager + échantillonneur CPU, WDDM) et pics à 40-76 ms. Résultat réel, pas un défaut du banc ; stabiliser exige une décision moteur (graphes CUDA/cache statique, glouton sur GPU) |
| T-035 | M | WP0 | E4 : mesurer par position les octets du tenseur principal, des annexes et de la trame sur M1 en Prefill et Decode | §2.7, E4 | FAIT (Opus 5.5) — RTX 5090, coupes 7/14/21, trames réelles sur TCP loopback : principal RESIDUAL BF16 = 7168 o/position = d × b (3584 × 2) en Prefill (n = 1…4096) et Decode, annexes 0 o sur les frontières, descripteurs 114 o/trame ; Decode 7282 o/frontière, Prefill 4096 29,36 Mo/frontière (IP estimé 30,16 Mo) ; 4682 positions refusées E_LIMIT (chunks) ; verdict réussi. `bench/results/e4_qwen_7b_rtx5090.json` |
| T-036 | H | WP5 | Relier le plan T-031 aux baux par hôte ; prouver la restitution du budget après refus aval, perte de l’ACK ou abandon du coordinateur | §20.2 | FAIT (ChatGPT) — API StageWorker : contexte et concurrence du plan, baux partagés entre les liens de l’étage, confirmation à l’ACK et récupération du KV. Recette sur modèle de développement loopback. |
| T-037 | H | WP2 | Intégrer le chargement des partitions M1 vérifiées au worker ; reproduire E2 sur les mêmes poids, formes et dtype que T-024 | §6.2, §9.7 | FAIT (ChatGPT) — API partagée : backend `qwen_m1` et option worker `--qwen-m1`, profil local épinglé T-024, cache KV réservé et effacé. 3 649 536 logits bit à bit et tokens greedy identiques sur deux workers TCP RTX 5090 ; libération vérifiée après déconnexion. [Résultat](../bench/results/e2_worker_qwen_rtx5090.json), [périmètre et confiance](adr/0014-profil-m1-local-epingle.md). |
| T-038 | H | WP6 | Authentifier la route entre deux agents LAN avant envoi du prompt ; tester identité révoquée et refus d’un pair hors profil | §12.2, §12.4 | À FAIRE — Banc de deux hôtes requis pour recette |
| T-039 | M | WP0 | E3 LAN : mesurer TTFT, ITL et octets par saut, comparer aux prédictions à configuration identique | §3.2, E3 | À FAIRE — Après T-037 et T-038 |
| T-040 | H | WP0 | E10 : exécuter M2 à 4 096 tokens sur S/M/L, publier pics par hôte et preuve d’impossibilité mono-hôte au même profil | §16.5, E10 | À FAIRE — Après T-036 à T-038 et banc S/M/L |
| T-041 | M | WP0 | E5 : chiffrer temps de tête et octets du retour pour les options A à D à poids et matériel identiques | §3.5, E5 | FAIT (Opus 5.5) — `bench/results/e5_qwen_7b_rtx5090.json`, verdict réussi. Tête GPU 1,46 ms (estimé 1,41, ×1,04, confirmé ; 772 Go/s) ; CPU BF16 19,1 ms (×0,81) et FP32 50,4 ms (×1,07) confirmés ; Q8 non évalué. Nœud : A glouton 1,50 ms, A échantillonné 18,3 ms (tirage CPU float64), B 1,84 ms, C 1,59 ms ; D client GPU 1,53 ms. Retour utile A 4 o, B 384 o, C 304 128 o, D 7 168 o. A/B/C glouton = argmax ; option A par défaut confirmée. Tête 5 positions / 1 = ×1,01. IQR/médiane 5,5–39 % (appels sub-ms, IC95 serrés ; critère de stabilité non exigé par E5). |
| T-042 | M | WP0 | E6 : mesurer le gain de TTFT et la qualité du Prefill compressé sur le profil à 20 Mbit/s | §9.8, E6 | À FAIRE — Après calibration de qualité et codec candidat |
| T-043 | H | WP7 | E7 : reprendre depuis le journal sur remplaçant chaud ou froid, mesurer transfert et rejeu, vérifier le prochain index confirmé | §10.5, §11.3 | À FAIRE — Après pipeline M1 et journal de frontière |
| T-044 | M | WP8 | Étendre la recette HTTP de T-030 au M1 du LAN ; vérifier authentification, annulation et libération des deux étages | §14.2, §16.5 | À FAIRE — Après T-037 et T-038 |
| T-045 | H | WP3 | Borner la file de travail du lien et arrêter proprement un étage déconnecté pendant un forward ou une attente de crédit ; libérer les sessions après arrêt du calcul | §7.5, §11.3 | FAIT (ChatGPT) — File bornée, réveil sur perte du lien et libération du KV après arrêt des fils. Tests de saturation et de fermeture pendant une réservation. |
| T-046 | M | WP4 | Recette des quotas CPU, RAM et VRAM et de l’arrêt local sur l’agent ; publier les résultats par OS | §5.5, §16.5 | EN COURS (Opus 5.5) |
| T-047 | H | WP6 | Établir des chemins directs et relayés entre deux NAT et mesurer le débit sous charge | Phase 2, §7 | À FAIRE — après T-038 et accès aux deux réseaux |
| T-048 | M | WP5 | Valider les estimations de mise en service sur cache froid, disque et appareil, avec tailles et débits enregistrés | §6.5 | EN COURS (Opus 5.5) |
| T-049 | H | WP7 | Construire le journal de frontière borné par session et son rejeu sur une partition M1, avec effacement à la fermeture | Phase 4, §10.5 | FAIT (ChatGPT) — API partagée `BoundaryJournal` et identités de rejeu des moteurs. Tampon borné, préfixe confirmé, refus des remplaçants incompatibles et effacement. Rejeu M1 `[14,28)` sur RTX 5090 : 3 649 536 logits identiques, suffixe non confirmé exclu, continuation identique. [Recette](../bench/results/journal_qwen_rtx5090.json), [contrat et limites](journal-frontiere.md). La reprise réseau automatique relève de T-043. |
| T-050 | M | WP8 | Client desktop du réseau privé : afficher le plan, les pairs autorisés et l’état de génération, tester l’arrêt local | Phase 5, §14 | À FAIRE — après recette API LAN T-044 |
| T-051 | M | WP9 | Publier la matrice des permissions, durées de conservation et résultats d’isolation sur les OS pris en charge | §12, §16.2 | À FAIRE — après intégration du worker isolé |
| T-052 | H | WP7 | Évaluer la séparation Prefill/Decode sur M1 avec transfert KV ; comparer TTFT, ITL et mémoire à la référence à profil identique | Phase 6, §17 | À FAIRE — après E1 et recette LAN M1 |
| T-053 | H | WP1/WP2 | Étendre les manifestes signés et le partitionneur au profil Qwen M1 ; lancer ses partitions depuis le plan vérifié sans dépendre de la liste de poids épinglée T-037 | Phase 1, §6.2–6.4 | EN COURS (ChatGPT) — API partagée : partitionneur Qwen, validation signée, chargement des fichiers de partitions et lancement depuis le plan ; tests de refus et recette CUDA. |
