# Plan des phases 0 à 6

État au 11 décembre 2026. Le premier jalon de terrain est de servir M1, un modèle instruct de 7 à 8 milliards de paramètres, sur deux machines d’un LAN privé. Le suivant consiste à exécuter M2, un modèle qui dépasse le budget de chacun des deux hôtes. Les critères numérotés de recette figurent au §16.5 de la [proposition v9](cahier-des-charges-v9.md). Les affectations et les statuts courants figurent dans [TASKS](TASKS.md).

## Phase 0 — Équivalence et mesures de référence

| Expérience | Acquis | Travail à terminer |
| --- | --- | --- |
| E1, latence mono-hôte | Le banc fonctionne sur le modèle CPU synthétique | Mesurer M1 à trois longueurs de contexte, publier médiane, p95 et dispersion sur au moins 30 répétitions par scénario |
| E2, équivalence de coupure | 3 649 536 logits identiques bit à bit pour Qwen2.5-7B BF16 sur une RTX 5090, coupure à la couche 14 | Rejoué sur deux workers M1 TCP (T-037), mêmes 16 positions Prefill et huit Decode. Étendre ensuite aux contextes de recette. [Rapport E2](../bench/results/e2_qwen_7b_rtx5090.json) |
| E4, frontière | Le protocole décrit les tenseurs et leurs dtypes | Relever sur M1 le volume du tenseur principal, des tenseurs annexes et des octets transmis, en Prefill et Decode |
| E9, choix du moteur | Les révisions et limites des alternatives sont documentées | Vérifier les six capacités du moteur (§9.2) et comparer les candidats retenus sur un banc identique. [Étude E9](e9-alternatives.md) |

**T-025.** Le banc dispose d’une capture de 1 024 positions de M1 et des sorties de partition KAT en F32 et BF16 sur RTX 5090. Sur une deuxième classe compatible, reproduire la capture M1 avec le corpus v8 épinglé, puis exécuter `py bench/kat_partition_cuda.py` pour la petite partition. Vérifier les provenances, comparer séparément chaque dtype à son homologue et publier le plancher et le seuil retenu avant qualification. Cette mesure peut avancer en parallèle de l’intégration LAN sur une seule classe. [Protocole M1](../bench/results/kat_qwen_7b_rtx5090.md) · [Capture de partition](../bench/results/kat_partition_rtx5090.json)

## Phase 1 — Pipeline LAN et bénéfice mémoire

| Ordre | Action | Preuve attendue |
| --- | --- | --- |
| 1 | T-030 implémentée. L’option `--pipeline` sert les requêtes HTTP avec deux workers CPU sur loopback, sur le modèle de développement | Tester les deux routes, le flux SSE, une erreur avant et après ouverture du flux, puis la libération du KV après déconnexion. [API locale](../client/api-locale.md) |
| 2 | Le plan T-031 et l’admission par bail T-036 fonctionnent sur le modèle de développement. T-037 intègre les partitions M1 BF16 vérifiées au worker loopback | Sur loopback, le refus aval, la perte de l’ACK et l’abandon du coordinateur rendent le budget disponible. E2 est reproduit sur le chemin M1 intégré, avec libération du KV après déconnexion. [Résultat M1](../bench/results/e2_worker_qwen_rtx5090.json). T-053 implémente le lancement M1 depuis un manifeste signé : publication et comparaison aux sources validées sur CPU ; génération CUDA du chemin signé encore à vérifier avant LAN. [Plan de lancement](../orchestrator/plan-de-lancement.md) |
| 3 | Déployer l’agent et le worker isolé sur deux machines du LAN. Authentifier les identités avant le premier envoi de contenu | Servir M1 sur les deux hôtes. Tester refus d’identité, quotas, effacement du KV et perte d’un pair. Publier TTFT, ITL p50/p95 et comparaison E3 au modèle de latence. Clore les critères 1 à 11 |
| 4 | Choisir M2 sur le profil S, M ou L selon les VRAM disponibles. Fixer la précision, le contexte et la politique d’offload | Pour E10, établir que chaque hôte seul dépasse son budget, exécuter le plan contigu à 4 096 tokens et relever les pics par hôte au chargement, au Prefill et au Decode. Clore le critère 12 |

Les étapes 1 et 2 peuvent avancer sur une seule machine. Les étapes 3 et 4 demandent deux hôtes physiques. Le calcul du plan T-028 est disponible pour un ordre d’hôtes donné. La démonstration M2 exige l’exécution de ce plan sur le matériel annoncé.

## Phases 2 à 6 — Dépendances et critères de passage

| Phase | Prérequis | Livrable et décision de passage |
| --- | --- | --- |
| 2 — Réseau privé distant | M1 opérationnel sur LAN, identités et crédits testés | Établir des routes directes et relayées entre deux NAT. Rejouer E3 avec RTT, pertes et upload bridés. Publier le chemin choisi, le débit utile et la latence sous charge avant de qualifier un profil régional |
| 3 — Placement et optimisations | Mesures de référence E1/E3 et qualité numérique qualifiée pour le profil testé | Comparer chaque option sur les mêmes entrées. Mesurer le coût de la tête (E5), la qualité et le gain de la compression (E6), puis tester chunked Prefill, batch et spéculation. Activer chaque option selon les gains et seuils du §9 |
| 4 — Reprise et crédits | Historique confirmé côté client ; journal local T-049 et rejeu M1 bit à bit validés sur RTX 5090 | Pour E7, perdre un étage à 1 000, 4 000 et 8 000 tokens, avec et sans miroir. Vérifier l’index de reprise, l’absence de doublon et le coût de duplication. Tester les reçus et contestations avant d’activer les crédits |
| 5 — Client et sécurité | API LAN testée, périmètres de confiance définis | Livrer le client desktop, tester consentement, arrêt local et mise à jour signée. Publier E8 pour les profils de confidentialité concernés. Avant exposition publique, satisfaire les conditions de sécurité et de validation du §17.3 |
| 6 — Fonctions avancées | Profil stable et référence mesurée pour chaque extension | Évaluer séparément la séparation Prefill/Decode, les architectures MoE/SSM et la spéculation en arbre. Pour chacune, documenter compatibilité, bénéfice mesuré, comportement en panne et retour arrière avant activation |

À chaque passage, joindre au verdict la révision du modèle et du moteur, le profil matériel et réseau, les commandes et les résultats. Un résultat sur loopback, sur LAN ou sous simulateur garde ce périmètre dans le rapport.
