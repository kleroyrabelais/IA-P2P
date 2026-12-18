# Plan des phases 0 à 6

État au 17 décembre 2026. Le [CDC v8, §16–17](cahier-des-charges-v8.md) fixe les critères. La v9 demeure une proposition. [TASKS](TASKS.md) porte les statuts. Les échéances dépendent du matériel et des preuves disponibles. Un prototype peut précéder sa phase sans autoriser son activation réseau.

## Ordre de travail

1. **Dès maintenant.** T-058, T-059 et T-060 alimentent T-072, T-074 et T-081. Les [six contrôles de T-061](e9-alternatives.md) passent sur M1 eager signé. Poursuivre sur la RTX avec T-062, sans autre charge de calcul pendant les chronométrages. Les sous-tâches M et L figurent en partie 7 de [TASKS](TASKS.md).
2. **Avant le LAN M1.** T-064 et T-065 sur chaque OS visé, T-066 puis T-067 sur les agents privés. Réutiliser le banc T-068 avec T-044 lors de la recette physique. Le Ryzen 8 Go permet de répéter les erreurs de lien, la fermeture et la purge sur le modèle CPU. Sa mémoire partagée ne constitue pas un budget CUDA.
3. **Deuxième GPU disponible.** Relever capacité utile et classe. En cas de classe distincte, commencer par T-025. Sur un couple compatible, exécuter T-039, T-044, T-043 et T-052 avec les mêmes poids signés. Choisir M2 par le §1.6 avant T-040. Deux accès Internet indépendants permettent de préparer T-047 séparément.
4. **Décider.** Une coupure divergente inexpliquée arrête le passage. Si E3 dépasse 20 % d’erreur, réviser le modèle et le vérifier sur une autre série. Si aucun profil régional ne permet 4 tokens/s sur M2, recentrer sur LAN, privé et batch. La phase 0 reste ouverte jusqu’à justification du moteur, de la latence, de la coupure et du bénéfice mémoire.

## Phase 0 — Équivalence et mesures de référence

| Expérience | Acquis | Travail à terminer |
| --- | --- | --- |
| E1 | Le [témoin CUDA](t052-kv.md) passe sous 5 % à trois longueurs sur 30 séries | T-034 reste ouverte. T-062 vérifie les logits et ressources avant adoption |
| E2, équivalence de coupure | 3 649 536 logits identiques bit à bit pour Qwen2.5-7B BF16 sur une RTX 5090, coupure à la couche 14 | Rejoué sur deux workers M1 TCP (T-037), mêmes 16 positions Prefill et huit Decode. Étendre ensuite aux contextes de recette. [Rapport E2](../bench/results/e2_qwen_7b_rtx5090.json) |
| E3 | [LAN CPU](e3-lan-cpu.md) disponible | T-039 et T-068, M1, RTT 0,4/10/30/60 ms × pertes 0/0,5 % × 20/100 Mbit/s. Exiger aussi ≤ 1 ms de surcoût par saut LAN |
| E4 et E5 | T-035 mesure 7 168 octets BF16 par position hors en-têtes. T-041 chiffre la tête et les options A à D | Rejouer si moteur, modèle ou format changent |
| E6 | T-058 → T-072 → T-042 | Fixer les seuils KL et perplexité avant contrôle indépendant. Mesurer le TTFT à 20 Mbit/s avec conversions. T-073 exige un résultat favorable |
| E7 | [Journal et reprise](journal-frontiere.md) locaux à 1 000, 4 000 et 8 000, profil expérimental pour 8 000 | T-043, bascule LAN M1 sans doublon et prévision à ±25 % |
| E8 | T-084 sur données autorisées | Courbes par profondeur et politique de placement avant T-087 |
| E10 | [Précontrôle](e10-memory.md) S/M/L | T-040, M2 réel à 4 096 et pics par hôte |
| E9, choix du moteur | T-061 valide les six capacités sur la partition M1 eager signée | Comparer les candidats sur le même banc. [Étude E9](e9-alternatives.md) |

**T-025.** Le banc dispose d’une capture de 1 024 positions de M1 et des sorties de partition KAT en F32 et BF16 sur RTX 5090. Sur une deuxième classe compatible, reproduire la capture M1 avec le corpus v8 épinglé, puis exécuter `py bench/kat_partition_cuda.py` pour la petite partition. Vérifier les provenances, comparer séparément chaque dtype à son homologue et publier le plancher et le seuil retenu avant qualification. Cette mesure peut avancer en parallèle de l’intégration LAN sur une seule classe. [Protocole M1](../bench/results/kat_qwen_7b_rtx5090.md) · [Capture de partition](../bench/results/kat_partition_rtx5090.json)

## Phase 1 — Pipeline LAN et bénéfice mémoire

| Ordre | Action | Preuve attendue |
| --- | --- | --- |
| 1 | T-030 implémentée. L’option `--pipeline` sert les requêtes HTTP avec deux workers CPU sur loopback, sur le modèle de développement | Tester les deux routes, le flux SSE, une erreur avant et après ouverture du flux, puis la libération du KV après déconnexion. [API locale](../client/api-locale.md) |
| 2 | Le plan T-031 et l’admission par bail T-036 fonctionnent sur le modèle de développement. T-037 intègre les partitions M1 BF16 vérifiées au worker loopback | Sur loopback, le refus aval, la perte de l’ACK et l’abandon du coordinateur rendent le budget disponible. E2 est reproduit sur le chemin M1 intégré, avec libération du KV après déconnexion. [Résultat M1](../bench/results/e2_worker_qwen_rtx5090.json). T-053 valide les partitions signées sur CPU et la [génération CUDA à deux étages](../bench/results/signed_qwen_cuda.json) sur une RTX 5090. [Plan de lancement](../orchestrator/plan-de-lancement.md) |
| 3 | Déployer l’agent et le worker isolé sur deux machines du LAN. Authentifier les identités avant le premier envoi de contenu | Servir M1 sur les deux hôtes. Tester refus d’identité, quotas, effacement du KV et perte d’un pair. Publier TTFT, ITL p50/p95 et comparaison E3 au modèle de latence. Clore les critères 1 à 11 |
| 4 | Choisir M2 sur le profil S, M ou L selon les VRAM disponibles. Fixer la précision, le contexte et la politique d’offload | Pour E10, établir que chaque hôte seul dépasse son budget, exécuter le plan contigu à 4 096 tokens et relever les pics par hôte au chargement, au Prefill et au Decode. Clore le critère 12 |

Les étapes 1 et 2 peuvent avancer sur une seule machine. Les étapes 3 et 4 demandent deux hôtes physiques. Le calcul du plan T-028 est disponible pour un ordre d’hôtes donné. La démonstration M2 exige l’exécution de ce plan sur le matériel annoncé.

## Phases 2 à 6 — Dépendances et critères de passage

| Phase | Prérequis | Livrable et décision de passage |
| --- | --- | --- |
| 2 — Réseau privé distant | M1 opérationnel sur LAN, identités et crédits testés | Établir des routes directes et relayées entre deux NAT. Rejouer E3 avec RTT, pertes et upload bridés. Publier le chemin choisi, le débit utile et la latence sous charge avant de qualifier un profil régional |
| 3 — Placement et optimisations | Mesures de référence E1/E3 et qualité numérique qualifiée pour le profil testé | Comparer chaque option sur les mêmes entrées. Réutiliser le coût de tête (E5), la qualité et le gain de la compression (E6), puis tester chunked Prefill, batch et spéculation. Activer chaque option selon les gains et seuils du §9 |
| 4 — Reprise et crédits | Historique confirmé côté client ; journal local T-049 et rejeu M1 bit à bit validés sur RTX 5090 | Pour E7, perdre un étage à 1 000, 4 000 et 8 000 tokens, avec et sans miroir. Vérifier l’index de reprise, l’absence de doublon et le coût de duplication. Tester les reçus et contestations avant d’activer les crédits |
| 5 — Client et sécurité | API LAN testée, périmètres de confiance définis | Livrer le client desktop, tester consentement, arrêt local et mise à jour signée. Publier E8 pour les profils de confidentialité concernés. Avant exposition publique, satisfaire les conditions de sécurité et de validation du §17.3 |
| 6 — Fonctions avancées | Profil stable et référence mesurée pour chaque extension | Évaluer séparément la séparation Prefill/Decode, les architectures MoE/SSM et la spéculation en arbre. Pour chacune, documenter compatibilité, bénéfice mesuré, comportement en panne et retour arrière avant activation |

À chaque passage, joindre au verdict la révision du modèle et du moteur, le profil matériel et réseau, les commandes et les résultats. Un résultat sur loopback, sur LAN ou sous simulateur garde ce périmètre dans le rapport.

## Dépendances et preuves à réunir

### Dossier MVP T-063

Un verdict par ligne du §16.5, sur une configuration reproductible. Une preuve absente reste non évaluée.

| Critère | Travaux et preuve à joindre |
| --- | --- |
| 1 | T-038 et T-069, lien direct authentifié, refus d’identité avant contenu. |
| 2 | T-053, révision, partitions, tokenizer, gabarit et classe sur chaque hôte. |
| 3 | T-037, T-025 et T-062, comparaison au monolithe sur le profil annoncé. |
| 4 | T-010, T-022, T-033 et T-045, vecteurs négatifs, contrôles avant allocation et contre-pression. |
| 5 | T-028, T-031, T-036 et T-067, admission et restitution des budgets après rupture ou refus. |
| 6 | T-046 et T-065, quotas matériels, trafic et température. T-054 et T-056 décrivent le même essai Ubuntu, rattacher une seule campagne aux deux. T-055 exige un hôte Rust compatible. |
| 7 | T-039, T-041, T-048 et T-068, TTFT, ITL p50/p95, débit, trafic, mémoire, file, tête, démarrage et coût par saut. |
| 8 | T-043, couper un worker réel, conserver l’historique client et vérifier l’index après reprise ou erreur contrôlée. |
| 9 | T-053 et T-066, refus de signature, empreinte, morceau ou gabarit altéré. |
| 10 | T-064, restrictions réseau et fichiers, purge KV entre sessions. |
| 11 | T-030 et T-044, écoute locale, SSE, erreur et déconnexion sur les deux routes HTTP. |
| 12 | T-040, modèle, qualité, coupure, déficit mono-hôte et pics chargement/Prefill/Decode. |

### Ordre d’intégration après le LAN

| Phase | Dépendances | Décision |
| --- | --- | --- |
| 2 | T-069 → T-070 → T-047. T-071 réutilise T-068 sous saturation. | Prouver révocation, chemin direct et relais entre NAT, RTT en charge et débit utile. Sans preuve, rester sur LAN. |
| 3 | T-059 + T-048 + T-067 → T-074. Comparer placement collant et migration sur profils chaud/froid. | Rééquilibrer à un point de synchronisation pour un gain strictement supérieur à 15 % et amorti. |
| 3 | T-075 avant T-076. T-077 après confinement et identité. T-073 après E6. T-078 réutilise E5. T-079 exige troncature KV et validation de la distribution. | Une option à la fois sur les mêmes entrées. Revenir au mode natif si la qualité ou la latence échoue. Atteindre les SLO LAN et d’un profil régional ou les réviser sur preuve. |
| 4 | T-080 + T-060 + T-043 → T-081. T-082 → T-083 en parallèle. | Simuler pertes, retards, doublons et départs. Vérifier budget, cohérence du KV et confirmation unique. Garder les crédits désactivés sans recette des litiges. |
| 5 | T-044 → T-050. T-051, T-064, T-085 et T-086 couvrent consentement, arrêt, confinement, mise à jour et diagnostic. | Tester une installation complète et la révocation. Aucun défaut critique ouvert à la recette. |
| 5 | T-084 + T-051 + audit externe → T-087. | Avant tout réseau public, rapport d’inversion publié, audit, AIPD et validation juridique. Décision distincte du pilote privé. |
| 6 | T-052 après E1 et LAN M1. T-088 et T-089 après T-061, T-090 après T-077, T-091 après T-079, T-092 après analyse de confiance. | Chaque extension reste indépendante. Exiger témoin compatible, bénéfice mesuré, cas d’échec et retour au comportement antérieur. |

### Après la recette — Proposition de cycle de vie privé

Ces opérations prolongent les sept phases du CDC. Elles peuvent commencer avant les extensions facultatives de phase 6.

- **Pilote T-093.** Après recette privée et T-086, fixer les objectifs et seuils d’arrêt, déployer sur un lot volontaire, simuler une régression, restaurer la dernière version autorisée et comparer les indicateurs.
- **Maintenance.** Pour chaque changement de moteur, modèle ou protocole, identifier les preuves invalidées, rejouer les vecteurs concernés et les expériences appariées, puis soumettre le nouveau profil au même pilote.
- **Retrait T-094.** Tester d’abord sur le pilote. Drainer les sessions, retirer les capacités annoncées, révoquer les accès et contrôler la purge des caches suivant T-051. Consigner les risques résiduels et les exceptions sans contenu utilisateur.
