# T-088 · MoE synthétique sur CPU — T-356 et T-357

CDC v8 §17.1, phase 6. Reproduction depuis la racine avec Torch déjà installé.

```
py -m pytest -q tests/test_t088_moe.py
py -m bench.t088_moe
```

[Rapport agrégé du banc](../bench/results/t088_moe_cpu.json). Un fil CPU, FP32, poids de graine 88.
Chaque taille utilise 10 passages de chauffe puis 100 paires en ordre alterné, mêmes entrées
gaussiennes dans chaque paire (graine 356 + taille). Les temps en µs indiquent médiane / p95
(95e observation triée sur 100 pour le p95). Les vérifications croisées et pannes sont hors chrono.

| Lignes | Oracle complet | Partitionné complet | Routage oracle | Routage partitionné | Charges identiques E0 à E3 |
|---:|---:|---:|---:|---:|---|
| 1 | 100,2 / 120,4 | 103,7 / 121,2 | 19,6 / 25,7 | 39,5 / 49,5 | 48, 53, 46, 53 |
| 128 | 200 / 239,4 | 218,7 / 267,4 | 35,35 / 46,6 | 65,9 / 87,7 | 6464, 6434, 6331, 6371 |

Le témoin trie les scores de façon stable, construit un masque puis évalue les quatre MLP
32→64→32 avec SiLU. La variante copie les poids dans deux partitions d’experts (0,2) et (1,3).
Deux argmax successifs privilégient le plus petit indice à égalité. Le routeur garde localement
les indices et poids softmax, groupe les lignes et envoie uniquement les lignes sélectionnées.
Ces préparations sont incluses dans le routage. Le retour des résultats, la somme pondérée,
le résidu et la projection à 48 logits entrent dans le temps complet. Les contrôles et compteurs
sont inclus dans le total. À ces tailles le coût du routage absorbe le gain du calcul clairsemé.

Sur 12 900 lignes et 25 800 affectations, aucun écart d’ordre, de poids, de charge ou de top-1.
Écart absolu maximal des logits nul (seuil 1e-6). Les tests comptent aussi les lignes reçues
par chaque MLP et vérifient un second placement.

## Panne et retour arrière

200/200 indisponibilités injectées sur un expert sélectionné ont déclenché E_PEER_LOST
avant exécution des MLP, sans sortie partielle ni substitution. Après restauration, les 200
rejeux complets ont reproduit les logits partitionnés à l’identique. Un expert inutilisé peut
être absent. En cas d’écart, arrêter le chemin partitionné et relancer explicitement le lot sur
l’oracle complet si tous les poids sont disponibles. Sinon propager l’erreur.

Expérience locale séquentielle, 1 à 4096 lignes par appel, sans transport, concurrence, panne
en vol ni sélection réelle de réplique. Les deux modèles résident en mémoire. Aucun gain mémoire
distribué démontré. Ce bloc sans attention, tokenizer ou KV ne qualifie ni un modèle entraîné,
ni les six capacités EngineAdapter de T-061, ni un déploiement LAN ou GPU.
