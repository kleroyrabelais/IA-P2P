# T-090 et T-361 — Coût et fidélité du KV sur CPU

**Conserver FP32 par défaut.** Sur 480 positions, le recalcul et la restauration FP32 reproduisent les logits de la session résidente. Q8 économise 68,75 % de la copie mais change 6 choix top-1. Q4 économise 81,25 % et change 96 choix. Aucun format avec perte n’est activé dans le moteur.

## Mesures locales

Médianes en ms. La reprise inclut la réservation et la restauration ou le Prefill de recalcul. Le cycle ajoute sauvegarde, libération et effacement, hors Prefill initial et huit pas de Decode communs. La MAE mesure l’écart absolu moyen des logits face à la session résidente.

| Préfixe | Mode | Copie RAM (octets) | Reprise | Cycle | MAE | Accord top-1 |
|---:|---|---:|---:|---:|---:|---:|
| 32 | Recalcul | 0 | 1,734 | 1,741 | 0 | 240/240 |
| 32 | FP32 | 61 440 | 0,115 | 0,259 | 0 | 240/240 |
| 32 | Q8 | 19 200 | 0,155 | 0,480 | 0,00563 | 237/240 |
| 32 | Q4 | 11 520 | 0,294 | 0,633 | 0,10303 | 186/240 |
| 120 | Recalcul | 0 | 3,746 | 3,755 | 0 | 240/240 |
| 120 | FP32 | 196 608 | 0,231 | 0,505 | 0 | 240/240 |
| 120 | Q8 | 61 440 | 0,314 | 0,943 | 0,00550 | 237/240 |
| 120 | Q4 | 36 864 | 0,582 | 1,283 | 0,10576 | 198/240 |

Pour les six restaurations, le p95 de reprise reste inférieur au p05 du recalcul selon le critère de [T-360](paliers-kv.md). Le Decode résident prend 9,316 et 9,677 ms pour huit pas. Voir les [agrégats et percentiles](../bench/results/t090_kv_dev_cpu.json).

## Protocole et limites

Lancer `$env:PYTHONPATH='src'` puis `py -m bench.t090_kv_dev`. TorchReferenceEngine, ModelConfig par défaut, poids aléatoires de graine 90, un fil CPU, budget moteur de 196 608 octets. Trois échauffements puis 30 séquences synthétiques de T-360 par longueur, ordre mélangé, huit entrées suivantes imposées identiques. Les copies comprennent toute la réservation de 40 ou 128 positions et les échelles FP32 par groupe de 16 valeurs K ou V. Quantification symétrique sur ±127 ou ±7, deux codes Q4 par octet. Les tailles excluent les objets Python, le KV actif et les allocations temporaires. La décompression rétablit du FP32 avant Decode.

Ce test mesure la fidélité numérique sur modèle dev, sans évaluer la qualité linguistique ni la génération libre. Les mesures VRAM et NVMe de T-360 restent historiques, sur un autre matériel et avant les nouveaux effacements. Aucune extrapolation à M1.

## T-361 — Effacement observé

19 tests dédiés passent avec `py -m pytest -q tests/test_t361_kv_dev.py tests/test_t361_tiers.py`. Les contrôles gardent des alias sur les pages moteur, snapshots, échelles et tampons de conversion pour lire les octets après libération, rejet de valeur non finie ou échec de restauration. Le double CPU T-360 vérifie la remise à zéro avant réemploi, la sauvegarde interrompue, les étiquettes manquantes, la lecture tronquée, l’altération, la fermeture sur erreur d’écriture et les références de contrôle. Les 30 tests existants de T-360 passent avec `torch.cuda.synchronize` remplacé en mémoire par une fonction vide pour les appels inconditionnels du double CPU.

La vérification porte sur les buffers accessibles et les exceptions traitables. Elle ne garantit pas l’effacement des copies internes de PyTorch ou OpenSSL, de la pagination, des cellules physiques du disque ou après arrêt brutal.
