# T-075 et T-076 · Prefill et Decode sur le moteur CPU de développement

Le producteur garde les entrées. La file locale `ChunkQueue` contient au plus
64 sessions par défaut et une seule opération par session. Un bloc envoyé
consomme un crédit jusqu'à sa fin, même annulé. Le reliquat de Prefill retourne
en queue. Le Decode attend au plus les blocs déjà partis et les Decode plus
anciens. Il est prioritaire à la prochaine restitution. Avec un seul crédit
et un flux continu de Decode, le Prefill peut attendre. Un coût estimé
incompatible est refusé avec `E_NO_CAPACITY`.

`MixedEngine.forward_batch` partage dans un même passage les projections
d'attention, le MLP et la tête. Chaque session a son masque causal, ses
positions RoPE et ses pages KV. L'ordre des lignes livrées suit l'entrée.
Une annulation moteur pendant le lot retire la ligne correspondante avant
livraison et efface les écritures KV. Une exception annule tout le lot.
Lors d'une annulation en vol, signaler la file et le moteur. Le producteur
reste responsable de la libération de la session.

## Vérification

Sur chaque PC Windows, exécuter `py -m bench.t075_mixed --report result.json`
avec l'environnement CPU du projet. Les rapports regroupent les deux sorties
sous les clés pc et ryzen. Il s'agit de deux calculs locaux, sans transfert
d'activations entre PC. Chaque série inclut 541 positions de Prefill et
16 pas de Decode arrivant après le départ du premier bloc. Mesures sur
un thread, modèle synthétique float32, contexte 640, graine 7.

[Passage initial](../bench/results/t075_mixed_windows.json) avec témoin
monolithique en Prefill. Le Ryzen a atteint 51,74 ms d'attente pour un bloc
de 512 et un crédit. La limite choisie avant essai est de 50 ms, soit
la moitié d'une cible de 100 ms. Le premier bloc n'avait aucune calibration.

[Passage avec calibration](../bench/results/t076_adaptive_windows.json).
Le témoin du Decode avance ici position par position. Chaque hôte utilise
le plus grand temps par position de ses premiers blocs de calibration,
majoré de 25 %. Le coût observé peut ensuite réduire la taille en cours de
traitement. Chaque pas Decode est budgété à 5 ms dans le sélecteur du banc.

| Machine | Estimation initiale | Bloc maximal retenu | Attente Decode maximale | Temps maximal du lot avec Prefill |
|---|---:|---:|---:|---:|
| Principal | 41 µs/position | 512 | 17,62 ms | 16,13 ms |
| Ryzen | 112 µs/position | 446 | 39,70 ms | 37,58 ms |

Les deux hôtes satisfont cette limite sur les six cas adaptatifs par hôte
(128, 256 ou 512 positions demandées et un ou deux crédits).
Les débits par session et délais individuels sont dans le rapport.
Le coût inclut le contrôle d'équivalence entre deux départs. La classe
`packed-v1` est distincte du batch unitaire. Les choix gloutons coïncident
et l'écart maximal des logits reste sous 0,000004 pour une tolérance
absolue fixée à 0,0001. Il n'y a pas d'égalité binaire générale.
Les pages sont rendues en fin de cas. Cette qualification locale ne couvre
ni un modèle CUDA ni l'intégration au protocole réseau du worker.
