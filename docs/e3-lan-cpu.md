# T-039 — Coût du deuxième étage sur le réseau local

## Essai CPU de développement

Le premier PC est relié en Ethernet et le Ryzen 3 5400U en Wi-Fi. Le worker du Ryzen est limité à 50 % du CPU et à 2 Gio. Le script de T-038 prépare un environnement PyTorch CPU sur chaque PC. Les versions doivent correspondre. Lancer les deux commandes dans des consoles distinctes, depuis la racine du dépôt, après avoir suivi [la préparation et les consignes d’appairage](adr/0017-route-privee.md).

Sur le Ryzen, lancer `.\scripts\test-lan.cmd ryzen IP_DU_PRINCIPAL`. Sur le PC principal, remplacer la commande proposée par le portable par les commandes suivantes.

```powershell
$env:PYTHONPATH="src;."
.\.venv\lan-cpu\Scripts\python.exe -m bench.e3_lan_cpu IP_DU_RYZEN --report resultat.json
```

Comparer les huit groupes sur les deux écrans avant validation. Un seul appairage couvre les six passes. Trois configurations sont exécutées dans un ordre alterné à chaque passe, avec les mêmes poids, les mêmes 32 positions synthétiques et un échantillonnage glouton. Le témoin complet tourne sur le principal. Le deuxième témoin répartit les couches entre deux workers sur le principal. Le troisième conserve les trois premières couches sur le principal et exécute les trois suivantes sur le Ryzen, avec deux agents et le canal Noise. Les différences incluent le coût des agents, du lien, des quotas et du changement de processeur.

Une chauffe de 8 sorties et une calibration de 24 précèdent quatre séries de 64. La prévision d’ITL additionne les médianes de calcul par étage et de surcoût par saut de la calibration, hors Prefill. Le rapport donne les médianes des quatre séries pour chaque métrique. Le débit utilise la durée cumulée des 63 intervalles par série. Il peut donc différer de l’inverse de l’ITL médiane. Les octets par saut comptent les trames applicatives d’activation, hors enveloppes de transport. Les délais de lancement, de connexion et d’appairage sont exclus du TTFT.

Le [premier essai](../bench/results/e3_lan_cpu_windows.json) utilise les agents de 607e9ea sans réglage TCP_NODELAY explicite. Les workers locaux l’utilisent déjà. Les 256 sorties mesurées de chaque configuration concordent. Les trames d’activation représentent 7 544 octets côté client et 31 616 octets entre étages par série LAN.

Ce témoin CPU ne valide ni le profil M1 ni les conditions de RTT, pertes et débit contrôlés de la recette E3.

## Résultats du 14 décembre 2026

Le [deuxième essai](../bench/results/e3_lan_cpu_windows_nodelay.json) utilise la révision 0e14d8f sur les deux PC. Le réglage TCP_NODELAY est actif sur les sockets TCP des agents. Les mêmes 256 sorties mesurées concordent avec le témoin. Les deux campagnes sont successives, donc les variations du Wi-Fi et de la charge des PC peuvent aussi affecter les écarts.

| Configuration | Premier token (ms) | ITL médiane (ms) | ITL p95 (ms) | Débit (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| Monolithe local, première campagne | 2,50 | 1,38 | 1,84 | 697,4 |
| Deux workers locaux, première campagne | 3,33 | 1,82 | 2,28 | 535,6 |
| LAN, première campagne | 42,70 | 47,43 | 51,80 | 31,9 |
| Monolithe local, deuxième campagne | 2,46 | 1,36 | 1,63 | 720,7 |
| Deux workers locaux, deuxième campagne | 3,07 | 1,78 | 2,17 | 546,6 |
| LAN avec TCP_NODELAY | 21,17 | 11,65 | 13,57 | 85,4 |

Sur les deux PC, le débit observé est multiplié par 2,68 et la médiane des intervalles baisse de 75,4 %. La calibration de la seconde campagne prévoit 12,30 ms par token, soit un écart de 5,3 % rapporté à la prévision. Le surcoût médian du saut intermachines passe de 41,94 à 6,70 ms et dépasse encore la cible E3 de 1 ms. Le témoin local complet reste plus rapide sur ce petit modèle.
