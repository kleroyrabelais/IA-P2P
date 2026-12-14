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
