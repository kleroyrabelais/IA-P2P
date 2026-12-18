# T-093 · Répétition sur un lot pilote de deux PC

Répétition de procédure sur deux PC du propriétaire, avec le modèle CPU de développement. Ce n'est ni une mise en service réelle, ni une recette : le MVP reste [non évalué](recette-mvp.md) et le M1 ne tourne pas sur le second PC.

## Objectifs et seuils

Ils sont dans [`bench/t093_objectifs.json`](../bench/t093_objectifs.json). La règle de calcul a été publiée avant la mesure de référence, et les seuils obtenus avant le premier essai d'une régression (commit `d11d751`). Le banc refuse de démarrer si ce fichier n'est pas committé.

| Indicateur | Référence, pire p95 vu sur trois déploiements | Seuil d'arrêt |
| --- | ---: | ---: |
| ITL p95 | 14,73 ms | 22,1 ms (× 1,5) |
| TTFT p95 | 23,87 ms | 73,9 ms (+ 50 ms, supérieur à × 1,5) |
| Sortie différente du témoin, erreur, KV non libéré au repos | 0 | dès la première |

Les latences comptent à partir de la sixième requête. La première, de contrôle, est vérifiée mais exclue des latences. La porte d'arrêt réutilise les indicateurs de [T-086](exploitation.md). Elle ne reçoit que les mesures, jamais le nom de la version. `itl_degraded` reste une alerte sans arrêt.

## Versions

Une version est l'ensemble des fichiers `src/p2pinfer` et `schemas` d'une révision Git, identifié par une empreinte SHA-256. Un registre signé Ed25519 et numéroté désigne la dernière version autorisée et les candidates admises au pilote. Avant tout import, chaque PC relit les fichiers déposés, recalcule l'empreinte et vérifie le registre. Une candidate n'est jamais admise pour une restauration.

Les trois candidates sont des copies modifiées par le banc, jamais `src/` : un commentaire ajouté (contrôle), 40 ms d'attente par passage au dernier étage (latence), et un token faux à partir de la position 40 (fonction). Cette dernière faute est invisible sur la requête de contrôle.

## Résultats du 18 décembre 2026

[Rapport](../bench/results/t093_pilot_windows.json), un passage, 16 requêtes de 24 tokens par fenêtre complète.

| Étape | Conformes | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | Décision |
| --- | ---: | ---: | ---: | --- |
| Version autorisée | 16/16 | 18,47 / 28,69 | 10,79 / 13,70 | continuer |
| Candidate de contrôle | 16/16 | 17,72 / 22,81 | 10,53 / 13,35 | continuer |
| Candidate, latence | 6/6 | 64,56 / 70,35 | 53,19 / 61,27 | arrêt à la 6e requête, ITL |
| Restauration | 16/16 | 19,00 / 22,65 | 10,60 / 13,53 | continuer |
| Candidate, fonction | 3/4 | 22,94 / 36,46 | 11,92 / 14,22 | arrêt à la 4e requête, sortie différente |
| Restauration | 16/16 | 17,97 / 24,44 | 10,68 / 13,74 | continuer |

De la décision d'arrêt à la première réponse conforme de la version restaurée, l'interruption dure 13,96 s puis 13,66 s. L'arrêt des deux étages en prend 1,19 s et 0,78 s, le reste est le démarrage à froid. Après restauration, l'ITL médian vaut 0,98 et 0,99 fois celui d'avant. Aucune session ni aucun octet KV ne restait réservé, et chaque arrêt a été confirmé complet.

Les deux PC ont refusé, à la restauration, la candidate, un fichier modifié, un fichier ajouté, un registre signé par une autre clé et un registre ancien. La même vérification acceptait la version autorisée, et le lot en service répondait toujours correctement ensuite.

## Reproduction

Depuis la racine du dépôt, avec l'environnement CPU de [T-038](adr/0017-route-privee.md) et une clé d'hôte SSH déjà épinglée :

```powershell
$env:PYTHONPATH="src"
.\.venv\lan-cpu\Scripts\python.exe -m bench.t093_pilot repetition utilisateur@192.168.1.20 --ssh-cle CLE --ssh-hotes KNOWN_HOSTS --python-distant PYTHON --dossier-distant DOSSIER --rapport resultat.json
```

Pour une nouvelle référence, remettre `reference` et `seuils` à `null`, committer, lancer `reference`, puis committer le résultat avant `repetition`. Chaque nœud compare l'empreinte d'appairage à celle de l'autre, transmise par le canal SSH. Le banc refuse de démarrer si un autre Python tourne sur le second PC ou si le port est pris. Il supprime ensuite son dossier distant. Tests sans second PC : `py -m pytest -q tests/test_t093_pilot.py`.

## Limites

- Un seul passage, deux machines, requêtes successives et synthétiques, décodage glouton. Les régressions, choisies franches, ne disent rien de la sensibilité à une dérive faible ni du taux de fausses alertes.
- Un contrôleur unique prend les décisions, sans plusieurs opérateurs ni utilisateurs. Il connaît le témoin exact, ce qu'un service réel n'a pas.
- Le service est interrompu pendant la bascule. Aucune session en cours n'est reprise.
- Le registre signé appartient au banc, avec une clé éphémère. Les mises à jour signées du produit relèvent de T-085, le retrait et la révocation de T-094.
- Température, charge des deux PC et trafic du Wi-Fi ne sont pas relevés.
