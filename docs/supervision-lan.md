# T-081 · Reprise du dernier étage sur deux PC Windows

Le [rapport](../bench/results/t081_lan_windows.json) regroupe un passage par cas.
Le champ `ryzen` reprend la dernière ligne JSON du pair, contrôlée séparément
sur le canal SSH avec clé d'hôte épinglée. Les mesures portent sur le modèle CPU
de développement, avec le premier étage et le secours sur le principal, le dernier
étage actif sur le Ryzen. Les deux machines ont utilisé le transport LAN chiffré.

| Cas | Incident ou décision | Index repris | Entrées rejouées | Délai jusqu'à confirmation |
|---|---|---:|---:|---:|
| mirror | Arrêt du worker Ryzen, miroir chaud | 16 | 0 | 1,37 ms |
| journal | Arrêt du worker Ryzen, secours chargé sans KV | 16 | 16 | 26,30 ms |
| dual | Même arrêt, fermeture du lien du miroir et démarrage à froid | 16 | 16 | 2 339,96 ms |
| late | Réponse retenue sur le principal pendant 28,77 ms | 24 | 0 | 30,44 ms |
| planned | Départ à la frontière entre deux pas | 16 | 0 | 1,18 ms |

Le chronomètre part de la détection de perte, du début de rétention ou de la
décision de départ. Le temps de détection réseau antérieur est exclu. Une mesure
isolée ne permet pas de conclure sur un p95. Dans les trois pertes le Ryzen a
effectivement arrêté le worker après calcul du pas 16, avant livraison. Dans les
deux autres cas il a confirmé un arrêt complet et zéro octet KV réservé.
Les cinq séquences ont chacune 64 sorties identiques à la référence monolithique,
avec indices contigus et effacement vérifié du journal. Les deux rejeux utilisent
9 760 octets chacun.

## Garanties et limites

`Supervisor` sérialise les événements d'un seul dernier étage. Le transport vérifie
la session, le manifeste, la classe numérique, l'ouverture et les réponses avant
arbitrage. Le premier résultat issu du Prefill occupe l'index logique 0.
Une seule bascule est autorisée. Le drainage bloque les nouveaux envois et rend
les destinataires à annuler. Sur ces liens dédiés, l'annulation ferme le transport.
Une réponse arrivée après abandon ou victoire ne peut plus être confirmée.
Le départ planifié intervient sans pas en vol.

Le miroir exécute les mêmes activations en série et compare les sorties avant
livraison. Son coût permanent est compté séparément dans `mirror_steps`.
L'identité de préfixe utilise une empreinte des trames confirmées dans ce banc
déterministe. Elle ne prouve pas l'égalité physique des caches KV d'un autre moteur.
Pour la reconstruction, le journal vérifie le préfixe confirmé et chaque sortie
rejouée est comparée à celle déjà livrée. Une incompatibilité interrompt l'essai.

Le scénario tardif retient une vraie réponse déjà reçue avant arbitrage. Le délai
dépasse le budget de tâche de HealthDetector et le p95 de HedgeController.
Une seule copie additionnelle est engagée pour 24 pas déjà validés, sous 5 %.
Le scénario double coupe le lien du miroir au constat de la panne du Ryzen.
Il ne simule pas la perte du PC principal, qui héberge le journal.
Le superviseur est branché au banc LAN. La sélection globale de routes, les
snapshots et l'intégration au chemin de production restent hors de cette mesure.

## Reproduction

Utiliser deux adresses privées du même /24 et les dépendances CPU du dépôt.
Relancer les deux commandes pour chaque cas en remplaçant les adresses d'exemple.
Sur le Ryzen, conserver `--panne` uniquement pour mirror, journal et dual.

```powershell
py -m scripts.test_lan_cpu ryzen 192.168.1.10 --panne
```

Dès que le worker est prêt, sur le principal, choisir le même scénario.

```powershell
py -m bench.t081_lan principal 192.168.1.20 --case mirror --report mirror.json
```

Ne confirmer par OUI que si les huit groupes d'empreinte correspondent.
Conserver la dernière ligne du Ryzen avec le rapport du principal.
Tests locaux avec `py -m pytest -q tests/test_supervisor.py`.
