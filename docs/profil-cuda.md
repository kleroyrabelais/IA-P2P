# T-062 et T-313 — Choix du profil CUDA pour E1

**Décision après deux passages et un essai apparié.** Conserver E1 eager comme référence
historique, avec son verdict de stabilité en échec. Les graphes restent candidats
pour le banc local M1. Aucun changement de moteur, de classe numérique du worker
ou de référence publiée. Voir le [CDC v8](cahier-des-charges-v8.md) §§9.7, 16.1,
16.3 et 17.2, l’[ADR-0018](adr/0018-banc-m1-local.md) et [T-052](t052-kv.md).

## Ce que montrent les rapports RTX 5090 avant correction

| Contexte | E1 eager, ITL médiane et IQR/médiane | T-052 autonome, mêmes indicateurs |
| ---: | ---: | ---: |
| 128 | 22,32 ms · 10,73 % | 10,87 ms · 0,53 % |
| 512 | 22,59 ms · 9,49 % | 11,18 ms · 0,50 % |
| 2 048 | 22,39 ms · 10,14 % | 12,17 ms · 0,60 % |

Les séries [eager](../bench/results/e1_qwen_7b_rtx5090.json) et
[graphes](../bench/results/t052_graph_rtx5090.json) sont successives.
Les différences de moteur, de cache et de conditions empêchent d’attribuer
tout le gain aux graphes. Le témoin apparié de transfert KV mesure un autre régime.

[T-312](../bench/results/t312_logits_rtx5090.json) couvre le monolithe et les
coupures 7, 14 et 21 sur 28 couches. Par configuration, 2 688 positions de
Prefill eager et 96 de Decode, sans divergence binaire BF16. Les 33 choix
gloutons par contexte commencent à la dernière position du Prefill.
Une différence sur un autre logit peut laisser ces choix inchangés.
Les entrées imposées proviennent du monolithe eager. Les comparaisons après
annulation portent sur une nouvelle session complète. Le témoin modifie
l’entrée Decode d’indice 16 et doit diverger exactement en position n + 16.

Après huit pas confirmés, la demande d’annulation du neuvième laisse finir
l’étage soumis. Le suffixe KV est effacé, puis le préfixe à la libération.
Les 672 sorties statiques contrôlées sur les douze cas restaient non nulles
(32 par étage et par contexte). Ce décompte porte sur des vues de tenseurs.
Le retour des compteurs PyTorch après vidage du cache et destruction ne prouve
aucun effacement. La première capture laissait aussi 185 à 231 Mo occupés
hors allocateur, d’origine indéterminée.

## Après correction sur RTX 5090

Le [nouveau contrôle des logits](../bench/results/t062_logits_rtx5090.json)
confirme l'identité bit à bit des 2 784 positions par configuration et la purge
des tampons observés. L'audit refuse la promotion sur les deux passages
autonomes. Le tableau donne l'ITL médiane en ms puis IQR/médiane.

| Contexte | [Passage 1](../bench/results/t062_graph_rtx5090.json) | [Passage 2](../bench/results/t062_graph_repeat_rtx5090.json) | [Apparié standard](../bench/results/t062_paired_rtx5090_standard.json) | [Apparié glouton GPU](../bench/results/t062_paired_rtx5090_greedy.json) |
|---:|---:|---:|---:|---:|
| 128 | 11,91 · 7,07 % | 11,94 · 7,64 % | 11,45 · 7,16 % | 11,20 · 7,10 % |
| 512 | 12,31 · 7,27 % | 12,40 · 7,10 % | 12,08 · 6,65 % | 11,78 · 7,56 % |
| 2 048 | 13,30 · 5,96 % | 13,33 · 6,93 % | 13,19 · 6,28 % | 12,58 · 6,39 % |

Le banc apparié alterne l'ordre des deux méthodes sur les mêmes graphes.
La variante vérifie les valeurs finies et rapatrie uniquement l'indice du
premier maximum. Les séquences concordent avec E1. Le gain médian de
0,25 à 0,61 ms laisse la dispersion au-dessus de 5 % partout.
La variante est limitée à la sélection gloutonne par défaut sur ce banc.
Le premier essai apparié a dépassé la limite de taille lors de l'écriture.
La répétition publie un fichier par méthode.

## Reproduction

Depuis la racine, audit CPU de l’historique, code attendu 1.

```powershell
py -m bench.t062_profile bench/results/t312_logits_rtx5090.json --graph bench/results/t052_graph_rtx5090.json
py -m pytest -q tests/test_t062_profile.py tests/test_t312_logits.py tests/test_t052_graph.py
```

Pour la mesure GPU, utiliser le dossier local des poids M1 vérifiés, au moins
23 Gio de VRAM libres et environ 1 Go de disque temporaire pour les logits.
Reprendre la RTX 5090, pilote 621.47, PyTorch 2.15.0+cu134, CUDA 13.4,
Transformers 4.57.6 et Python 3.13.5. Garder la machine au repos, exécuter
les bancs successivement depuis les mêmes sources. Utiliser un dossier neuf
pour exclure les rapports périmés et préserver les originaux.

```powershell
$M1 = 'C:\chemin\Qwen2.5-7B-Instruct'
$run = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
py -m bench.t312_logits "$M1" --work "$run" --report "$run\logits.json"
if ($LASTEXITCODE -ne 0) { throw 'T-312 interrompu' }
py -m bench.t052_graph "$M1" --report "$run\graph.json"
if (!(Test-Path "$run\graph.json")) { throw 'T-052 sans rapport' }
py -m bench.t062_profile "$run\logits.json" --graph "$run\graph.json"
py -m bench.t062_greedy "$M1" --report "$run\paired.json"
```

T-052 peut écrire un rapport en échec et sortir avec le code 1. L’auditer
également. Sans `--graph`, l’audit de T-312 seul ne qualifie jamais E1.

## Règle de décision

1. **Code 2** — preuve incomplète ou incohérente. Corriger la cause et refaire
   la mesure. L’audit recoupe les bornes, empreintes, contextes, comparaisons,
   positions, témoins, verdicts, phases mémoire et curseurs. Il exige cinq
   annulations en cours de rejeu, cinq annulations eager et cinq interruptions
   eager entre couches par cas. Un rejeu déjà terminé ne valide pas cet essai.
2. **Code 1** — candidature bloquée. Examiner `blockers`. Exiger les deux
   scripts courants, les choix E1, l’identité bit à bit de toutes les comparaisons,
   les contrôles KV et le retour des allocations aux niveaux attendus.
   La réservation des graphes persiste entre sessions. Comparer les octets
   réservés après `empty_cache`, puis après destruction au niveau avant capture.
   Examiner séparément `device_residual` sur les trois contextes de chaque
   processus. Investiguer toute croissance répétée avant décision.
3. **Code 0** — candidat recevable pour revue locale. T-052 autonome doit
   reproduire les séquences E1 avec un thread, trois chauffes et 30 séries
   de 32 intervalles dans chacun des trois contextes. Recalculer médiane,
   p95 et IQR sur les mesures brutes, avec IQR/médiane ITL strictement inférieur
   à 5 % partout. En cas de désaccord dû à l’arrondi, ne pas valider.
   Publier les deux nouveaux rapports et consigner la décision par ADR avant
   toute promotion. Conserver les échecs et les anciennes séries séparément.

## Portée de la purge et des preuves

T-312 remet à zéro en place l’entrée Decode et toutes les sorties capturées
à chaque réduction du KV et à la libération. Les huit couples
`release_nonzero` comptent les entrées et sorties encore non nulles après
la session initiale, les cinq annulations, la nouvelle session et le témoin.
Chaque couple doit valoir `[0, 0]`. T-052 efface également les logits statiques
et le token à chaque nettoyage. Il conserve son prompt synthétique fixe.
Capture et nettoyage sont hors ITL. Le comptage GPU de purge concerne T-312.

L’audit vérifie la cohérence des rapports locaux, sans authentifier les mesures
ni reconstruire les logits depuis leurs empreintes. T-052 chronomètre la tête
sur la dernière position du Prefill, T-312 compare toutes les positions.
Un GPU, batch 1, prompt synthétique par préfixes, frontière BF16 via la RAM,
étages dans le même processus. Aucune preuve d’équivalence E2 multiprocessus,
d’annulation pendant le Prefill, d’isolation concurrente, d’effacement des
temporaires internes CUDA ou de libération intégrale de la VRAM.
