# Spéculation sur le moteur de référence

T-079, T-344, T-345 puis T-091, T-362, T-363 · CDC v8 §9.9 et §16.
Le module local `p2pinfer.speculation` utilise les méthodes existantes
`forward` et `kv_truncate` de `TorchReferenceEngine`. Aucun changement de protocole.

## Contrat d'un tour

`verify(stages, session, history, index, params, draft, tree=...)` attend les partitions
ordonnées d'un même modèle, réservées sous `session.hex()` (session de 16 octets).
Le propriétaire garantit l'exclusivité du tour, les mêmes poids, tokenizer, gabarit
et positions. Le module contrôle la configuration et la continuité des couches.
Les historiques et chemins sont des tuples d'identifiants du vocabulaire cible.
Le KV contient déjà `history[:-1]`. Le dernier élément attend son passage.
`index` compte les sorties déjà produites, sans le prompt.

Après succès, ajouter `step.tokens` à l'historique et avancer l'index de leur nombre.
Le dernier token (correction ou bonus) attend le tour suivant. Chaque étage a donc
exactement une position de moins que le nouvel historique. Réserver la place pour
l'entrée en attente et tout le plus long chemin avant le tour. Le client gère le
budget de sortie, les arrêts et la libération de session.

### T-079

Pour γ propositions ponctuelles, un seul bloc de γ + 1 entrées traverse chaque étage.
À chaque rang, `final_distribution` tient compte du préfixe confirmé et des paramètres
de l'option A. Le vérificateur ponctuel canonique utilise Philox aux indices de tirage
1 et 2 pour accepter avec p(x) ou corriger selon p privée de x. Le bonus utilise
le tirage normal 0. À température nulle, p est ponctuelle. Avec un rejet après r
acceptations, chaque étage efface K et V à partir de la longueur initiale + 1 + r.
Les tests comparent les trois caches au décodage ordinaire, suffixes nuls compris,
puis vérifient la reprise. Des écarts d'arrondi liés à la forme du bloc sont possibles.

### T-091

Un arbre contient jusqu'à 8 chemins distincts non vides de profondeur maximale 16.
La même limite de profondeur s'applique au brouillon simple. Un arbre vide utilise
le brouillon simple, puis le décodage normal si celui-ci est vide. Un dépassement
est refusé explicitement. Les chemins partagent leurs préfixes. Le moteur vérifie
d'abord le plus long chemin compatible (ordre fourni en cas d'égalité).
À chaque position, un tirage normal unique dans p détermine la sortie. Les enfants
ne font que déterminer quels calculs restent réutilisables. Si un frère correspond,
le suffixe incorrect est effacé partout et un nouveau bloc repart du frère choisi.
Sinon le tour finit sur la correction. Chaque changement élimine au moins un chemin.
Ce parcours séquentiel évite de dupliquer le KV et peut nécessiter jusqu'à 8 passages.

En cas d'exception, le module tente de revenir au préfixe initial sur tous les étages
ayant avancé, y compris si un autre échoue pendant la troncature. Une troncature
incomplète remonte `E_INVALID_STATE`. Abandonner la session si la restauration
échoue. Il n'y a pas de transaction distribuée ni de reprise après perte d'un pair.

## Reproduction CPU

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
py -m pytest -q tests/test_speculation.py tests/test_engine.py tests/test_sampling.py
py -m bench.t079_speculation
```

[Résultats agrégés](../bench/results/t079_speculation.json). Trois étages CPU,
une couche chacun, poids synthétiques, vocabulaire de huit éléments, un thread.
Pour chacun des deux contextes et chaque variante, 10 000 tours réels depuis le même
préfixe avec des compteurs distincts. Le χ² de Pearson compare la première sortie
à la loi du décodage normal calculée sur une entrée unique. Seuil 24,322 pour
7 degrés de liberté au risque de 0,1 % par test. Valeurs obtenues 10,566 et 6,777
en simple, 4,916 et 6,971 en arbre. Ces contrôles ne prouvent pas la loi jointe
de séquences longues. Les tests unitaires ajoutent une loi uniforme à quatre issues.

Le débit couvre la proposition et la vérification, hors préremplissage et remise
à zéro. Après échauffement, dix générations (graines 363 à 372) atteignent au moins
64 sorties chacune, dernier tour entier inclus. Le brouillon répète le dernier
identifiant. L'arbre ajoute deux répétitions décalées dans le vocabulaire.
La référence mesure 1 339 sorties/s sans proposition.

| Variante | Profondeur | Sorties/s | Gain | Acceptées | Lignes rejetées | Pic KV utile (octets) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Simple | 1 | 1 299 | 0,97 | 109 | 423 | 25 728 |
| Simple | 2 | 1 532 | 1,14 | 148 | 836 | 26 112 |
| Simple | 4 | 1 432 | 1,07 | 172 | 1 700 | 26 880 |
| Simple | 8 | 1 312 | 0,98 | 168 | 3 608 | 28 416 |
| Arbre | 1 | 1 411 | 1,05 | 204 | 338 | 25 728 |
| Arbre | 2 | 1 433 | 1,07 | 234 | 786 | 26 112 |
| Arbre | 4 | 1 516 | 1,13 | 248 | 1 720 | 26 880 |
| Arbre | 8 | 1 361 | 1,02 | 254 | 3 642 | 28 416 |

`hits_by_depth` compte les sorties correspondant à un enfant par rang,
`misses_by_depth` les corrections hors arbre et `switches` les passages à un frère.
α rapporte les correspondances aux décisions avec proposition. Les lignes rejetées
comptent toutes les entrées calculées puis tronquées, y compris lors des changements.
Le pic utile est calculé à partir de la longueur maximale avant troncature et des
tailles des tenseurs K/V de tous les étages. La réservation reste de 49 152 octets.
Les temporaires et la mémoire totale du processus sont exclus.

`select_depth` estime le gain linéaire selon le CDC avec α, temps du brouillon,
vérification, contrôle et RTT. Zéro désactive la spéculation. Le banc marque
`eligible` uniquement si la distribution passe et le gain observé atteint 1,1.
Ici, seules les profondeurs 2 en simple et 4 en arbre passent les deux critères.
Les temps varient avec la charge. Le banc force tous les profils pour les mesurer.
L'intégration de cette sélection dans un ordonnanceur en ligne reste à faire.

Périmètre limité aux propositions ponctuelles locales et à la politique de tirage A.
Aucun transfert réseau, modèle brouillon avec loi q, mode B/C/D, noyau d'attention
en arbre, GPU ou modèle de production n'est évalué. Les gains sont propres à ce banc.
