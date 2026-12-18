# T-048 : estimations de mise en service (T_ready), témoin Windows 11

**Statut : PARTIEL.** La recette Windows de trois sessions calmes est faite (section « Trois sessions sur machine calme »), celle d'Ubuntu reste à faire. Le texte qui suit décrit les sessions exploratoires du 11 décembre. Mesuré sur ce témoin Windows 11 en une seule session GPU, machine non au repos ; pas sur l'OS de référence, pas de recette (≥ 3 sessions sur machine calme). Une revue a requalifié les conclusions sur l'estimation B (section « Réanalyse après revue »). Deux sessions sont publiées. La première ne mesure que le CPU, le disque et le réseau loopback, car le GPU était alors pris par un autre banc. La seconde (2026-12-11, GPU libre au départ : 1,6 Gio pris par le bureau, aucun processus de calcul) refait cette passe CPU puis lance tous les essais GPU : init CUDA, copie H2D, warm-up, T_ready de bout en bout à froid, tiède et chaud, et le SLO de 60 s pour 10 Go. Le périmètre reste un témoin Windows 11 : l'OS de référence est Ubuntu LTS (ADR-0005). Le chemin mesuré est `bench/e2_cuda_qwen.load_stage`, c'est-à-dire safetensors en mmap puis `.to("cuda")` pageable tenseur par tenseur. Ce n'est pas le futur worker de T-037. Le téléchargement passe par un loopback bridé : ce n'est ni un LAN ni un WAN.

Résultats bruts, produits par `bench/t048_time_to_ready.py` :

- passe CPU seule : [`t048_ready_cpu_win11.json`](t048_ready_cpu_win11.json) ;
- passe complète avec GPU : [`t048_ready_rtx5090_win11.json`](t048_ready_rtx5090_win11.json). Elle contient aussi sa propre passe CPU et ses téléchargements ;
- réanalyse sans nouvelle mesure (erreur par composante, B avec le débit d'une autre session) : [`t048_ready_reanalysis_win11.json`](t048_ready_reanalysis_win11.json), produite par `bench/t048_reanalyze.py`.

Estimateur : `src/p2pinfer/ready.py`.

## Hôte

| Élément | Valeur |
| --- | --- |
| Poids M1 | Qwen2.5-7B-Instruct BF16, 4 shards, 15 231 271 888 o (empreintes : résultat E2) |
| Source | H: WD_BLACK SN850X, NVMe, NTFS |
| Dossier de travail (copies froides) | C: Lexar NM790 2 To, NVMe, NTFS, hors dépôt |
| RAM | 64 Go (68,3 Go déclarés), soit plus que les 15,2 Go de poids : le cache tiède tient tout |
| Droits | non administrateur, donc pas de purge de la liste standby |
| Services | SysMain actif, Defender arrêté, **Avast actif** (analyse à l'accès possible sur les copies neuves) |
| Logiciel | Python 3.13.5, torch 2.15.0+cu134, safetensors 0.8.0 |

Plages de couches `[start, end)` lues dans les en-têtes safetensors (seuls les octets de tenseurs comptent) :

| Clé | Plage | Octets | Shards |
| --- | --- | --- | --- |
| full | [0, 28) | 15 231 233 024 | 1 à 4 |
| slo (≈ 10 Go) | [0, 19) | 9 946 190 848 | 1 à 3 |
| half | [0, 14) | 7 615 612 928 | 1 et 2 |

## Méthode du cache froid sous Windows (sans droits admin)

1. Pour chaque essai, on fait une **copie neuve** des shards de la plage avec `robocopy /J` (E/S non bufferisées) vers `--scratch`, puis on la supprime après l'essai. Ni la source ni la destination ne passent par le cache système.
2. On sonde le débit **non bufferisé** de l'appareil sur la copie : `CreateFileW(FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN)`, 1 Gio, blocs de 8 Mio alignés. Cette lecture ne peuple pas le cache.
3. L'estimation est **figée** avant la lecture.
4. **Contrôle de froid** : on relève la taille du cache système (`GetPerformanceInfo.SystemCache`) avant et après. Si le débit du chargeur dépasse 1,2 × le débit non bufferisé, l'essai est classé « cache chaud suspect » et exclu.
   - Résultat : dans les trois essais, le cache a grossi de 9,85 à 10,03 Go, soit la taille de la plage. Les pages ont donc bien été lues sur le disque, et aucun essai n'a été exclu.
   - Ce contrôle a déjà servi. Une première version lisait par `get_tensor` seul ; l'essai a été classé « cache chaud suspect » (6,8 puis plus de 300 Go/s). En effet, `get_tensor` de safetensors 0.8 renvoie une vue mmap paresseuse qui ne lit rien. La composante disque se mesure donc maintenant par `get_tensor(...).clone()`. Dans `load_stage`, c'est `.to("cuda")` qui fait ces lectures de pages.
5. Limites restantes :
   - Le disque mesuré est celui de la copie (Lexar), pas H: elle-même.
   - Le cache DRAM/SLC du SSD peut favoriser des données fraîchement écrites. Le débit non bufferisé mesuré (4,2 à 4,4 Go/s) dépasse d'ailleurs celui de la source H: (3,6 Go/s).
   - Avast et SysMain peuvent intervenir à la première lecture d'un fichier neuf.
   - Pour mesurer H: à froid, il faut `--purge-standby` (administrateur et `SeProfileSingleProcessPrivilege` ; sans ces droits, le banc refuse explicitement avec `E_UNSUPPORTED`, sans tentative) ou un redémarrage. Ni l'un ni l'autre n'a été fait.
   - Sous Linux, il faudrait `posix_fadvise(POSIX_FADV_DONTNEED)` ou `drop_caches` ; non exécuté.
6. Hachage : on ne rehache pas les 15 Go avant les mesures froides, car cela réchaufferait le cache. Les empreintes sont reprises d'E2. Les essais GPU « reverif » les revérifient, et publient à part la mise en service avec et sans revérification.

## Résultats CPU / disque (plage slo, 9,95 Go), première session

La session GPU a refait cette passe : froid 4,44 s [4,19 ; 5,81] à 2,24 Go/s, tiède 1,49 s à 6,69 Go/s, avec les mêmes verdicts pour A (−54 % à froid). Les chiffres ci-dessous sont ceux de la première session.

Deux estimations sont **figées avant** chaque lecture :

- **(A)** octets ÷ débit brut : débit non bufferisé de l'appareil à froid, lecture bufferisée depuis le cache à tiède ;
- **(B)** débit utile du chargeur mesuré sur son premier Gio, appliqué au reste (même méthode que le téléchargement).

Tolérance : |estimé − mesuré| ≤ 25 % × mesuré.

| Scénario | N | Mesuré (médiane [min, max], s) | Débit chargeur | Estimation A | Écart A | Estimation B (reste) |
| --- | --- | --- | --- | --- | --- | --- |
| Froid (copie /J, C:) | 3 | 5,77 [5,58 ; 6,71] | 1,72 Go/s | 2,32 s (4,3 Go/s) | −60 %, **hors tolérance** | 1 essai sur 3 conforme (−22 %, −26 %, +287 %) |
| Tiède (standby) | 10 | 1,77 [1,72 ; 1,80] | 5,61 Go/s | 0,87 s (11,4 Go/s) | −51 %, **hors tolérance** | 0 sur 10 (médiane −42 %) |

Constats :

- **Le débit brut de l'appareil ne permet pas d'estimer ce chargeur.** Le chemin mmap avec fautes de page n'atteint que 40 % environ du débit séquentiel non bufferisé, et 50 % environ du débit de lecture depuis le cache. Une estimation fondée sur le débit annoncé ou sondé de l'appareil sous-estime T_ready d'un facteur 2 à 2,5.
- **La sonde « premier Gio » (B) ne fonctionne pas non plus.** Le premier Gio correspond essentiellement au tenseur d'embedding (1,09 Go d'un seul bloc), qui est plus rapide que les tenseurs de couches. Le premier essai froid montre l'effet inverse (+287 %), attribué à l'ouverture de la copie neuve, et peut-être à l'antivirus.
- **Correction proposée** pour l'orchestrateur : estimer avec le **débit utile historique du chargeur sur ce nœud**, par état de cache. L'estimation B des essais GPU n'en est qu'une approximation : elle prend le débit de la passe CPU de **la même session**, quelques minutes avant. Sa tenue avec un débit d'une autre session est examinée dans la réanalyse. Le débit de l'appareil doit rester une simple borne supérieure.
- **Comparaison au §6.5** (2,5 Go/s pour un NVMe, soit environ 4 s pour 10 Go) :
  - le chargeur froid mesuré fait 0,69 × 2,5 Go/s ;
  - le chiffre du CDC appliqué à 9,95 Go donne 3,98 s, contre 5,77 s mesurées (−31 %, hors tolérance) ;
  - l'ordre de grandeur reste juste (secondes, pas minutes) ;
  - la sonde non bufferisée de H: donne 3,6 Go/s, soit 1,44 × le chiffre du CDC.
- **Dispersion entre sessions.** Sur quatre sessions valides lancées le même jour, la médiane froide CPU a valu 4,73 / 10,56 / 4,58 / 5,77 s. La session à 10,56 s (0,94 Go/s) a coïncidé avec d'autres agents actifs sur la machine (suites de tests en parallèle) ; elle n'a pas été conservée, mais elle montre que la machine n'était pas au repos. Seule la dernière session est publiée. Pour une recette, il faudra une machine au repos et au moins trois sessions.

## Téléchargement (loopback HTTP bridé par seau à jetons, simulation)

Pour chaque transfert, on mesure le débit utile sur les premiers octets (16 Mio, ou 1/64 du transfert), on estime le reste, puis on compare au reste mesuré. Le hachage SHA-256 se fait au fil de l'eau, en recouvrement avec le transfert. Le fichier est écrit sur C: puis supprimé.

| Débit nominal | Octets | Débit utile (sonde) | Reste estimé / mesuré | Écart | Total au nominal / mesuré | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| 100 Mbit/s | 1 073 741 824 | 99,99 Mbit/s | 84,56 / 84,57 s | 0,0 % | 85,90 / 85,91 s | identique |
| 1 Gbit/s | 3 945 441 440 (shard 1) | 995 Mbit/s | 31,22 / 31,08 s | +0,5 % | 31,56 / 31,57 s | identique |

Ces mesures valident l'arithmétique de l'estimateur (décimal, 8 bits par octet, v9 §3.2) et le banc lui-même : le seau à jetons reproduit exactement les exemples du §6.5. Elles ne disent **rien** de la variabilité d'un vrai LAN ou WAN.

## Sondes

| Sonde | Valeur |
| --- | --- |
| SHA-256 en RAM, un cœur (hashlib) | 0,68 Go/s. Une revérification de 10 Go coûte donc environ 15 s : c'est le premier poste d'un T_ready en cache NVMe |
| Lecture non bufferisée de H: (source) | 3,61 Go/s |
| Lecture non bufferisée des copies sur C: | 4,25 à 4,44 Go/s |
| Écriture `robocopy /J` vers C: | 9,95 Go en 3,8 à 4,2 s |

## Essais GPU (RTX 5090, session du 2026-12-11)

Commande : `py bench/t048_time_to_ready.py H:/LLM/models/Qwen/Qwen2.5-7B-Instruct --scratch C:/p2pinfer-t048 --out bench/results/t048_ready_rtx5090_win11.json`. Les copies froides sont faites sur C: (hors dépôt) et supprimées après chaque essai. Le dossier de travail a été vidé à la fin.

Chaque essai tourne dans un sous-processus `spawn`, donc avec CUDA froid. Il est découpé en : spawn, imports, vérification facultative, init CUDA, `load_stage` (disque, construction du modèle et H2D) et warm-up (forward de 16 identifiants synthétiques, synchronisé). Avant chaque essai, deux estimations sont **figées** :

- **(A)** débits bruts : sonde non bufferisée de l'appareil à froid, lecture depuis le cache à tiède, plus l'init et le warm-up calibrés sur 2 runs distincts ;
- **(B)** même init et même warm-up, mais avec le débit utile du chargeur mmap mesuré **sans GPU** dans la même session, quelques minutes avant (passe CPU : 2,24 Go/s à froid, 6,69 Go/s à tiède). Ce n'est **pas** un débit historique pris dans une autre session ; voir la réanalyse.

L'init et le warm-up sont calibrés sur **2 runs seulement**, à tiède, en début de session. Le banc calibre désormais sur 5 runs par défaut (`--calib-n`) et accepte `--loader-history` pour prendre les débits de B dans une session antérieure ; ces options n'ont pas servi au run publié.

Correction faite avant ce run : la première tentative a échoué sur le premier essai froid avec `FileNotFoundError: config.json`. `load_stage` lit `config.json` et ouvre les quatre shards, alors que la copie froide ne contenait que les shards de la plage. La copie contient maintenant les quatre shards et `config.json` (`cold_copy_files`, testé). Seuls les tenseurs de la plage sont lus : le cache système grossit de la taille de la plage, à 0,03 % près.

Sondes de la session : H2D pageable 21,5 Go/s (1 Gio) ; lecture depuis le cache 11,5 Go/s ; sonde non bufferisée de H: 4,11 Go/s ; SHA-256 0,69 Go/s.

### T_ready de bout en bout

| Scénario | Plage | Octets | N | Mesuré, médiane [min ; max] (s) | Estimation A | Écart A | Estimation B | Écart B | Essais dans ±25 % (A / B) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tiède (standby) | full [0,28) | 15,23 Go | 10 | 11,53 [11,35 ; 11,93] | 8,13 | −29,5 %, **hors** | 9,08 | −21,2 % | 0 / 10 |
| Tiède | slo [0,19) | 9,95 Go | 10 | 9,66 [8,55 ; 10,18] | 7,62 | −21,1 % | 8,24 | −14,7 % | 9 / 10 |
| Tiède | half [0,14) | 7,62 Go | 10 | 9,23 [7,85 ; 9,46] | 7,17 | −22,3 % | 7,64 | −17,2 % | 10 / 10 |
| Froid (copie /J sur C:) | slo | 9,95 Go | 3 | 11,55 [11,51 ; 11,57] | 8,69 | −24,7 % | 11,19 | −3,1 % | 3 / 3 |
| Froid (copie /J) | full | 15,23 Go | 3 | 14,97 [14,91 ; 15,01] | 9,78 | −34,7 %, **hors** | 13,61 | −9,1 % | 0 / 3 |
| Froid avec revérification SHA-256 | slo | 9,95 Go | 3 | 25,39 [25,36 ; 25,44] | 24,45 | −3,7 % | 25,07 | −1,3 % | 3 / 3 |

Contrôle de froid : les 9 essais froids sont classés « froid ». Le chargeur atteint 1,57 Go/s, contre 5,0 à 5,2 Go/s pour la sonde non bufferisée. Le cache système grossit de 9,95 Go (slo) ou de 15,23 Go (full) à chaque essai.

Décomposition médiane (s) :

| Scénario | spawn | imports | vérif. | init CUDA | load_stage | warm-up |
| --- | --- | --- | --- | --- | --- | --- |
| Tiède full | 0,15 | 5,33 | 0 | 0,09 | 5,65 | 0,35 |
| Tiède slo | 0,14 | 5,31 | 0 | 0,08 | 3,70 | 0,33 |
| Froid slo | 0,14 | 4,66 | 0 | 0,10 | 6,30 | 0,31 |
| Froid full | 0,14 | 4,57 | 0 | 0,09 | 9,68 | 0,46 |
| Froid revérif. slo | 0,14 | 4,64 | 16,74 | 0,10 | 3,50 | 0,31 |

### Chaud (CHARGÉ)

T_ready estimé à 0. La tolérance de ±25 % ne s'applique pas. Forward de sonde (16 identifiants, 30 répétitions) : médiane 20,5 ms (full), 18,5 ms (slo), 11,6 ms (half). Premier forward après chargement, comparé au warm-up calibré : +2,2 %, +13,8 % et +6,6 %, tous conformes.

### Constats

1. **Avec l'estimation B, le total T_ready tombe dans ±25 %** dans les six scénarios mesurés (froid, tiède, revérification), en médiane comme essai par essai (39 essais sur 39). **C'est une conformité du total, obtenue en partie par compensation d'erreurs, et non une validation de l'estimateur** (voir la réanalyse) : à froid, l'init calibrée surestime de +20 à +22 % pendant que le chargement sous-estime de −22 %. L'estimation A, fondée sur les débits bruts de l'appareil, sous-estime toujours T_ready : de −21 à −25 % sur 10 Go, de −30 à −35 % sur 15 Go.
2. **Composante `load_stage` seule.** Avec A, elle est hors tolérance partout (−62 à −64 %). Avec B, elle est **dans** ±25 % à froid (−22,2 % slo, −22,4 % full) et **hors** tolérance à tiède (−47 à −48 %) et en revérification (−44 %, chargeur depuis le cache). Les débits observés :
   - à froid, le chargeur passe de 2,24 Go/s sans GPU à 1,57 Go/s avec GPU ;
   - à tiède, il passe de 6,7 à 2,7 Go/s (−60 %).
   À tiède, la décomposition instrumentée donne 0,63 s de disque et 0,65 s de H2D pour slo, contre 3,70 s pour `load_stage`. Environ 2,4 s sont donc hors disque et hors H2D (construction du modèle, copies tenseur par tenseur).
   L'import de torch/transformers dans un processus neuf (4,6 à 5,8 s) domine T_ready en cache ; c'est ce poids fixe qui absorbe l'erreur de chargement à tiède. Pour l'orchestrateur, il faut estimer avec **le débit de bout en bout du chemin de chargement réel déjà observé sur ce nœud** (GPU compris), par état de cache, et une init mesurée elle aussi. Le débit de l'appareil et la sonde sans GPU restent des bornes hautes. Un estimateur fondé sur la sonde sans GPU échouerait sur une partition plus grosse ou avec une init plus courte (worker déjà démarré, T-037).
3. **SLO « 10 Go en cache NVMe ≤ 60 s » : atteint.** Médianes : 11,5 s à froid, 9,7 s à tiède et 25,4 s avec revérification complète SHA-256. Le maximum observé est 25,4 s.
4. **La revérification SHA-256 est le premier poste** : 16,7 s pour 11,7 Go de shards, sur un cœur. Elle est bien estimée (16,8 s estimées, +0,5 %).
5. **§6.5 (2,5 Go/s NVMe) :** sur la passe CPU de cette session, le chiffre du CDC donne 3,98 s contre 4,44 s mesurées (−10 %, conforme). Avec le GPU, le chargeur froid ne fait que 1,57 Go/s, soit 0,63 × le chiffre du CDC.
6. **Dispersion entre sessions.** La tentative interrompue du même matin, plus chargée (CPU froid à 10,5 s), donnait à tiède 12,64 / 8,66 / 7,82 s (full / slo / half), contre 11,53 / 9,66 / 9,23 s ici. La machine n'était pas au repos : autres agents, Avast actif, SysMain actif. Une recette formelle demande au moins trois sessions sur une machine calme ; une seule session complète est publiée. **Ces résultats sont donc exploratoires** et la tâche reste partielle.

### Réanalyse après revue (sans nouvelle mesure)

Source : [`t048_ready_reanalysis_win11.json`](t048_ready_reanalysis_win11.json). L'init mesurée est la somme des médianes spawn + imports + init CUDA (approximation de la médiane de la somme). Les essais GPU n'ont pas été relancés : la machine n'est pas au repos (autres agents actifs en parallèle), un nouveau run n'aurait pas eu plus de valeur de recette.

**Erreur par composante (estimé − mesuré, médianes).** A et B partagent l'init et le warm-up ; seule la composante chargement diffère.

| Scénario | Init (calib. n = 2) | Chargement A | Chargement B | Warm-up | Total B |
| --- | --- | --- | --- | --- | --- |
| Tiède full | +3,1 % (+0,17 s) | −64,0 % | −47,2 % (−2,66 s) | −0,5 % | −21,2 % |
| Tiède slo | +7,5 % (+0,41 s) | −64,1 % | −47,3 % (−1,75 s) | +4,1 % | −14,7 % |
| Tiède half | −2,9 % (−0,18 s) | −64,5 % | −47,9 % (−1,37 s) | −0,1 % | −17,2 % |
| Froid slo | **+21,4 %** (+1,05 s) | −61,8 % | −22,2 % (−1,40 s) | +10,8 % | −3,1 % |
| Froid full | **+19,7 %** (+0,95 s) | −61,9 % | −22,4 % (−2,17 s) | −24,6 % | −9,1 % |
| Froid revérif. slo | **+22,0 %** (+1,07 s) | −62,0 % | −44,2 % (−1,55 s) | +11,1 % | −1,3 % |

Revérification : composante SHA-256 +0,5 %. Constats :

- **À froid, le total B est juste par compensation** : l'init surestime d'environ +1 s, le chargement sous-estime de −1,4 à −2,2 s. Le net reste de −0,3 à −1,3 s. À tiède, l'init est juste (−3 à +8 %) et c'est son seul poids (5,5 à 6 s) qui garde le total dans la tolérance malgré un chargement à −47 %.
- **L'init n'est pas stable dans la session.** Calibrée à 5,75–5,95 s (2 runs, tiède, début de session), elle vaut 5,53–6,00 s dans les essais tièdes (n = 10 par plage) mais 4,80–4,90 s dans les essais froids, lancés plus tard. L'état du cache des poids ne touche pas l'import de torch ; l'écart vient plus probablement de la charge variable de la machine. Davantage de runs de calibration en début de session ne l'aurait donc pas forcément corrigé : il faut une init mesurée près de l'essai, ou un worker déjà démarré (T-037).

**B avec le débit d'une autre session.** On remplace le débit du chargeur par celui de la passe CPU de la première session (`t048_ready_cpu_win11.json` : 1,72 Go/s à froid, 5,61 Go/s à tiède), le reste de l'estimation étant inchangé :

| Scénario | Débit B (même session → autre session) | Total B | Essais dans ±25 % | Plage de débits gardant B dans ±25 % |
| --- | --- | --- | --- | --- |
| Tiède full | 6,69 → 5,61 Go/s | −17,4 % | 10 / 10 | 2,00 à 8,26 Go/s |
| Tiède slo | 6,69 → 5,61 | −11,7 % | 10 / 10 | 1,87 à 20,3 |
| Tiède half | 6,69 → 5,61 | −14,8 % | 10 / 10 | 1,51 à 18,3 |
| Froid slo | 2,24 → 1,72 | +8,4 % | 3 / 3 | 1,29 à 5,21 |
| Froid full | 2,24 → 1,72 | +4,4 % | 3 / 3 | 1,28 à 3,44 |
| Froid revérif. slo | 6,69 → 5,61 | −0,1 % | 3 / 3 | ≥ 1,22 (pas de borne haute) |

Avec ce débit-là, B reste conforme, et la composante chargement à froid devient presque exacte (−1,2 % et −1,5 %), car 1,72 Go/s sans GPU est proche des 1,57 Go/s observés avec GPU. Mais c'est **un seul** autre point. Les médianes froides CPU des sessions non publiées du même jour (4,73 / 10,56 / 4,58 s sur 9,95 Go, soit 2,10 / 0,94 / 2,17 Go/s ; JSON non conservés) donnent un débit qui sort de la plage à froid dans un cas sur trois : 0,94 Go/s, mesuré pendant que d'autres agents chargeaient la machine, ferait surestimer B au-delà de +25 %. **La validité d'un débit historique pris d'une session à l'autre n'est donc pas démontrée** ; la conclusion se limite au débit observé dans la même session, et à un seul contrôle inter-sessions favorable.

## Trois sessions sur machine calme (18 décembre 2026)

[Rapport](t048_sessions_win11.json), produit par `bench/t048_sessions.py`. Critères publiés avant la mesure (commit `10a5d1a`). Chaque session est estimée avec les débits de la **précédente**, la première avec ceux du 11 décembre. Le PC était calme avant et après chaque session : CPU sous 6 %, GPU sous 9 %. Aucun essai froid suspect.

- **B** : débit du chargeur mesuré sans GPU.
- **C** : débit réel de `load_stage` vers le GPU, même scénario et même plage.

| Scénario | Mesuré, médiane par session (s) | B, pire écart total | B, chargement | C, pire écart total | C, chargement |
| --- | --- | ---: | ---: | ---: | ---: |
| Tiède, 15,2 Go | 10,58 / 10,66 / 10,41 | -23,1 % | -44,9 % | +4,0 % | +6,1 % |
| Tiède, 9,9 Go | 8,66 / 8,83 / 8,58 | -18,5 % | -44,6 % | +3,8 % | +8,0 % |
| Tiède, 7,6 Go | 7,87 / 8,02 / 7,80 | -15,8 % | -45,1 % | +3,2 % | +8,5 % |
| Froid, 9,9 Go | 11,82 / 12,05 / 11,69 | -18,0 % | -31,9 % | -1,9 % | -4,0 % |
| Froid, 15,2 Go | 15,03 / 15,23 / 14,94 | -19,6 % | -30,1 % | -1,1 % | -0,9 % |
| Froid avec SHA-256, 9,9 Go | 25,36 / 25,07 / 25,18 | -9,3 % | -44,2 % | -3,5 % | +2,4 % |

Les écarts portent sur les médianes. Le verdict exige en plus que l'essai le plus rapide et le plus lent restent à ±25 %.

- **C est conforme partout**, au total comme sur le chargement seul : l'accord ne vient pas d'erreurs qui se compensent. Le débit vieux de sept jours convenait encore.
- **B n'est pas conforme.** Le chargement est sous-estimé de 24 à 45 % et un essai tiède de 15,2 Go sort de la tolérance. La conformité 39/39 du 11 décembre tenait en partie à une init surestimée, absente ici.
- **SLO tenu** : 12,8 s au plus à froid pour 9,9 Go, 25,5 s avec la vérification SHA-256, pour 60 s autorisées.
- **Recommandation** : l'orchestrateur doit enregistrer le débit réel de chaque chargement par nœud, état de cache et plage, et non un débit de disque ou de chargeur sans GPU.

Limites : trois processus neufs successifs, sans redémarrage et le même jour. C suppose un historique pour la même plage, et n'est pas testée sur une plage jamais chargée. L'init reste calibrée au début de chaque session. Cinq essais tièdes et trois froids par scénario. La charge est relevée avant et après, pas pendant. Téléchargements non rejoués. Avast restait actif.

## Non évalué (motifs)

- SSD SATA : absent de l'hôte.
- Disque mécanique : il faut `--hdd-dir` et l'accord pour écrire environ 15 Go sur G: (USB 4 To, rotation non confirmée).
- Froid de H: elle-même : il faut une purge standby (admin) ou un redémarrage.
- LAN réel, seeding depuis un pair (§6.5.5) : second hôte (T-038). WAN : T-047.
- Ubuntu LTS (ADR-0005), affichage client et annulation (§6.5.6), chemin du worker intégré (T-037).
- Toute autre carte que la RTX 5090, et tout autre hôte.
- Init calibrée près de chaque essai (la calibration publiée : 2 runs en début de session).
