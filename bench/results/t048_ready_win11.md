# T-048 : estimations de mise en service (T_ready), témoin Windows 11

**Statut : partiel.** Cette passe ne mesure que le CPU, le disque et le réseau loopback. Les essais GPU (init CUDA, copie H2D, warm-up, T_ready de bout en bout, SLO de 60 s pour 10 Go) sont prêts dans le banc mais n'ont pas été lancés, parce que le GPU était pris par un autre banc. Le périmètre est un témoin Windows 11 : l'OS de référence reste Ubuntu LTS (ADR-0005). Le chemin mesuré est `bench/e2_cuda_qwen.load_stage`, c'est-à-dire safetensors en mmap puis `.to("cuda")` pageable tenseur par tenseur. Ce n'est pas le futur worker de T-037. Le téléchargement passe par un loopback bridé : ce n'est ni un LAN ni un WAN.

Résultat brut : [`t048_ready_cpu_win11.json`](t048_ready_cpu_win11.json), produit par `bench/t048_time_to_ready.py` au commit qui publie ce fichier. Estimateur : `src/p2pinfer/ready.py`.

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

## Résultats CPU / disque (plage slo, 9,95 Go)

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
- **Correction proposée** pour l'orchestrateur : estimer avec le **débit utile historique du chargeur sur ce nœud**, par état de cache. C'est ce que fait l'estimation B des essais GPU, à partir des médianes ci-dessus. Le débit de l'appareil doit rester une simple borne supérieure.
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

## Préparé, non mesuré : essais GPU

`py bench/t048_time_to_ready.py H:/LLM/models/Qwen/Qwen2.5-7B-Instruct --scratch D:/t048 --out bench/results/t048_ready_rtx5090_win11.json`

Chaque essai tourne dans un sous-processus `spawn` (CUDA froid) et est découpé en : spawn, imports, vérification facultative, init CUDA, `load_stage` (disque + H2D) et warm-up (forward de 16 identifiants synthétiques, synchronisé).

1. Sondes : H2D pageable sur 1 Gio, en sous-processus.
2. Calibration de l'init et du warm-up, 2 runs distincts par plage.
3. Tiède : N = 10 par plage.
4. Chaud (CHARGÉ) : 30 forwards de sonde, plus validation du premier forward contre le warm-up estimé.
5. Froid sur copie `/J` : N = 3 pour slo et full, puis slo avec revérification SHA contre E2.
6. Options : `--purge-standby` (admin), `--hdd-dir` (disque mécanique, environ 15 Go écrits).
7. Décomposition disque/H2D tenseur par tenseur. Elle est indicative, car la synchronisation la perturbe.
8. Contrôle du SLO de 10 Go ≤ 60 s.

Coût du run complet en écritures : environ 9 copies de 10 à 15 Go, soit environ 115 Go sur `--scratch`. Il faut au moins 40 Go libres.

## Non évalué (motifs)

- SSD SATA : absent de l'hôte.
- Disque mécanique : il faut `--hdd-dir` et l'accord pour écrire environ 15 Go sur G: (USB 4 To, rotation non confirmée).
- Froid de H: elle-même : il faut une purge standby (admin) ou un redémarrage.
- LAN réel, seeding depuis un pair (§6.5.5) : second hôte (T-038). WAN : T-047.
- Ubuntu LTS (ADR-0005), affichage client et annulation (§6.5.6), chemin du worker intégré (T-037).
- Tout ce qui demande le GPU (voir la section précédente).
