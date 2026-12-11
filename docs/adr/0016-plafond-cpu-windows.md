# ADR-0016 — Plafond CPU Windows : mécanisme et fenêtre de mesure (T-046)

- **Statut.** Accepté le 2026-12-11 : option B, décision de l'utilisateur. Le code livré
  (`p2pinfer.host_quota`) l'applique déjà ; `_WindowsJob.cpu_affinity = False` ne sert plus qu'à la
  comparaison des mécanismes dans `bench/t046_cpu_window.py`. Avant la décision, l'option B a été
  rejouée sur un second banc à 8 processeurs logiques (voir « Second banc » ci-dessous).
- **Contexte.** §5.5 exige un plafond CPU par worker. Le seuil de recette a été fixé avant la
  mesure : médiane ≤ plafond + 5 points sur des charges de 2 s, 16 fils. Avec le plafond dur seul
  (`JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | HARD_CAP`), un premier passage était en échec à 50 %
  (médiane 56,3 %) et un second en succès (53,6 %). Une revue a relevé deux problèmes : une seule
  série ne suffit pas, et la mesure partait du lancement du processus, si bien que le démarrage de
  Python entrait au dénominateur (biais favorable). La mesure part maintenant du signal de début de
  charge. 5 séries entrelacées ont été jouées (`bench/results/t046_cpu_window_windows11.json`,
  commit 776dc99, Ryzen 7 9800X3D, 16 processeurs logiques, Windows 11 10.0.26300, charge machine
  0,3 à 2,2 % avant chaque série, aucun autre processus Python).
- **Mécanisme observé.** Le plafond dur n'étale pas la charge : le job tourne à 100 % de la machine
  pendant environ 0,3 s, puis il est bloqué jusqu'à la fin d'une période de 0,595 s (médiane de
  chaque série, toutes entre 0,593 et 0,596 s). La part de 50 % est donc une moyenne sur la période.
  Une fenêtre qui s'ouvre au début de la charge commence en phase active : sur 2 s, elle couvre
  4 phases actives pour 3 phases bloquées. Le dépassement sur 2 s est **intrinsèque au plafond dur
  seul**, il ne vient pas du bruit de la machine.

  | 16 fils, part médiane (%) | Plafond dur seul | Plafond dur + affinité |
  | --- | --- | --- |
  | 50 %, 2 s : médianes des 5 séries | 57,0 – 58,7 (**fail** 5/5, seuil 55) | 49,7 – 49,8 (pass 5/5) |
  | 50 %, 2 s : max sur 150 essais | 60,6 | 50,3 |
  | 50 %, 10 s : médianes des 5 séries | 50,9 – 52,9 (pass) | 49,8 – 49,8 (pass) |
  | 25 %, 2 s : médianes des 5 séries | 26,0 – 26,2 (pass) | 24,9 – 25,0 (pass) |
  | 30 % (hors multiple de 100/16), 2 s | 31,1 – 31,4 (pass) | 30,5 – 30,6 (pass) |
  | 50 %, part max sur fenêtre glissante de 0,25 / 0,5 / 1 / 2 / 5 s (charges de 10 s) | 104 / 99 / 69 / 59 / 54 | 53 / 51 / 50 / 50 / 50 |
  | Débit, 50 %, 2 s (hachages/s) | 4 850 | 5 580 (+15 %) |
  | Débit, 25 %, 2 s (hachages/s) | 2 214 | 2 810 (+27 %) |

  Ligne « fenêtre glissante » : maximum, sur les 5 séries, de la part médiane par série (la série la plus
  défavorable) ; les séries 0 et 3 donnent 61 / 60 % sur 0,5 s et 1 s. Côté affinité, 52,7 % sur 0,25 s
  dépasse la borne k/cœurs = 50 % : écart attribué, sans preuve, à la granularité de l'échantillonnage.

  L'ancienne mesure (du lancement à la fin du processus) donnait 55,4 à 55,7 % là où la nouvelle
  donne 57,0 à 58,7 % : elle masquait environ 2 points.

- **Options.**
  - **A. Plafond dur seul, fenêtre de recette ≥ 10 s.** Aucun changement de code. Sur 10 s, les
    médianes vont de 50,9 à 52,9 % (pass). Les pics restent à 100 % de la machine pendant 0,3 s :
    l'hôte perd tous ses cœurs par à-coups (§5.5 : l'hôte garde la priorité). La fenêtre serait
    choisie après avoir vu l'échec à 2 s, et l'option ne corrige rien.
  - **B. Plafond dur + affinité du job (livré).** Le job est restreint à
    `k = ceil(% × cœurs / 100)` processeurs logiques (`JOB_OBJECT_LIMIT_AFFINITY`), un par cœur
    physique d'abord, en partant des cœurs les plus hauts ; le plafond dur reste actif au-dessus.
    La part instantanée est bornée par `k / cœurs`, d'où un dépassement inférieur à 100 / cœurs
    points. À 50 % et 25 % sur 16 processeurs logiques, la borne est exacte : plus aucune alternance
    n'est mesurée. Le seuil de 2 s, fixé d'avance, passe dans les 5 séries avec une dispersion entre
    séries de 0,05 point. Limites : (1) plusieurs workers confinés sur le même hôte prennent les mêmes
    cœurs hauts et se partagent alors ces cœurs (le plafond reste respecté, mais chaque worker reçoit
    moins que sa part). Il faudra des masques disjoints attribués par l'agent (T-055). (2) Au-delà
    de 64 processeurs logiques (plusieurs groupes), la création du job échoue avec `E_UNSUPPORTED`.
    (3) Sur une machine à peu de cœurs, la borne `100 / cœurs` est lâche (25 points sur 4 cœurs) ;
    le plafond dur reprend alors la main, avec son alternance.
  - **C. `JOB_OBJECT_CPU_RATE_CONTROL_MIN_MAX` (MaxRate).** Le noyau refuse MinRate = 0 (erreur 87),
    il faut MinRate ≥ 1. Essai exploratoire, 3 charges de 2 s à 50 % : 55,5 / 55,7 / 55,9 %, avec une
    alternance plus courte (≈ 0,3 s). Rien ne s'améliore par rapport à A. Option écartée, non jouée
    en séries.
  - **D. Pondération (`WEIGHT_BASED`).** Ce n'est pas un plafond : un job seul sur une machine
    inactive prend tout. Hors de §5.5.
- **Second banc (8 processeurs logiques).** Le même protocole a été rejoué sans changement de code
  ni de seuil (`bench/results/t046_cpu_window_windows11_8lp.json`, commit 4cd78d9, code propre,
  58 min, AMD Ryzen 3 5400U, 4 cœurs / 8 processeurs logiques, 7,3 Go, Windows 11 10.0.26300, 8 fils).
  Machine moins calme que le premier banc : charge de 14 à 27 % avant 6 des 10 séries, sans autre
  processus Python.

  | 8 fils, part médiane par série (%) | Plafond dur seul | Plafond dur + affinité |
  | --- | --- | --- |
  | 50 %, 2 s | 56,9 – 57,4 (**fail** 5/5) | 46,6 – 49,9 (pass 5/5) |
  | 50 %, 10 s | 50,5 – 51,1 (pass) | 46,0 – 49,9 (pass) |
  | 25 %, 2 s | 25,9 – 26,1 (pass) | 24,9 – 25,0 (pass) |
  | 30 %, 2 s (k = 3, borne 37,5 %) | 31,0 – 31,4 (pass) | 31,5 – 31,8 (pass) |
  | 50 %, part max sur fenêtre glissante de 0,25 / 1 / 2 / 5 s | 105 / 61 / 59 / 54 | 53 / 51 / 50 / 50 |
  | 30 %, part max sur fenêtre glissante de 0,25 / 1 / 2 / 5 s | 76 / 38 / 37 / 33 | 40 / 35 / 33 / 31 |
  | Période d'alternance (25 % / 50 % / 30 %) | 0,59 s / 0,59 s / 0,59 s | aucune / aucune / 0,59 s |
  | Débit à 50 %, 2 s (hachages/s) | 8 100 – 8 280 | 6 600 – 7 590 (≈ −8 %) |

  Lecture. Le défaut du plafond dur seul est reproduit à l'identique : même période, même échec à
  50 % sur 2 s. L'affinité le supprime quand le plafond est un multiple de 100 / cœurs (25 %, 50 %).
  À 30 %, la limite (3) se vérifie : k = 3 processeurs donnent une borne de 37,5 %, le plafond dur
  reprend la main avec son alternance, la médiane reste sous le seuil et le pic sur 0,25 s passe de
  76 à 40 %. Le débit est plus bas qu'avec le plafond dur seul, à l'inverse du premier banc : à 50 %,
  l'affinité prend un processeur logique par cœur physique (4 sur 4 cœurs), sans les jumeaux SMT.
  La médiane de 46,6 % (série 3) est sous le plafond : quelques charges ont été ralenties par
  l'activité de la machine, ce qui ne dépasse pas le quota. Recette CPU, RAM et arrêt sur ce banc :
  `bench/results/t046_quotas_windows11_8lp.json` (pass).
- **Recommandation.** B. Garder le seuil de 2 s fixé d'avance, mesuré depuis le début de la charge.
  Publier en plus la part maximale sur fenêtre glissante, pour caractériser les pics. Attribuer des
  masques disjoints aux workers d'un même hôte dans l'agent (T-055).
- **Vérification.** `py bench/t046_cpu_window.py --series 5` pour les deux mécanismes, en séries
  entrelacées. `py bench/t046_quota_recette.py --only cpu` pour la recette avec le mécanisme livré
  (`bench/results/t046_quotas_windows11_cpu.json`). Tests : `tests/test_host_quota.py` (choix des
  processeurs, topologie absente ou incohérente, refus au-delà de 64, affinité appliquée à
  l'enfant) et `tests/test_t046_report.py`.
