# Quotas de l'hôte et arrêt local (T-046)

Référence : CDC v8 §5.3 (arrêt local), §5.4 (sonde à 1 s), §5.5 (application des quotas), §16.5-6 (recette).
Le §5.5 pose qu'**un quota n'existe que si son application et ses limites sont documentées**. Cette page
remplit cette condition pour le cœur Python de référence (ADR-0001). Le code est dans
`src/p2pinfer/host_quota.py`, `src/p2pinfer/vram_arena.py` et `src/p2pinfer/worker.py`, les bancs dans
`bench/t046_quota_recette.py` et `bench/t046_vram_worker.py`, les résultats dans
`bench/results/t046_quotas_*.json` (schéma `schemas/t046-quota-report.schema.json`) et
`bench/results/t046_vram_worker_*.json`.

## Utilisation

```python
from p2pinfer.host_quota import QuotaSpec
from p2pinfer.worker import launch_worker

wp = launch_worker(seed, 0, n_layers, quota=QuotaSpec(cpu_percent=50, ram_bytes=4 << 30))
...
report = wp.local_stop()   # 4 étapes horodatées, voir plus bas
```

- `QuotaSpec(cpu_percent, ram_bytes, vram_bytes)` est validé strictement. Un booléen ou un type
  erroné donne `E_MALFORMED`. Une valeur hors bornes donne `E_LIMIT` : CPU dans [0,01 ; 100] % de la
  machine entière, RAM d'au moins 16 Mio, VRAM d'au moins 1 Mio.
- Un plafond demandé mais non applicable sur l'OS donne `E_UNSUPPORTED`. Il n'y a jamais de repli
  silencieux (§0.4).
- `quota=None` garde le comportement historique, sans confinement.
- `vram_bytes` n'est accepté que pour un worker CUDA Qwen M1 (`extra_args=["--qwen-m1", <dossier>]`
  ou les partitions signées de T-053, `["--qwen-partitions", <dossier>, "--manifest", …, "--trusted-keys", …]`),
  voir « Arène VRAM du worker CUDA ». Le worker de développement tourne sur CPU : un `vram_bytes` y est
  refusé (`E_UNSUPPORTED`), au lancement comme dans `StageWorker`.
- Sous Windows, un `vram_bytes` avec `ram_bytes` exige `ram_bytes ≥ RAM hôte du worker M1 (12 Gio) +
  vram_bytes + marge de contexte CUDA (1 Gio)`, sinon `E_LIMIT` avant tout lancement (imputation WDDM
  de la VRAM au commit du job, mesurée plus bas).

```python
quota = QuotaSpec(ram_bytes=28 << 30, vram_bytes=15 << 30)
wp = launch_worker(0, 0, 28, quota=quota, extra_args=["--qwen-m1", "H:/LLM/models/Qwen/Qwen2.5-7B-Instruct"])
wp.ready["vram"]   # arène : borne, octets chargés, capacité KV, état de la sonde
```

## Mécanismes et limites connues

| Ressource | Windows | Linux | Limite connue |
| --- | --- | --- | --- |
| CPU | Job Object, `JOB_OBJECT_CPU_RATE_CONTROL_ENABLE \| HARD_CAP`, `CpuRate = % × 100`, plus l'affinité du job (`JOB_OBJECT_LIMIT_AFFINITY`) sur `k = ceil(% × cœurs / 100)` processeurs logiques, un par cœur physique d'abord, en partant des cœurs les plus hauts ([ADR-0016](adr/0016-plafond-cpu-windows.md), proposé) | cgroup v2 `cpu.max = ceil(% × cœurs × 100 ms) 100 ms` | Contrôle par conteneur, sans garantie de latence. Windows : le plafond dur seul alterne ≈ 0,3 s à 100 % et ≈ 0,3 s bloqué. L'affinité borne la part instantanée à `k / cœurs`, donc le dépassement reste sous 100 / cœurs points. Lancés par `launch_worker`, les workers confinés d'un même hôte prennent les mêmes cœurs ; l'[agent Rust](#agent-rust-t-055) leur attribue des masques disjoints. Au-delà de 64 processeurs logiques : `E_UNSUPPORTED`. |
| RAM | Job Object, `JOB_OBJECT_LIMIT_JOB_MEMORY` (mémoire engagée du job) | `memory.max`, `memory.swap.max = 0`, `memory.oom.group = 1` | Windows : l'allocation échoue (`MemoryError`), le processus n'est pas tué. Le pic du job dépasse légèrement le plafond (≈ 1,5 %, charges hors commit). Sous WDDM, la VRAM allouée par le processus est imputée 1:1 au commit du job (mesuré : pente 1,002), plus ≈ 0,58 Go de contexte CUDA : `ram_bytes` borne donc RAM + VRAM et doit être dimensionné en conséquence. Linux : le worker est tué en premier (OOM du cgroup) ; `memory.high` n'est pas utilisé ; le cache de pages du cgroup est compté. |
| VRAM | Arène par worker CUDA (`VramArena`) : validation avant les poids, borne de l'allocateur (`set_per_process_memory_fraction`), baux KV d'admission (`VramGuard`, `host_budget` avec réserve d'affichage), sonde de pression à 1 s | Idem | Aucun quota matériel par processus sur GPU grand public. Le contexte CUDA et le workspace cuBLAS échappent à la borne de l'allocateur. Sous WDDM, la VRAM par PID est souvent `[N/A]` : la part propre est alors estimée par les baux, et l'état le déclare (`own_source = "leases"`). |
| Arrêt | Drainage du worker, puis `TerminateJobObject` ; `KILL_ON_JOB_CLOSE` si le parent meurt | Drainage, puis `cgroup.kill` | Aucune durée de libération n'est garantie (§5.3) : on publie la distribution mesurée. |

Ces mécanismes s'appliquent aussi aux descendants du worker : les enfants héritent du job ou du cgroup.

### Windows

- Le processus est créé suspendu (`CREATE_SUSPENDED`), rattaché au job, puis repris (`NtResumeProcess`).
  Aucun code du worker ne s'exécute hors du job.
- Les jobs imbriqués (Windows 8 et suivants) sont admis : le banc tourne lui-même dans le job d'un terminal.
- Les paramètres TDR ne sont jamais lus ni modifiés (§5.5).

### Linux (cgroup v2)

- Il faut un cgroup **délégué** contenant les contrôleurs `cpu`, `memory` et `pids`. Pour un utilisateur
  non privilégié sous systemd :

  ```sh
  systemd-run --user --scope -p Delegate=yes python3 ...
  ```

  `-p MemoryMax` sur un scope simple **ne suffit pas** : constaté sous WSL2, `memory.max` y restait à `max`.
  Le contrôleur `cpu` n'est pas non plus délégué par défaut à `app.slice`.
- La racine par défaut est le cgroup courant (`/proc/self/cgroup`). Un autre chemin peut être passé
  (`cgroup_root=`).
- Règle cgroup v2 « pas de processus internes » : le processus courant est d'abord déplacé dans
  `<racine>/p2pinfer-supervisor`, puis les contrôleurs sont activés. Chaque worker reçoit un
  sous-cgroup `p2pinfer-worker-<pid>-<n>`.
- Le PID est placé dans le cgroup par `preexec_fn`, avant `exec`.
- Les valeurs écrites sont relues : une écriture non appliquée donne `E_UNSUPPORTED`.
- Le noyau doit être au moins en 5.14 pour `cgroup.kill`, et en 5.19 pour `memory.peak`.

### VRAM (`VramGuard`)

- Budget : `host_budget(total, quota, committed)`, soit `min(total − max(1 Gio, 10 %), quota) − engagements`.
  Sur la RTX 5090 (32 607 Mio), la réserve vaut 3 419 091 764 o (≈ 3,18 Gio).
- Une session n'est admise que si son bail tient dans le budget et qu'il n'y a pas de pression. Sinon,
  le refus `E_NO_CAPACITY` tombe avant toute allocation.
- Pression : la VRAM utilisée hors du worker (`total − libre − propre`) dépasse
  `réserve + engagements`. La pression est levée avec une hystérésis de 256 Mio.
- À l'entrée en pression, le garde évince les sessions retenues puis appelle `on_pressure`
  (ex. `torch.cuda.empty_cache`).
- Une sonde en échec ou incohérente compte comme une pression : le garde n'admet jamais à l'aveugle.
- Sondes disponibles : `nvidia_smi_probe`, sans dépendance, et `torch_probe`. La sonde est injectable,
  ce qui permet les tests sans GPU.

### Arène VRAM du worker CUDA (`VramArena`, CDC §5.5)

`launch_worker(quota=QuotaSpec(vram_bytes=...), extra_args=["--qwen-m1", ...])` transmet
`--vram-bytes` au worker. `StageWorker` applique l'arène en trois temps, sur le profil local épinglé
comme sur les partitions signées (`--qwen-partitions`, arène posée après la vérification du manifeste
et des clés, avant les poids ; chemin testé sans GPU, non recetté sur GPU) :

1. **Avant les poids** (`VramArena.for_m1_cuda`) : l'arène doit tenir dans la VRAM utile
   (totale − réserve d'affichage) et contenir les poids de la partition, calculés depuis la
   configuration épinglée (`m1_stage_weight_bytes`, écart < 1 Mio aux shards publiés). Sinon
   `E_NO_CAPACITY` sans charger un seul poids. L'allocateur PyTorch est ensuite borné à l'arène
   (`cap_torch_allocator`, `set_per_process_memory_fraction`) ; une allocation au-delà lève
   `OutOfMemoryError`, convertie en `E_NO_CAPACITY` par le moteur.
2. **Après chargement** : capacité KV = arène − mémoire réservée par l'allocateur. Le moteur est
   enveloppé (`VramBoundedEngine`) : chaque `kv_reserve` prend d'abord un bail `VramGuard` de
   `m1_kv_bytes(couches, contexte)` octets. Un bail qui dépasserait l'arène est refusé
   (`E_NO_CAPACITY`) avant allocation ; un échec du moteur rend le bail ; `kv_release` le rend.
3. **En service** : `VramGuard` sonde `nvidia-smi` toutes les secondes. La part propre vaut la
   mémoire réservée par l'allocateur plus le contexte CUDA du worker, mesuré à sa création
   (`nvidia-smi` avant/après, borné à 1 Gio ; 0,45 Gio mesuré sur la RTX 5090). Sous pression
   externe, les nouvelles admissions sont refusées (`E_NO_CAPACITY`) et le cache de l'allocateur
   est vidé. Sans `nvidia-smi`, la sonde `torch.cuda.mem_get_info` est utilisée sans correction de
   contexte (plus stricte) et `context_source = "unmeasured"` le déclare.

La ligne `ready` du worker porte le rapport de l'arène (`WorkerProcess.ready["vram"]`) : octets,
fraction d'allocateur, capacité KV, état de la sonde, sans contenu de session.

Limites : le contexte CUDA et le workspace cuBLAS échappent à la borne de l'allocateur ; les
activations transitoires d'un forward ne prennent pas de bail (un dépassement lève
`OutOfMemoryError` sous la borne, converti en `E_NO_CAPACITY`) : l'arène doit prévoir leur marge
(le banc réserve 320 Mio au-delà d'une session pleine). La RAM hôte d'un worker M1 (12 Gio) est une
constante mesurée et arrondie (pic du job − VRAM chargée − contexte ≈ 9,2 Gio), pas une borne prouvée.

## Arrêt local en quatre étapes (§5.3)

`WorkerProcess.local_stop()` envoie `drain` sur l'entrée standard du worker. Le worker
(`StageWorker.drain`) exécute les étapes 1 à 3 et répond `{"event":"drained", ...}`. Cette réponse ne
contient que des durées, des compteurs et des codes d'erreur. Le parent exécute ensuite l'étape 4.

1. `close_admissions` : l'écoute est fermée et les nouveaux liens et `SESSION_OPEN` sont refusés
   (`E_NO_CAPACITY`).
2. `cancel_compute` : les forwards sont interrompus (`engine.cancel`), les liens fermés, puis le worker
   attend la fin des fils. Le KV des sessions est rendu à la fermeture de chaque lien.
3. `release_allocations` : le worker vérifie les baux du plan et le KV restant, lance `gc` puis
   `torch.cuda.empty_cache`, seulement si un contexte CUDA existe. Il échoue explicitement si du KV
   reste réservé.
4. `destroy_gpu_context` : le parent termine tout le conteneur (job ou cgroup), donc le processus et
   son contexte GPU.

Une étape en échec est consignée et n'empêche pas les suivantes : la destruction a lieu même si le
drainage n'a pas répondu. La fin de stdin garde l'arrêt dur historique. Une commande inconnue est
refusée (`E_MALFORMED`).

## Résultats (seuils fixés avant la mesure)

Seuils :

- CPU : médiane ≤ plafond + 5 points.
- RAM, Windows : `MemoryError` à chaque essai et pic ≤ plafond × 1,05.
- RAM, Linux : `oom_kill ≥ 1` à chaque essai et `memory.peak` ≤ plafond.
- Dans tous les cas, un processus frère survit (le parent est le banc lui-même : sa survie n'est pas
  une mesure, et le champ constant `parent_alive` a été retiré du rapport).

La tolérance RAM Windows de 5 % a été fixée après un essai préliminaire à 256 Mio, qui montrait un
dépassement d'environ 7 Mio. Elle est restée inchangée pendant la recette publiée.

Windows : passage complet du 2026-12-11 avec `--gpu --qwen-m1` (commit 4f15aef, code propre), GPU
vérifié libre (`nvidia-smi` : aucun processus « C », VRAM du bureau sous la réserve d'affichage moins
384 Mio pendant 5 s). VRAM (b), (c) et l'arrêt local sont rejoués dans un **worker CUDA Qwen M1 réel**
lancé par `launch_worker` (partition [0, 28), quota `vram_bytes` = poids + une session de 4096 + 320 Mio
= 15,80 Go, `ram_bytes` = plancher Windows 29,76 Go). La ligne « arène refusée sous les poids » vient
de `bench/t046_vram_worker.py` (commit e896af0).

Passages écartés, consignés :

- un banc T-048 chargeait le GPU en même temps (VRAM libre faussée) ;
- un autre processus occupait ≈ 29 Gio de VRAM : l'arène a refusé la première session pour pression
  (`E_NO_CAPACITY`), comportement attendu ;
- deux passages `--qwen-m1` de ce jour : le bureau Windows (Steam, Discord, un jeu, LM Studio, listés
  « C+G ») occupait entre 3,0 et 8,5 Gio, au-dessus de la réserve d'affichage (3,26 Gio). Le worker
  M1 est alors resté en pression dès son démarrage et a refusé toute admission (`E_NO_CAPACITY`), ce
  qui est le comportement voulu (§5.5) mais ne mesure ni (b) ni (c). Le pré-contrôle du banc refuse
  désormais de lancer la recette M1 dans cet état (`not_evaluated`, raison publiée). Le premier de
  ces passages s'est arrêté sur une exception non rattrapée ; le banc distingue désormais un refus
  d'arène (`E_NO_CAPACITY:arena`) d'un refus pour pression (`E_NO_CAPACITY:pressure`) et publie les
  réessais dus à la pression (0 dans le passage publié) ;
- `bench/t046_vram_worker.py` jugeait le GPU libre à tort : le champ `type` de
  `--query-compute-apps` est refusé par le pilote 621, la sortie était vide. `gpu_busy()` lit
  désormais le tableau texte de `nvidia-smi`.

| Scénario | Windows 11 natif (10.0.26300) | Linux sous WSL2 (6.18.58.1) |
| --- | --- | --- |
| CPU témoin sans plafond, 30 × 2 s, 16 fils | médiane 98,8 %, p95 99,3 % ¹ | médiane 90,4 %, p95 95,2 % ² |
| CPU plafond 25 %, 30 × 2 s | **pass** : médiane 24,9 %, p95 25,1 %, max 25,1 % ¹ | **pass** : médiane 24,8 %, max 25,5 % ² |
| CPU plafond 50 %, 30 × 2 s | **pass** : médiane 49,8 %, p95 50,1 %, max 50,2 % ¹ ; 5 séries : voir ci-dessous | **pass** : médiane 49,2 %, max 51,1 % ² |
| CPU plafond 25 % et 50 %, 5 × 10 s | **pass** : médianes 24,95 % et 49,9 % ¹ | **pass** : 50 % : médiane 49,8 % ² |
| RAM plafond 512 Mio, 10 essais | **pass** : `MemoryError` 10/10, pic 545,1 Mo (+1,5 %) | **pass** : OOM 10/10, `memory.peak` = 512 Mio |
| VRAM (a) refus avant allocation | **pass** : `E_NO_CAPACITY`, aucun contexte CUDA | **pass** |
| VRAM (d) réserve d'affichage | **pass** : 3 419 091 764 o | **pass** |
| VRAM imputée au commit du job (WDDM), 5 essais | **pass** (caractérisation) : pente 1,002 octet de commit par octet device ; contexte CUDA +0,58 Go ; 1 Gio device refusé sous plafond RAM 2 Gio | sans objet |
| VRAM worker CUDA M1 (0-28) via `launch_worker`, arène refusée sous les poids | **pass** : `E_NO_CAPACITY` en 3,0 s, avant chargement | non évalué : torch absent |
| VRAM (b) arène bornée dans le worker M1, 10 essais | **pass** : seconde session refusée par l'arène (`E_NO_CAPACITY:arena`) 10/10, réadmise après libération 10/10, worker vivant ; chargé 15,41 Go ≤ arène 15,80 Go ; KV rendu au drain (0 o) | non évalué : torch absent |
| VRAM (c) pression externe sur le worker M1, 10 essais (processus CUDA séparé, réserve + 1 Gio) | **pass** : refus pour pression médiane 0,44 s, max 0,79 s (seuil 2,5 s), 10/10 ; admission rétablie 10/10 (médiane 1,06 s, max 1,09 s) ; worker vivant | non évalué : torch absent |
| Plancher RAM Windows du worker M1 (`ram_bytes` = 12 Gio + arène + 1 Gio) | **pass** : chargé et servi sous le plancher exact, pic du job 25,75 Go < 29,76 Go | sans objet |
| Arrêt local, 30 essais en charge, sous job, worker de dev + détenteur CUDA de 1 Gio dans le conteneur | **pass** : 30/30 complets, 0 orphelin, port fermé 30/30, VRAM libre revenue à sa valeur initiale 30/30 (écart 0) | non évalué : torch absent |
| Arrêt local d'un worker CUDA Qwen M1 [0, 28) sous quota, 10 essais en génération continue | **pass** : 10/10 complets, génération en cours à l'arrêt 10/10, 0 orphelin, port fermé 10/10, KV réservé après drain 0 o, VRAM libre revenue à l'avant-lancement 10/10 (écart 0, en 0,05 s) | non évalué : torch absent |

¹ Recette CPU rejouée avec le mécanisme livré (plafond dur + affinité) et la mesure corrigée,
fenêtre ouverte au signal de début de charge de l'enfant : `bench/results/t046_quotas_windows11_cpu.json`
(commit 776dc99, code propre, aucun autre processus Python). Les lignes CPU de
`t046_quotas_windows11_rtx5090.json` sont remplacées : elles mesuraient le plafond dur seul, depuis le
lancement du processus. Les autres lignes Windows de ce fichier (RAM, VRAM, arrêt) ont été mesurées
avant l'ajout de l'affinité. RAM et arrêt sans GPU ont été rejoués ensuite sous le mécanisme livré
(`job_object_cpu_rate_hard_cap+affinity`, commit bdae8d5, code propre) :
`bench/results/t046_quotas_windows11_ram_stop.json` (`--only ram,stop`, sans `--gpu`). RAM 512 Mio :
**pass**, `MemoryError` 10/10, pic 545,1 Mo. Arrêt local du worker de dev sous quota (50 % CPU, 4 Gio),
30 essais en charge : **pass**, 30/30 complets, 0 orphelin, port fermé 30/30, total médian 75,5 ms
(p95 77,8 ms) ; sans détenteur CUDA, la VRAM rendue n'y est pas mesurée. Le worker CUDA M1 n'a pas été
rejoué sous le nouveau mécanisme.
² Passage WSL2 antérieur, mesure depuis le lancement du processus (biais favorable, voir ci-dessous) ;
cgroup v2, inchangé.

### Plafond CPU Windows : séries indépendantes

`bench/t046_cpu_window.py --series 5` (commit 776dc99, code propre, 58 min). Chaque série rejoue
30 charges de 2 s et 5 charges de 10 s par plafond. Les deux mécanismes sont entrelacés, série
par série. La charge machine avant chaque série était de 0,3 à 2,2 %, sans aucun autre processus
Python. Le critère (médiane ≤ plafond + 5 points) est inchangé ; il est exigé **dans chaque série**.
Résultat : `bench/results/t046_cpu_window_windows11.json`, analyse et options dans
[ADR-0016](adr/0016-plafond-cpu-windows.md).

| Part médiane par série (%), min – max des 5 séries | Plafond dur seul | Plafond dur + affinité (livré) |
| --- | --- | --- |
| 50 %, 2 s | 57,0 – 58,7 : **fail** dans 5 séries sur 5 | 49,7 – 49,8 : pass 5/5 (écart entre séries 0,05) |
| 50 %, 10 s | 50,9 – 52,9 : pass | 49,8 – 49,8 : pass |
| 25 %, 2 s | 26,0 – 26,2 : pass | 24,9 – 25,0 : pass |
| 30 %, 2 s (hors multiple de 100 / 16) | 31,1 – 31,4 : pass | 30,5 – 30,6 : pass |
| 50 %, part max sur fenêtre glissante de 0,25 / 1 / 2 / 5 s | 104 / 69 / 59 / 54 | 53 / 50 / 50 / 50 |
| Période d'alternance (phase bloquée ≥ 50 ms) | 0,593 – 0,596 s | aucune |
| Débit à 50 %, 2 s | 4 850 hachages/s | 5 580 hachages/s (+15 %) |

Second banc Windows 11, 8 processeurs logiques (AMD Ryzen 3 5400U, 4 cœurs, 7,3 Go, sans GPU
NVIDIA), même protocole, commit 4cd78d9, code propre, 58 min :
`bench/results/t046_cpu_window_windows11_8lp.json`. Avant 6 séries sur 10, la machine était chargée
de 14 à 27 %, sans autre processus Python.

| Part médiane par série (%), 8 processeurs logiques | Plafond dur seul | Plafond dur + affinité (livré) |
| --- | --- | --- |
| 50 %, 2 s | 56,9 – 57,4 : **fail** dans 5 séries sur 5 | 46,6 – 49,9 : pass 5/5 |
| 50 %, 10 s | 50,5 – 51,1 : pass | 46,0 – 49,9 : pass |
| 25 %, 2 s | 25,9 – 26,1 : pass | 24,9 – 25,0 : pass |
| 30 %, 2 s (k = 3, borne 37,5 %) | 31,0 – 31,4 : pass | 31,5 – 31,8 : pass, alternance de 0,59 s conservée |
| 50 %, part max sur fenêtre glissante de 0,25 / 1 / 2 / 5 s | 105 / 61 / 59 / 54 | 53 / 51 / 50 / 50 |
| Débit à 50 %, 2 s | 8 100 – 8 280 hachages/s | 6 600 – 7 590 hachages/s (≈ −8 %) |

Sur ce banc, la recette `--only cpu,ram,stop` passe aussi
(`bench/results/t046_quotas_windows11_8lp.json`) :

- CPU sur 2 s : médiane 24,9 % pour un plafond de 25 % et 49,9 % pour 50 %.
- CPU sur 10 s : 24,9 % et 49,9 %.
- RAM 512 Mio : `MemoryError` 10/10, pic de 518,6 Mio.
- Arrêt local : 30/30 complets, 0 orphelin, port fermé 30/30, total médian de 125,5 ms (p95 127,9 ms).

Ce second banc confirme la limite (3) de l'ADR-0016. Quand le plafond n'est pas un multiple de
100 / cœurs, le plafond dur reprend la main au-dessus de k / cœurs. La médiane reste sous le seuil.
Le débit baisse parce que l'affinité prend un processeur par cœur physique, sans les jumeaux SMT.

L'ancienne fenêtre, ouverte au lancement du processus, donnait 55,4 à 55,7 % pour le plafond dur
seul à 50 % sur 2 s, contre 57,0 à 58,7 % avec la fenêtre corrigée. Le démarrage de Python masquait
donc environ 2 points. Les deux passages publiés plus tôt (56,3 % en fail, 53,6 % en pass)
mesuraient ce même mécanisme avec la fenêtre biaisée.

Durées de l'arrêt local sous Windows, avec un détenteur de contexte CUDA (1 Gio) dans le conteneur et un
quota RAM de 8 Gio, élargi pour cette raison (imputation WDDM ci-dessus). Médiane / p95, en ms :

| Étape | Médiane | p95 |
| --- | --- | --- |
| 1. Fermer les admissions | 0,04 | 0,06 |
| 2. Annuler les calculs | 0,50 | 0,61 |
| 3. Libérer les allocations | 41,2 | 46,0 |
| 4. Détruire le conteneur (processus et contexte CUDA) | 36,5 | 38,6 |
| Total | 79,0 | 83,5 |

Durées de l'arrêt local d'un worker CUDA Qwen M1 portant ses poids (15,4 Go chargés, quota VRAM et RAM,
génération continue au moment de l'arrêt), 10 essais. Médiane / p95, en ms :

| Étape | Médiane | p95 |
| --- | --- | --- |
| 1. Fermer les admissions | 0,07 | 0,13 |
| 2. Annuler les calculs (pas de décodage en cours interrompu) | 24,9 | 42,5 |
| 3. Libérer les allocations (KV, cache de l'allocateur) | 71,4 | 77,9 |
| 4. Détruire le conteneur (processus, contexte CUDA, 15,4 Go de poids) | 138,3 | 143,8 |
| Total | 236,4 | 256,9 |

Lecture :

- Sous Windows, le plafond dur seul alterne une phase à 100 % (≈ 0,3 s) et une phase bloquée
  jusqu'à la fin d'une période de 0,595 s. Une fenêtre de 2 s ouverte au début de la charge couvre
  4 phases actives pour 3 bloquées. Le dépassement à 50 % (57 à 59 %) est donc intrinsèque à ce
  mécanisme, il ne vient pas du bruit. L'affinité du job sur `ceil(% × cœurs)` processeurs supprime
  l'alternance quand le plafond est un multiple de 100 / cœurs (25 %, 50 % sur 16 processeurs). Elle
  la réduit sinon : 30 % donne 30,5 % sur 16 processeurs et 31,6 % sur 8. Le seuil de 2 s, fixé
  d'avance, n'a pas été changé. L'utilisateur a retenu ce mécanisme, l'option B
  ([ADR-0016](adr/0016-plafond-cpu-windows.md), accepté).
- L'étape 3 est dominée par `gc.collect()`.
- Ces durées ne valent pas promesse (§5.3). L'étape 4 inclut la destruction du contexte CUDA par le
  pilote ; avec les poids M1, elle passe de 36 à 138 ms (médiane) et la VRAM est rendue dès la
  première sonde après l'arrêt.
- La détection de pression suppose un bureau sous la réserve d'affichage (10 %, 3,26 Gio ici). Ce
  banc l'a dépassée pendant plus d'une heure avec des applications de bureau ordinaires : un worker
  sous quota y refuse alors toute admission. C'est conforme à §5.5 (l'hôte garde la priorité), mais
  la réserve de 10 % est petite pour un poste de jeu ou de travail chargé.

### Non évalué, avec la raison

- **Arène VRAM d'un worker partiel sur GPU** : une partition partielle exige un second worker pour
  le reste des couches. Sur le même GPU, la sonde du premier compte la VRAM du second comme externe
  (aucune VRAM « engagée » n'est déclarée entre workers d'un même hôte, `committed = 0`) : il resterait
  en pression permanente. La recette GPU porte donc sur la partition complète [0, 28) ; les partitions
  partielles ne sont couvertes que par les tests sans GPU. Le déclarer exige une API (`committed`
  transmis au worker), hors de cette tâche.
- **VRAM et arrêt sous WSL2** : torch est absent de WSL, et rien n'a été installé.
- **Ubuntu LTS natif** (OS de référence, ADR-0005) : les résultats WSL2 ne valent **pas** recette Linux.
  Sous WSL2, le GPU est paravirtualisé (dxgkrnl) et la gestion mémoire et OOM n'est pas celle d'un
  hôte natif.
- **Autres versions de Windows** : non mesurées.
- **macOS** : hors périmètre CUDA.
- **Quotas réseau et température** (§16.5-6) : hors du libellé de T-046.

## Reproduire

```sh
py -m pytest -q tests/test_host_quota.py tests/test_worker_local_stop.py tests/test_t046_report.py tests/test_vram_arena.py
py bench/t046_quota_recette.py                    # Windows, sans GPU
py bench/t046_quota_recette.py --only cpu --out bench/results/t046_quotas_windows11_cpu.json
py bench/t046_quota_recette.py --only ram,stop --out bench/results/t046_quotas_windows11_ram_stop.json
py bench/t046_cpu_window.py --series 5 --out bench/results/t046_cpu_window_windows11.json   # Windows
py bench/t046_cpu_window.py --series 5 --out bench/results/t046_cpu_window_windows11_8lp.json   # second banc, 8 processeurs logiques
py bench/t046_quota_recette.py --only cpu,ram,stop --out bench/results/t046_quotas_windows11_8lp.json
py bench/t046_quota_recette.py --gpu              # + VRAM (b), (c), arrêt avec contexte CUDA (GPU libre)
py bench/t046_quota_recette.py --gpu --qwen-m1 <poids M1>   # VRAM (b), (c) et arrêt sur un worker M1 réel
py bench/t046_vram_worker.py <poids M1> --repeats 10 --out bench/results/t046_vram_worker_<os>.json  # GPU libre
P2P_GPU_TESTS=1 py -m pytest -q tests/test_vram_arena_gpu.py
systemd-run --user --scope -p Delegate=yes python3 bench/t046_quota_recette.py   # Linux
```

Sous WSL, quand git n'est pas disponible, le commit mesuré se passe par
`P2P_GIT_COMMIT=<sha>` (avec `-E P2P_GIT_COMMIT=<sha>` pour `systemd-run`). Les tests cgroup réels
sont ignorés sans cgroup délégué. Les tests CUDA exigent `P2P_GPU_TESTS=1`.

## Agent Rust (T-055)

`p2pinfer-agent supervise` applique les mêmes plafonds CPU et RAM et le même arrêt en quatre étapes
que `p2pinfer.host_quota`, sans changer le worker ni son protocole. Commandes et réponses :
[agent/README.md](../agent/README.md). Les conversions (`CpuRate`, `cpu.max`, masques, bornes, codes de
refus) sont vérifiées des deux côtés sur `tests/data/agent_quota_vectors.json`. Un seul écart connu : un
nombre d'octets entier hors de 64 bits, ou écrit `-0`, est refusé en `E_MALFORMED` au lieu de `E_LIMIT`.

**Processeurs disjoints (Windows).** L'agent tient le registre des processeurs logiques occupés et
donne à chaque worker `k = ceil(% × cœurs / 100)` processeurs libres. Il prend un processeur par cœur
physique avant les jumeaux SMT, d'abord dans les cœurs qu'aucun autre worker n'utilise, puis en partant
des cœurs les plus hauts. Seul sur l'hôte, un worker reçoit donc le même masque qu'en Python. Les
processeurs ne sont rendus que lorsque le job ne compte plus aucun processus. Conséquences :

- Faute de `k` processeurs libres, le lancement est refusé (`E_NO_CAPACITY`). La somme des plafonds ne
  suffit pas à prévoir ce refus : trois workers à 30 % sur 8 processeurs en demandent 9.
- Un worker sans plafond CPU et un worker confiné s'excluent. Plusieurs workers sans plafond
  peuvent coexister.
- Un plafond qui couvre tous les processeurs (100 %, ou 99 % sur 8) réserve la machine entière.
- Un verrou nommé refuse un second agent sur le même hôte (`E_INVALID_STATE`). Les workers lancés
  directement par `launch_worker` ignorent ce registre.

Sous Linux, `cpu.max` borne chaque worker sans lui réserver de processeurs. L'agent n'y tient donc pas
de registre et ne limite pas la somme des plafonds.

**Conteneur systématique.** Même sans quota, un worker tourne dans un job ou un cgroup, pour que l'arrêt
atteigne ses descendants. Sous Linux, l'agent exige donc toujours un cgroup délégué.

**Mort de l'agent.** Sous Windows, la fermeture du job détruit tout. L'agent se place aussi lui-même
dans un job : tué entre la création d'un worker et son rattachement, il ne laisse pas de processus
suspendu hors job. Cette fenêtre dure des secondes quand un antivirus analyse un exécutable neuf ; sans
ce job, 6 essais sur 6 laissaient un orphelin, et 0 sur 6 avec (`launch_worker` garde cette fenêtre).
Le noyau Linux n'offre pas d'équivalent : un processus gardien, lancé par l'agent, détruit les cgroups
de workers et leurs sous-cgroups quand l'agent disparaît. Il les tue tous avant d'en supprimer un seul.
Si le gardien est tué en premier, seul un worker qui lit son entrée standard s'arrête.

**Arrêt.** Chaque worker a son fil dans l'agent. Un worker figé est détruit au bout de son délai de
drainage (30 s par défaut, 5 s quand l'entrée standard de l'agent se ferme) sans retarder les autres.
L'étape 4 a toujours lieu et n'est réussie que si le conteneur est constaté vide en moins de 10 s.
Sinon `released` vaut `false`, les processeurs restent réservés et `stop` peut être renvoyé. Si l'arrêt
général dépasse tous ces délais, l'agent se termine de force, ce qui détruit les conteneurs. Cela vaut aussi
pour un client qui ne lit plus les réponses : la fin de l'entrée standard et `shutdown` restent vus. Tant que
ce client bloque l'agent, les commandes au-delà de 64 en attente sont jetées après 2 s, puis leur nombre est
rendu par un refus `E_BACKPRESSURE`. `complete` est plus strict qu'en Python : il exige aussi que le worker
déclare son propre drainage complet, avec 0 session et 0 octet de KV.

**VRAM.** L'agent contrôle le plancher RAM de Windows puis transmet `--vram-bytes` ; l'arène et sa sonde
restent dans le worker. Ce chemin n'a pas été essayé sur GPU avec l'agent.

Ce confinement borne des ressources. Il n'isole pas un worker hostile : sous Linux, un processus du
même utilisateur peut quitter son cgroup. `stop` tue alors encore le worker lui-même, mais pas les
descendants qui ont quitté le cgroup ; et à la mort brutale de l'agent, le gardien n'atteint aucun processus
échappé. Les autres OS sont refusés (`E_UNSUPPORTED`).

Recette : `bench/t055_agent_quota.py`, critères de T-046 fixés avant la mesure, une à deux minutes par
OS. Sous WSL2, où torch est absent, elle emploie un faux worker qui parle le même protocole, et ne vaut
pas recette d'un Linux natif. Le banc refuse un binaire plus ancien que les sources de l'agent.

Passage du 19 décembre 2026, commit `395a8c9`, Ryzen 7 9800X3D, 16 processeurs logiques. Rapports
[Windows 11](../bench/results/t055_agent_quota_windows11.json) et [WSL2](../bench/results/t055_agent_quota_wsl2.json),
six scénarios réussis sur chaque OS.

| Mesure | Windows 11, vrai worker | WSL2, faux worker |
| --- | --- | --- |
| Part CPU médiane sur 2 s, plafond 25 % (5 essais) | 24,6 % | 25,2 % |
| Part CPU médiane sur 2 s, plafond 50 % (5 essais) | 49,6 % | 50,2 % |
| Deux workers simultanés à 25 % (3 essais) | 24,8 % et 24,7 %, masques `0x5500` et `0x55` | 25,3 % et 25,1 % |
| Dépassement RAM (5 essais) | `MemoryError`, worker vivant, pic à +0,25 % | worker tué par l'OOM du cgroup, pic au plafond |
| Arrêt local sous charge (5 essais) | 79 ms en médiane, 80 ms au plus, KV à 0 | 1,5 ms, sans KV ni calcul réels |
| Agent tué sous charge (3 essais) | 0 orphelin | 0 orphelin |

La machine Windows était chargée à 24 % juste avant ce passage : ce n'est pas une mesure au repos. Le palier
d'allocation RAM de 64 Mio, celui de T-046, a été repris après un premier essai à 256 Mio dont le pic
atteignait 4,9 % au-dessus du plafond, pour un seuil de 5 %.

```sh
py bench/t055_agent_quota.py --out bench/results/t055_agent_quota_windows11.json
systemd-run --user --scope -p Delegate=yes python3 bench/t055_agent_quota.py --out bench/results/t055_agent_quota_wsl2.json
```

## T-065 · Trafic et température

Partager une instance de `HostGuard` entre les sessions d'un même hôte.
Chaque seconde, appeler `sample` avec la sonde locale. Vérifier `admit`
avant de lancer une session et utiliser `send` pour tous les envois de
contribution. Le débit est en bits/s décimaux. Le total autorisé dans la
dernière seconde est arrondi vers le bas en octets. L'imputation précède
l'envoi et subsiste après une erreur partielle. Un bloc trop grand est
refusé avec `E_LIMIT`, une fenêtre pleine avec `E_BACKPRESSURE`.
La fenêtre mémorise au plus 65 536 envois. Il s'agit du trafic applicatif
avant chiffrement. Les en-têtes, retransmissions, commandes de sécurité et
autres programmes de la machine ne sont pas inclus.

Dès la cible atteinte, les nouvelles admissions sont refusées. Trois lectures
hautes consécutives suspendent aussi le trafic de contribution. Deux lectures
basses espacées d'environ une seconde, à au moins 3 °C sous la cible,
permettent de reprendre. Une mesure absente, invalide ou vieille de plus de
deux secondes bloque les deux opérations avec `E_UNSUPPORTED`. La garde
n'arrête pas un calcul déjà lancé et ne modifie aucun réglage matériel.

Pour le banc, lancer `py -m bench.t065_lan ryzen IP_PRINCIPAL` puis
`py -m bench.t065_lan principal IP_RYZEN --report resultat.json`.
Confirmer les empreintes comme dans l'ADR-0017.
[Rapport Windows](../bench/results/t065_lan_windows.json). Dans chaque sens,
quatre blocs de 16 Kio ont épuisé le budget de 524 288 bit/s. L'octet suivant
a été refusé. Un bloc a été admis après expiration et un autre après retour
thermique, soit 98 304 octets utiles par sens. Les premières lectures du
principal viennent de nvidia-smi. La sonde du Ryzen est simulée. La séquence
76, 77, 78, 71, 70 °C puis absence de sonde est injectée sur les deux PC
pour une cible d'essai de 75 °C. Ces seuils ne configurent pas les machines.
