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
- `vram_bytes` n'est accepté que pour un worker CUDA Qwen M1 (`extra_args=["--qwen-m1", <dossier>]`),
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
| CPU | Job Object, `JOB_OBJECT_CPU_RATE_CONTROL_ENABLE \| HARD_CAP`, `CpuRate = % × 100` | cgroup v2 `cpu.max = ceil(% × cœurs × 100 ms) 100 ms` | Contrôle par conteneur, sans garantie de latence. Sous Windows, des dépassements transitoires apparaissent sur une charge courte (voir les résultats). |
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
`--vram-bytes` au worker. `StageWorker` applique l'arène en trois temps :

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
- Dans tous les cas, le parent et un processus frère survivent.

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
| CPU témoin sans plafond, 30 × 2 s, 16 fils | médiane 96,7 %, p95 97,2 % | médiane 90,4 %, p95 95,2 % |
| CPU plafond 25 %, 30 × 2 s | **pass** : médiane 25,4 %, p95 26,2 %, max 29,8 % | **pass** : médiane 24,8 %, max 25,5 % |
| CPU plafond 50 %, 30 × 2 s | **pass** dans ce passage : médiane 53,6 %, p95 58,1 %, max 58,6 %, IQR 4,5 points. Le passage précédent (commit 47a8815) était en **fail** : médiane 56,3 %. Le critère n'est donc pas stable d'un passage à l'autre (voir Lecture) | **pass** : médiane 49,2 %, max 51,1 % |
| CPU plafond 50 %, 5 × 10 s | **pass** : médiane 50,7 %, max 50,9 % | **pass** : médiane 49,8 % |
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

- Sous Windows, le plafond CPU converge sur 10 s (50,7 %). Sur 2 s, le plafond à 50 % laisse passer
  jusqu'à 8,6 points au-dessus. La médiane est passée sous le seuil dans ce passage (53,6 %) mais
  l'avait franchi au précédent (56,3 % > 55 %), avec une dispersion large (IQR 4,5 points). Un passage
  favorable ne vaut pas correction : T-046 reste ouverte. Il faut soit corriger le mécanisme Windows,
  soit définir la fenêtre de mesure par une ADR. Changer le seuil après coup n'est pas acceptable.
  Le plafond à 25 % ne montre pas cet écart (25,5 %).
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
- **Agent Rust** (`agent/`) : les quotas sont implémentés dans le cœur Python de référence, qui lance
  réellement les workers. Le portage Rust est à faire (`cargo` est absent du banc).

## Reproduire

```sh
py -m pytest -q tests/test_host_quota.py tests/test_worker_local_stop.py tests/test_t046_report.py tests/test_vram_arena.py
py bench/t046_quota_recette.py                    # Windows, sans GPU
py bench/t046_quota_recette.py --gpu              # + VRAM (b), (c), arrêt avec contexte CUDA (GPU libre)
py bench/t046_quota_recette.py --gpu --qwen-m1 <poids M1>   # VRAM (b), (c) et arrêt sur un worker M1 réel
py bench/t046_vram_worker.py <poids M1> --repeats 10 --out bench/results/t046_vram_worker_<os>.json  # GPU libre
P2P_GPU_TESTS=1 py -m pytest -q tests/test_vram_arena_gpu.py
systemd-run --user --scope -p Delegate=yes python3 bench/t046_quota_recette.py   # Linux
```

Sous WSL, quand git n'est pas disponible, le commit mesuré se passe par
`P2P_GIT_COMMIT=<sha>` (avec `-E P2P_GIT_COMMIT=<sha>` pour `systemd-run`). Les tests cgroup réels
sont ignorés sans cgroup délégué. Les tests CUDA exigent `P2P_GPU_TESTS=1`.
