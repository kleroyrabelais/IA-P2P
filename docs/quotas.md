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

Windows : passage complet du 2026-12-11 avec `--gpu`, GPU vérifié libre (`nvidia-smi`, aucun autre banc).
Un premier passage ce jour-là a été écarté : un banc T-048 chargeait le GPU en même temps, ce qui
faussait la mesure de VRAM libre. Les lignes « worker CUDA M1 » viennent de `bench/t046_vram_worker.py`
(commit mesuré dans le JSON). Un premier passage a été interrompu : un autre processus occupait
≈ 29 Gio de VRAM, et l'arène a refusé la première session pour pression externe (`E_NO_CAPACITY`),
ce qui est le comportement attendu ; le passage publié a été relancé sur GPU vérifié libre.

| Scénario | Windows 11 natif (10.0.26300) | Linux sous WSL2 (6.18.58.1) |
| --- | --- | --- |
| CPU témoin sans plafond, 30 × 2 s, 16 fils | médiane 96,7 %, p95 97,2 % | médiane 90,4 %, p95 95,2 % |
| CPU plafond 25 %, 30 × 2 s | **pass** : médiane 25,4 %, p95 26,2 %, max 29,8 % | **pass** : médiane 24,8 %, max 25,5 % |
| CPU plafond 50 %, 30 × 2 s | **fail** : médiane 56,3 %, p95 58,1 %, max 58,5 % (un passage antérieur à 54,3 %, mesuré sous contention d’un banc concurrent, est écarté) | **pass** : médiane 49,2 %, max 51,1 % |
| CPU plafond 50 %, 5 × 10 s | **pass** : médiane 50,7 %, max 51,0 % | **pass** : médiane 49,8 % |
| RAM plafond 512 Mio, 10 essais | **pass** : `MemoryError` 10/10, pic 545,0 Mo (+1,5 %) | **pass** : OOM 10/10, `memory.peak` = 512 Mio |
| VRAM (a) refus avant allocation | **pass** : `E_NO_CAPACITY`, aucun contexte CUDA | **pass** |
| VRAM (d) réserve d'affichage | **pass** : 3 419 091 764 o | **pass** |
| VRAM (b) arène bornée, 10 essais, script torch dédié (hors worker) | **pass** : allocation au-delà de 1 Gio refusée (`OutOfMemoryError` attrapée) 10/10, processus vivant | non évalué : torch absent |
| VRAM (c) pression externe, 10 essais, `VramGuard` dans le processus du banc (hors worker) | **pass** : détection médiane 0,38 s, max 0,60 s (seuil 2,5 s), `E_NO_CAPACITY` 10/10, levée 10/10 | non évalué : torch absent |
| VRAM imputée au commit du job (WDDM), 5 essais | **pass** (caractérisation) : pente 1,002 octet de commit par octet device ; contexte CUDA +0,58 Go ; 1 Gio device refusé sous plafond RAM 2 Gio | sans objet |
| VRAM worker CUDA M1 (0-28) via `launch_worker`, arène refusée sous les poids | **pass** : `E_NO_CAPACITY` en 3,0 s, avant chargement | non évalué : torch absent |
| VRAM (b) arène bornée dans le worker M1, 10 essais (arène = poids + 1 session de 4096 + 320 Mio) | **pass** : seconde session refusée `E_NO_CAPACITY` 10/10, réadmise après libération 10/10 ; chargé 15,41 Go ≤ arène 15,80 Go | non évalué : torch absent |
| VRAM (c) pression externe sur le worker M1, 10 essais (autre processus CUDA, réserve + 1 Gio) | **pass** : refus médiane 0,96 s, max 1,03 s (seuil 2,5 s), `E_NO_CAPACITY` 10/10, levée 10/10 (max 1,2 s) | non évalué : torch absent |
| Plancher RAM Windows du worker M1 (`ram_bytes` = 12 Gio + arène + 1 Gio) | **pass** : chargé et servi sous le plancher exact, pic du job 25,76 Go < 29,76 Go | sans objet |
| Arrêt local, 30 essais en charge, sous job, détenteur CUDA de 1 Gio dans le conteneur | **pass** : 30/30 complets, 0 orphelin, port fermé 30/30, VRAM libre revenue à sa valeur initiale 30/30 (écart 0) | non évalué : torch absent |

Durées de l'arrêt local sous Windows, avec un détenteur de contexte CUDA (1 Gio) dans le conteneur et un
quota RAM de 8 Gio, élargi pour cette raison (imputation WDDM ci-dessus). Médiane / p95, en ms :

| Étape | Médiane | p95 |
| --- | --- | --- |
| 1. Fermer les admissions | 0,04 | 0,06 |
| 2. Annuler les calculs | 0,50 | 0,60 |
| 3. Libérer les allocations | 41,7 | 53,6 |
| 4. Détruire le conteneur (processus et contexte CUDA) | 36,1 | 38,4 |
| Total | 79,1 | 90,7 |

Lecture :

- Sous Windows, le plafond CPU converge sur 10 s (50,7 %). Sur 2 s, le plafond à 50 % laisse passer
  jusqu'à 8,5 points au-dessus, et la médiane franchit le seuil fixé d'avance (56,3 % > 55 %) : le
  scénario est en échec et T-046 n'est pas close. Le plafond à 25 % ne montre pas cet écart (25,4 %).
  Il faut soit corriger le mécanisme Windows, soit définir la fenêtre de mesure par une ADR. Changer le
  seuil après coup n'est pas acceptable.
- L'étape 3 est dominée par `gc.collect()`.
- Ces durées ne valent pas promesse (§5.3). L'étape 4 inclut ici la destruction d'un contexte CUDA
  par le pilote. Le détenteur est un processus minimal, pas un worker CUDA qui porte des poids M1.

### Non évalué, avec la raison

- **Arène VRAM d'un worker partiel** : la recette du worker CUDA porte sur la partition complète
  0-28 sur un seul GPU ; les partitions partielles ne sont couvertes que par les tests sans GPU.
- **Arrêt d'un worker CUDA réel portant des poids** : la série de 30 arrêts chronométrés utilise le
  worker de développement CPU plus un détenteur CUDA minimal. Le worker M1 réel n'est arrêté qu'une
  fois par `bench/t046_vram_worker.py` (arrêt complet, KV rendu), sans durées publiées.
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
py bench/t046_vram_worker.py <poids M1> --repeats 10 --out bench/results/t046_vram_worker_<os>.json  # GPU libre
P2P_GPU_TESTS=1 py -m pytest -q tests/test_vram_arena_gpu.py
systemd-run --user --scope -p Delegate=yes python3 bench/t046_quota_recette.py   # Linux
```

Sous WSL, quand git n'est pas disponible, le commit mesuré se passe par
`P2P_GIT_COMMIT=<sha>` (avec `-E P2P_GIT_COMMIT=<sha>` pour `systemd-run`). Les tests cgroup réels
sont ignorés sans cgroup délégué. Les tests CUDA exigent `P2P_GPU_TESTS=1`.
