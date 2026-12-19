# Agent hôte

Deux modes : l'inventaire (sans argument) et le lancement de workers sous quotas (`supervise`).

## Inventaire

Depuis ce dossier, `cargo run --locked --release` écrit un objet JSON sur la sortie standard et termine. La sonde échantillonne la charge CPU deux fois, en respectant l’intervalle de mesure du système. La RAM disponible inclut la mémoire récupérable estimée par l’OS. Une erreur de collecte CPU/RAM termine le programme avec un code non nul.

Par défaut, NVML recherche les GPU NVIDIA à l’exécution. Le champ `gpu.status` vaut `ok` après énumération, `unavailable` si la sonde échoue, ou `disabled` pour une compilation avec `--no-default-features`. Chaque GPU découvert expose les mesures disponibles. Un capteur indisponible rend `null`. Ces annonces décrivent les capacités observées et la qualification reste une étape distincte (§5.7).

## Workers sous quotas : `p2pinfer-agent supervise`

L’agent lit une commande JSON par ligne sur son entrée standard et répond par une ligne JSON. Il lance `<python> -m p2pinfer.worker <args>` sans shell, dans un Job Object (Windows) ou un cgroup v2 (Linux). Mécanismes, limites et choix : [docs/quotas.md](../docs/quotas.md#agent-rust-t-055).

```json
{"cmd":"start","id":"w1","python":"C:/Python313/python.exe","pythonpath":"C:/depot/src","args":["--seed","7","--start","0","--end","4"],"quota":{"cpu_percent":25,"ram_bytes":4294967296}}
{"cmd":"stats","id":"w1"}
{"cmd":"stop","id":"w1","timeout_s":30}
{"cmd":"shutdown"}
```

| Commande | Champs | Réponse |
| --- | --- | --- |
| `start` | `id` (64 caractères au plus parmi lettres, chiffres, `.`, `_`, `-`), `python` (chemin absolu, `.exe` sous Windows), `args`, et en option `pythonpath`, `quota` (`cpu_percent`, `ram_bytes`, `vram_bytes`), `ready_timeout_s` (60 par défaut, 600 au plus) | `started` : `pid`, `host`, `port`, `partition`, `vram`, `ready_ms`, `mechanisms`, `affinity_mask` (hexadécimal, relu dans le job) ou `cpu_max` (relu dans le cgroup) |
| `stats` | `id` | `stats` : `t_s` (horloge de l’agent), `running`, `cpu_time_s`, `peak_memory_bytes`, `active_processes`, `oom_kills`, `cpu_throttled` |
| `stop` | `id`, `timeout_s` (délai du drainage, 30 par défaut, 120 au plus) | `stopped` : `complete`, `released`, `steps` (quatre étapes), `drain_roundtrip_ms`, `sessions`, `kv_reserved_bytes` |
| `shutdown` | `timeout_s` | un `stopped` par worker, puis `shutdown` avec `remaining` |

- Au démarrage, l’agent émet `supervising`. Un refus est un événement `error` avec `id`, `code` et `message`. Un champ inconnu ou répété, une valeur hors bornes ou une ligne de plus de 64 Kio est refusé avant tout lancement.
- Le client doit lire les réponses : s’il laisse la sortie pleine, les commandes au-delà de 64 en attente sont jetées après 2 s, puis leur nombre est rendu par un refus `E_BACKPRESSURE`.
- Les réponses de workers différents peuvent arriver dans un autre ordre que les commandes : se fier à `id`.
- La fin de l’entrée standard équivaut à `shutdown` avec 5 s de drainage au plus.
- Un worker mort reste inscrit (`running` vaut `false`) jusqu’à `stop`, qui libère ses processeurs.
- Si `released` vaut `false`, l’étape 4 a échoué. Le worker reste inscrit, ses processeurs restent réservés, et `stop` peut être renvoyé.
- Code de sortie : 0 si tous les conteneurs sont détruits, 1 sinon, 2 si l’agent refuse de démarrer.

## Tests

```sh
cargo test --locked                          # Windows ; ajouter --no-default-features pour compiler sans NVML
cargo clippy --locked --all-targets -- -D warnings
systemd-run --user --scope -p Delegate=yes cargo test --locked   # Linux : cgroup délégué obligatoire
py -m pytest -q tests/test_agent_quota.py    # depuis la racine, après cargo build : vrais workers
```

`examples/faux_worker.rs` est le worker factice des tests Rust. `windows-sys` est la seule dépendance ajoutée pour les quotas : des déclarations d’API Windows, verrouillées par `Cargo.lock`. Linux n’en demande aucune.
