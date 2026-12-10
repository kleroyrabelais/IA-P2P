# Plan de lancement (T-031)

`launch-plan` (ou `py -m p2pinfer.launch_plan`) calcule une coupure contiguë `[start, end)` d'un modèle
sur une chaîne d'hôtes ordonnée, hôte par hôte (CDC v9 §1.6, §10.1). Il s'appuie sur
`p2pinfer.memory.contiguous_plan` et `m2_plan_verdict` (T-028).

## Entrées (non fiables, vérifiées avant tout calcul)

- `--manifest` : manifeste signé. Schéma, sémantique, signature d'une clé de confiance
  (`--trusted-key ID=HEX` répétable, ou `--dev-key`), validité et révocation sont vérifiés.
- `--budgets` : `{"hosts": [...]}` dans l'ordre de la chaîne, 1 Mio au plus. Par hôte :

| Clé | Obligatoire | Sens |
| --- | --- | --- |
| `id` | oui | identifiant unique, 1 à 64 caractères imprimables |
| `vram_total_bytes` | l'un des deux | VRAM totale de l'appareil |
| `inventory` + `gpu_index` (défaut 0) | l'un des deux | sortie JSON de l'agent hôte (`agent/`, schéma 1) ; un GPU non détecté ou de VRAM inconnue est refusé (`E_NO_CAPACITY`) |
| `quota_bytes` | non | plafond donné par le propriétaire |
| `committed_bytes` | non | engagements non déjà retranchés de la VRAM |
| `overhead_bytes` | non | frais fixes propres à l'hôte (moteur, fragmentation) |

Toute clé inconnue est refusée. Budget local : `host_budget(vram, quota, committed)`.

## Calcul

- Groupes indivisibles : les partitions du manifeste (embedding, couches triées par `layer_range`, tête).
  Une coupure tombe donc toujours sur une frontière de partition.
- Poids d'un groupe : `size_bytes + kv_bytes_per_token × --context × --concurrency`.
- Frais fixes de chaque hôte utilisé : `memory.buffers_bytes` du manifeste + `overhead_bytes`.
- Poids liés : si la tête dépend de l'embedding (`depends_on`), sa copie est imputée au dernier hôte
  quand il ne porte pas l'embedding (`tied_copy`).
- Marge relative `--margin` ≥ 1/10 par hôte, arrondie à l'octet supérieur. `memory.margin_bytes` n'est
  pas ajouté en plus, pour ne pas compter deux marges.
- `--m2` : aucun hôte seul ne doit pouvoir porter le modèle et le plan doit utiliser au moins deux hôtes.

## Sortie

Plan JSON (`plan_schema_version` 1) : empreinte du manifeste, paramètres, budget de chaque hôte, puis
une tranche par hôte utilisé (`partitions`, `layer_range`, `has_embedding`, `has_head`, `tied_copy`,
`subtotal_bytes`, `margin_bytes`, `total_bytes`, `budget_bytes`) et les motifs d'un refus.

Codes de sortie : 0 plan faisable (et M2 valide avec `--m2`) ; 1 plan infaisable, verdict M2 invalide
ou sortie différente de la référence ; 2 entrée refusée, avec `{"error": "E_*", "message": ...}` sur
la sortie d'erreur.

## `--launch` (loopback, modèle de développement)

Lance un worker par tranche sur 127.0.0.1, génère `--tokens` tokens en glouton et compare à la
génération monolithique. Limites actuelles :

- seul le modèle de développement à graine (`--seed`) est accepté, et le manifeste doit être le sien
  (`E_MANIFEST_MISMATCH` sinon). Charger des partitions réelles dans le worker est un travail distinct ;
- un hôte sans couche (embedding ou tête seuls) est refusé (`E_UNSUPPORTED`) : un worker de référence
  porte l'embedding si et seulement si `start == 0`, la tête si et seulement si `end == L` ;
- un plan infaisable ne lance aucun worker.

## Exemple

```bash
launch-plan --manifest m.json --budgets hosts.json --trusted-key editeur=<hex> --context 4096 --m2
```
