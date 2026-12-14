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
| `id` | oui | identifiant unique, 1 à 64 caractères parmi `A-Z a-z 0-9 . _ : -` |
| `vram_total_bytes` | l'un des deux | VRAM totale de l'appareil |
| `inventory` + `gpu_index` (défaut 0) | l'un des deux | sortie JSON de l'agent hôte (`agent/`, schéma 1) ; un GPU non détecté ou de VRAM inconnue est refusé (`E_NO_CAPACITY`) |
| `quota_bytes` | non | plafond donné par le propriétaire |
| `committed_bytes` | non | engagements non déjà retranchés de la VRAM |
| `overhead_bytes` | non | frais fixes propres à l'hôte (moteur, fragmentation) |

Le JSON est décodé strictement (clés dupliquées, `NaN`, imbrication excessive refusés) et toute clé
inconnue est refusée. Un inventaire mal formé (index non entier ou dupliqué, statut inconnu) est
`E_MALFORMED`. Budget local : `host_budget(vram, quota, committed)`.

## Calcul

- Groupes indivisibles : les partitions de couches, triées par `layer_range`. L'embedding est solidaire
  de la première et la tête de la dernière, comme dans le worker (embedding ⇔ `start == 0`, tête ⇔
  `end == L`) : une coupure tombe toujours sur une frontière de partition et aucun hôte ne reste sans couche.
- Les poids sont les `size_bytes` des partitions (octets hachés et vérifiés au chargement). Le KV des
  partitions de couches doit totaliser `memory.kv_bytes_per_token`, sans KV hors couches : sinon le
  planificateur refuse (`E_UNSUPPORTED`) plutôt que de deviner la répartition.
- Poids d'un groupe : `size_bytes + kv_bytes_per_token × --context × --concurrency`.
- Frais fixes de chaque hôte utilisé : `memory.buffers_bytes` du manifeste + `overhead_bytes`.
- Poids liés : si la tête dépend de l'embedding (`depends_on`), sa copie est imputée au dernier hôte
  quand il ne porte pas l'embedding (`tied_copy`). Toute autre dépendance est refusée (`E_UNSUPPORTED`) :
  elle chargerait une partition sur un hôte qui ne la budgète pas.
- Marge relative `--margin`, décimal simple de 0.1 à 1 (pas d'exposant ni de fraction), par hôte, arrondie à l'octet supérieur. `memory.margin_bytes` n'est
  pas ajouté en plus, pour ne pas compter deux marges.
- `--m2` : aucun hôte seul ne doit pouvoir porter le modèle et le plan doit utiliser au moins deux hôtes.

## Sortie

Plan JSON (`plan_schema_version` 1) : empreinte du manifeste, paramètres, budget de chaque hôte, puis
une tranche par hôte utilisé (`partitions`, `layer_range`, `has_embedding`, `has_head`, `tied_copy`,
`subtotal_bytes`, `margin_bytes`, `total_bytes`, `budget_bytes`) et les motifs d'un refus.

Codes de sortie : 0 plan faisable (et M2 valide avec `--m2`) ; 1 plan infaisable, verdict M2 invalide
ou sortie différente de la référence ; 2 entrée refusée ou écriture impossible, avec
`{"error": "E_*", "message": ...}` sur la sortie d'erreur. La console reçoit du JSON en ASCII échappé ;
`--output` écrit de l'UTF-8.

## `--launch` (loopback)

Lance un worker par tranche sur 127.0.0.1, génère `--tokens` tokens en glouton et compare à la
génération monolithique. Limites actuelles :

- le modèle de développement utilise `--seed` et exige son manifeste exact ;
- le profil Qwen M1 signé utilise `--qwen-partitions DOSSIER`, sans `--seed`. Le manifeste et les clés publiques sont vérifiés puis transmis aux workers. Un monolithe est exécuté avant la chaîne planifiée pour comparer les tokens greedy. La publication réelle a été vérifiée sur CPU et les deux étages ont reproduit les 9 tokens du témoin sur une RTX 5090 ([T-053](../docs/adr/0015-manifestes-signes-m1.md)) ;
- le prompt (vocabulaire, contexte) est vérifié avant le lancement du premier worker ;
- un plan infaisable, ou invalide au sens M2 avec `--m2`, ne lance aucun worker.

## Exemple

```bash
launch-plan --manifest m.json --budgets hosts.json --trusted-key editeur=<hex> --context 4096 --m2
```

## Admission du plan pendant une génération loopback

Chaque étage lancé avec `--launch` applique le contexte et la concurrence du plan à toutes ses connexions. Les poids, buffers et marges sont comptés dans la tranche de placement. Le worker réserve une place de KV au contexte maximal du plan pour chaque session, avant le forward. Le dernier étage confirme sa réservation locale à l’ouverture. Chaque étage amont attend l’ACK de l’aval et vérifie l’opération et le contexte avant de confirmer la sienne.

Un refus aval rend la place réservée en amont. Une rupture de lien interrompt le calcul et libère les sessions. Une ouverture sans ACK expire après le délai du worker (30 s par défaut). Une session confirmée puis inactive expire elle aussi. Le worker efface les pages avant de rendre leur budget disponible. Les hôtes de ce banc sont des processus CPU distincts sur la même machine ; leurs budgets sont ceux de la simulation de placement.

Exemple de lancement M1 signé (CUDA, loopback) :

```powershell
launch-plan --manifest models/qwen-m1-signed/manifest.json --budgets hosts.json --trusted-key local-t053=<cle-publique-hex> --context 24 --launch --qwen-partitions models/qwen-m1-signed --prompt 1,2,3,4 --tokens 8
```
