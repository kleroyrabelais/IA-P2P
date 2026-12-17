# T-025 — Comparer deux classes de GPU (§16.3)

Une seule classe matérielle a été mesurée, la RTX 5090. **Le plancher
inter-classe reste inconnu.** Deux répétitions sur cette carte renseignent
la reproductibilité locale. Les noms de GPU sont déclaratifs. Les scripts
écartent des alias simples (casse, espaces, ponctuation, NVIDIA et GeForce),
mais ne peuvent authentifier ni le matériel ni les captures. Vérifier la
provenance des deux machines, les classes matérielles et les empreintes des
fichiers indépendamment avant de retenir une mesure. Renommer une copie
ne fournit aucune preuve, même avec des empreintes internes cohérentes.

## Partition normative

Sur la seconde carte, utiliser la même révision, PyTorch `2.15.0+cu134`
et CUDA `13.4`. Conserver la sortie JSON complète. Sous PowerShell,
utiliser un encodage UTF-8.

```powershell
py bench/kat_partition_cuda.py | Out-File -Encoding utf8 seconde.json
```

La comparaison se fait sur CPU depuis la racine du dépôt.

```powershell
py bench/kat_partition_cuda.py --compare bench/results/kat_partition_rtx5090.json seconde.json
```

Le rapport distingue les deux dtypes. Pour chaque sortie de 4 × 64 valeurs,
`cpu_max_abs` donne les écarts à la référence CPU signée dans l'ordre A, B.
Sur la [capture RTX 5090](../bench/results/kat_partition_rtx5090.json),
ces écarts valent 4,76837158203125 × 10⁻⁷ en F32 et 0 en BF16.
Les champs `max_abs` et `p99_abs` comparent directement A à B.

| État | Interprétation |
| --- | --- |
| `outside_cpu_reference` | Au moins une sortie dépasse la tolérance provisoire signée. Examiner la divergence. Aucune proposition. |
| `no_noise_observed` | Écart numérique nul sur cet échantillon. Aucune proposition. |
| `observed` | `proposed_tolerance` vaut deux fois le maximum A–B, facteur par défaut du §16.3. |

Ce contrôle conservateur peut écarter une nouvelle classe légitime.
Un écart A–B ne borne pas les écarts à la référence CPU. Une proposition
ne remplace donc pas directement sa tolérance. Toute évolution des
vecteurs exige un versionnement et une signature.

## M1 monolithique BF16

Avec l'extra `e2`, reproduire le [profil publié](../bench/results/kat_qwen_7b_rtx5090.md)
sur la seconde carte. Comparer ensuite les deux fichiers sur CPU.

```powershell
py bench/kat_noise_floor.py capture DOSSIER_MODELE seconde.safetensors
Get-FileHash models/kat-qwen-rtx5090.safetensors
py bench/kat_noise_floor.py compare models/kat-qwen-rtx5090.safetensors seconde.safetensors
```

Vérifier le SHA-256 du premier fichier dans la fiche publiée. La CLI
contrôle le profil E2, les empreintes déclarées des poids, du tokenizer et
du corpus, les versions et les 1 024 cibles communes. Pour utiliser ce même
contrôle depuis Python, passer `require_published=True` à `compare`.
Le mode générique accepte aussi des profils appariés expérimentaux.

L'accord top-1 et la KL moyenne A vers B portent sur les positions.
Le p99 interpolé et le maximum portent sur tous les écarts absolus de
logits confondus. Prévoir environ 594 Mio pour le tableau des écarts,
en plus des captures et des calculs par blocs. Le rapport donne aussi
les deux perplexités et leur écart absolu. Seul le maximum non nul des
logits est multiplié par deux pour `model_logit_tolerance_max_abs`.
Cette valeur est propre au profil M1 et ne calibre aucune partition.

Dans les deux rapports, `bitwise_equal` compare les octets A–B, y compris
le signe des zéros. Une égalité sur ces données ne démontre ni l'identité
de classe ni la conformité du nœud. Les rapports indiquent toujours
`qualification: not_assessed`. Aucun seuil d'admission n'est modifié.
