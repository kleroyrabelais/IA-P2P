# T-040 · Précontrôle mémoire de M2

**Exécution E10 non évaluée.** Ce calcul prépare le critère 12 du §16.5 et la sélection
du §1.6. Il ne contient aucun pic mesuré et ne valide aucun modèle matériellement.

## Utilisation depuis le banc

Le banc appelant fournit un manifeste déjà authentifié par
`p2pinfer.manifest.verify_manifest`. Le module refait la validation structurelle et
sémantique. En ligne de commande, le banc vérifie aussi la signature avant le calcul.

```powershell
py -m bench.e10_memory models/qwen-m1-signed/manifest.json --trusted-key "local-t053=$clePubliqueHex" --kv-dtype bf16 --overhead-bytes 0 --report controle.json
```

Utiliser une clé publique de confiance obtenue indépendamment. Le
[témoin M1 signé](../bench/results/e10_m1_control.json) exige 18 193 841 460
octets sur un hôte avec les hypothèses ci-dessus. La paire S échoue même
après découpage. Les paires M et L admettent un plan théorique. Il reste à
sélectionner et exécuter M2 et à mesurer les frais et les pics réels.

```python
from bench.e10_memory import evaluate_pair, evaluate_sml, require_same_profile

# Exemples de paramètres à fixer avant le calcul, selon le moteur.
options = dict(kv_dtype="bf16", concurrency=1, margin="0.1")
matrix = evaluate_sml(manifest, overhead_bytes=frais_par_gpu, **options)
report = evaluate_pair(manifest, budgets, **options)
require_same_profile(report, profil_declare_par_le_banc)
```

- `matrix` compare le même candidat sur deux GPU de 8, 12 puis 16 **Gio** nominaux
  (S, M, L). Seule la capacité varie. Relancer pour chaque révision candidate.
- Pour la paire réelle, `budgets` suit le format de `launch_plan.parse_hosts`,
  avec deux hôtes distincts dans l'ordre de la chaîne. Renseigner la VRAM en octets
  ou l'inventaire, les quotas, les engagements et les frais fixes locaux
  (`overhead_bytes`, zéro si absent). Inclure activations, workspace et fragmentation
  hors tampons du manifeste, sans double comptage. Justifier toute hypothèse de coût
  fixe identique entre modèle entier et partition.
- Fournir indépendamment les métadonnées d'exécution au format exact de
  `report["profile"]`. Le contrôle compare modèle, révision, empreinte, formats et
  quantifications des poids, format KV, contexte total de 4 096 tokens, concurrence,
  marge normalisée (par exemple `"1/10"`) et offload désactivé. Il ne contrôle pas
  l'état du moteur, l'identité physique des GPU ou la coupure réellement exécutée.

## Lecture de la preuve

Pour chaque entrée de `single_hosts`, `partition_vram_required` additionne une fois
les poids résidents déclarés, le KV à contexte plein pour toutes les sessions, les tampons
et les frais locaux. La marge relative de 10 % minimum est arrondie au supérieur et
remplace `memory.margin_bytes`, comme dans `build_plan`.

`shortfall_bytes` est le déficit par rapport à la VRAM utile après réserve système
de max(1 Gio, 10 %). L'égalité suffit pour tenir. `single_impossible` exige deux
déficits strictement positifs. Un quota ou un engagement peut rendre `fits_budget`
faux sans démontrer cette impossibilité.

`memory_candidate` exige en plus un verdict M2 valide de `build_plan`. Les plages
contiguës [start, end) de `plan.slices` doivent tenir dans les budgets locaux après
quotas et engagements. Chaque hôte paie ses propres frais et sa marge. Si la tête
dépend de l'embedding, le dernier hôte paie aussi la copie. Même une somme de budgets
suffisante peut laisser un bloc indivisible trop gros. Consulter `plan.m2.reasons`
pour les refus du planificateur.

## Limites et contrôle ciblé

Le calcul mono-hôte utilise les poids résidents hors en-têtes (69 656 octets
d’écart pour M1). Le plan réparti conserve les tailles de fichiers complètes.
Le calcul suppose un KV dense intégral f16, bf16 ou f32 par couche.
Il refuse les poids résidents supérieurs au stockage
et le KV incompatible par plage. Il ne modélise ni déquantification persistante,
ni fenêtre glissante, ni changement de découpage ou d'ordre des hôtes. La preuve
est conditionnelle aux coûts fournis. Pour la recette, vérifier les formats réels,
la coupure effective, les pics locaux au chargement, au Prefill et au Decode et la
correction reproductible jusqu'au terme du scénario.

Les tests utilisent une copie en mémoire d'un gabarit de conformité avec des tailles
synthétiques et sans signature valide. Lancer `py -m pytest -q tests/test_e10_memory.py`.
