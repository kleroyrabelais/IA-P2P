# ADR-0015 — Partitions M1 signées (T-053)

- **Contexte.** Le profil T-037 n'acceptait que les empreintes des shards T-024. Le partitionneur signé existant produisait des partitions Llama dont les noms et biais diffèrent de Qwen.
- **Choix.** Le partitionneur reconnaît explicitement la configuration Qwen2.5-7B BF16 et les biais Q/K/V. Les partitions contiennent les noms internes du dépôt, avec une plage `[start,end)`, un inventaire de tenseurs, un budget KV et des empreintes de chunks des fichiers safetensors. Le runtime signé `qwen-m1` distingue cette architecture du moteur `torch-ref`. Le schéma de manifeste et les vecteurs de conformité restent inchangés.
- **Confiance.** `qwen_signed.validate` vérifie la signature avec les clés explicitement fournies, l'expiration et la révocation du manifeste, puis contrôle l'architecture complète, les inventaires, les frontières, les budgets et l'alignement de la coupure. Les poids ne sont pas comparés à une liste d'empreintes prédéfinie : leur autorité est le manifeste signé. Une copie temporaire de chaque fichier est vérifiée chunk par chunk puis ouverte par safetensors. Tout l'inventaire physique d'une partition est contrôlé avant le transfert de ses poids en VRAM. Aucun code du dossier modèle n'est chargé.
- **Intégration.** `worker --qwen-partitions DOSSIER --manifest FICHIER --trusted-keys CLÉS` charge la plage demandée. `launch-plan --launch --qwen-partitions DOSSIER` propage aux workers le manifeste vérifié, les clés publiques et les paramètres du plan. Il exécute un témoin monolithe, puis les plages prévues, et compare les tokens greedy. Le handshake et l'identité de rejeu utilisent l'empreinte du manifeste signé. L'ancien `--qwen-m1` épinglé reste disponible séparément ; aucune confiance implicite dans une clé de développement n'est ajoutée au nouveau chemin.
- **Validation CPU.** Tests des signatures incorrectes, clés inconnues, manifestes révoqués ou expirés, biais absents, formes/dtypes incorrects, contrats runtime et coupures incompatibles, contenus physiques altérés et arguments transmis aux workers. Le rapport `bench/results/signed_qwen_cpu.json` atteste la signature, les 30 partitions et les 339 tenseurs du modèle local comparés bit à bit aux shards source (15 231 233 024 octets de poids).
- **Validation CUDA du 14 décembre 2026.** Sur une RTX 5090 en BF16, le banc réutilise la publication CPU et vérifie à nouveau sa signature et les poids. Le témoin signé `[0, 28)` puis les deux workers `[0, 17)` et `[17, 28)` ont généré les mêmes 9 tokens gloutons pour une entrée synthétique de 16 positions. Le [rapport CUDA](../../bench/results/signed_qwen_cuda.json) couvre la génération sur boucle locale avec deux budgets logiques partageant une carte. La comparaison porte sur les tokens. L’égalité bit à bit des logits du chemin épinglé relève de T-037. La validation sur deux machines reste ouverte.

## Reproduction

Préparation CPU avec une clé privée éphémère, non conservée :

```powershell
py bench/signed_qwen.py SOURCE_HF models/qwen-m1-signed --prepare-only --report bench/results/signed_qwen_cpu.json
```

Le dossier de sortie ne doit pas déjà exister. Pour revérifier une publication existante, ajouter `--existing`. Les poids locaux et la clé publique sont conservés dans `models/`, ignoré par Git.

Recette CUDA avec 19 Gio de VRAM libres au minimum

```powershell
py bench/signed_qwen.py SOURCE_HF models/qwen-m1-signed --existing --report bench/results/signed_qwen_cuda.json
```

Les métadonnées de cette publication sont celles d'un benchmark local à entrées synthétiques, pas une recette de tokenizer/chat. La publication expire après 30 jours ; la régénérer dans un nouveau dossier après expiration.
