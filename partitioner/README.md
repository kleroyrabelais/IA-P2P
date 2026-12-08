# Partitionneur de poids locaux

Installer le projet avec `py -m pip install -e ".[weights]"`. Le dossier source contient un `config.json` Hugging Face et tous les shards `.safetensors` d’une même révision. La commande accepte le Llama dense causal standard à RoPE non redimensionné, SwiGLU, sans biais, en F32 ou BF16 homogène. Pour une tête liée, l’embedding contient la copie unique des poids partagés. Une variante ou un tenseur inattendu entraîne un refus.

```text
partitioner modele sortie --release edition.json --signing-key ed25519.raw --key-id editeur-1 --layers-per-partition 4
```

Le fichier d’édition fournit les champs T-012 `model_id`, `model_revision`, `publisher`, `license`, `tokenizer`, `issued_at`, `expires_at`, ainsi que `buffers_bytes` pour le budget de travail du moteur. L’éditeur y renseigne les empreintes vérifiées du tokenizer, du gabarit précompilé et du KAT de tokens. La clé Ed25519 brute de 32 octets est fournie séparément à la signature. Le parent de la destination doit exister.

Chaque fichier de sortie porte l’identifiant de sa partition. Les métadonnées safetensors associent chaque tenseur renommé pour torch-ref à son shard et à son nom HF d’origine. La tête liée déclare sa dépendance à l’embedding. Les tailles, chunks et racines Merkle du manifeste signé couvrent les fichiers physiques complets. Le champ `memory.weights_bytes` compte les octets de tenseurs. L’option `--max-partition-bytes` borne les poids matérialisés par partition (4 Gio par défaut). Le manifeste et les partitions deviennent visibles ensemble à la fin de la vérification.
