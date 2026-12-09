# Première mesure pour le plancher de bruit de M1

La RTX 5090 a exécuté Qwen2.5-7B-Instruct en BF16, en un seul processus CUDA. Le corpus comprend les 1 025 premiers tokens du cahier des charges v8, encodés sans tokens spéciaux. Chaque position prédit le token suivant en teacher forcing, soit 1 024 positions comparables. Le forward traite des blocs de 32 tokens avec KV continu et attention eager. Le modèle, les versions et les quatre empreintes de poids figurent dans [le résultat E2](e2_qwen_7b_rtx5090.json).

| Élément | Empreinte SHA-256 |
| --- | --- |
| Corpus UTF-8, fins de ligne LF | `ea446f89322026ee1c48f0fc568bb8d5e947f34424149ac9c9f612b0ec5fdc5c` |
| tokenizer.json | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| Fichier de capture de ce banc | `a32ddca4266289e76e3bf394daab59c33c8b616198331c973e7cf3e8d8a95e0c` |

La capture locale se trouve dans `models/kat-qwen-rtx5090.safetensors`. Sur la deuxième classe de GPU, installer l’extra `e2` et exécuter `py bench/kat_noise_floor.py capture DOSSIER_MODELE seconde.safetensors`. Comparer les fichiers avec `py bench/kat_noise_floor.py compare models/kat-qwen-rtx5090.safetensors seconde.safetensors`. Les empreintes de poids, de corpus, de tokenizer et les versions sont vérifiées avant le calcul des métriques du §16.3.

La tolérance calculée par ce banc concerne les logits de cette révision de M1 dans ce profil BF16. Les références KAT signées portent aussi sur des sorties de partition du petit modèle normatif. Leur révision nécessite une calibration de ces sorties sur les deux classes et un versionnement des vecteurs associés.
