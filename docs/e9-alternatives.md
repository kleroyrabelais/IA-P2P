# E9 — Alternatives pour le pipeline d’inférence privé

Relevé du 8 décembre 2026. La date de maintenance est celle du dernier commit de la branche par défaut avant le 8 décembre à 00 h UTC. Les liens de licence et de documentation pointent vers les révisions examinées. Les mesures citées proviennent des auteurs, sur des modèles et matériels différents.

| Projet et révision | Licence | Dernier commit | Compatibilité, mesure publiée et limite pour le MVP |
| --- | --- | --- | --- |
| [Petals, 22afba6](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/README.md) | [MIT](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/LICENSE) | 25 août 2024 | Les serveurs hébergent des blocs successifs. Le projet annonce jusqu’à 6 tokens/s sur Llama 2 70B en batch 1. Le mode privé mérite un essai pour le routage et la reprise. La compatibilité avec notre manifeste et notre contrat KV reste à démontrer. [Évaluation des auteurs](https://arxiv.org/abs/2312.08361) |
| [exo, a60b956](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/README.md) | [Apache-2.0](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/LICENSE) | 6 novembre 2026 | Placement distribué avec MLX. Le banc Qwen3-235B 8 bits utilise quatre Mac Studio M3 Ultra en parallélisme tensoriel avec RDMA. Son interconnexion et son backend diffèrent du LAN Ethernet/CUDA de recette. |
| [distributed-llama, 76083fc](https://github.com/b4rtaz/distributed-llama/blob/76083fc6f1bffe3293d260e78a2e113d7d24610b/README.md) | [MIT](https://github.com/b4rtaz/distributed-llama/blob/76083fc6f1bffe3293d260e78a2e113d7d24610b/LICENSE) | 5 décembre 2026 | Parallélisme tensoriel avec racine et workers. Le nombre de nœuds doit être une puissance de deux et reste borné par les têtes KV. Un essai v0.12.6 rapporte 7,29 tokens/s sur Llama 3.3 70B Q40, quatre RTX 3060 et des adresses loopback. [Configuration du banc](https://github.com/b4rtaz/distributed-llama/discussions/205) |
| [prima.cpp, 288df6a](https://github.com/OpenCPIL/prima.cpp/blob/288df6a2cc2120387e12d6f40798f30cc525c9ea/README.md) | [MIT](https://github.com/OpenCPIL/prima.cpp/blob/288df6a2cc2120387e12d6f40798f30cc525c9ea/LICENSE) | 1er septembre 2026 | Pipeline en anneau avec préchargement et placement CPU/GPU selon la mémoire. L’étude rapporte 674 ms par token de sortie sur un 70B et quatre machines domestiques. Les passages répétés dans l’anneau et le format GGUF demandent une évaluation spécifique. [Étude des auteurs](https://arxiv.org/abs/2504.08791) |
| [llama.cpp RPC, aa16847](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/tools/rpc/README.md) | [MIT](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/LICENSE) | 7 décembre 2026, dépôt global | Backend GGML distant. Les auteurs décrivent un prototype fragile et non sécurisé. Réserver la comparaison de latence à un LAN de confiance isolé. ITL et TTFT sur notre configuration restent à mesurer. |
| [PyTorch pipelining, 45c224a](https://github.com/pytorch/pytorch/tree/45c224a19884137d7be35b2579a76c2ac5d9752c/torch/distributed/pipelining) | [Style BSD et notices incluses](https://github.com/pytorch/pytorch/blob/45c224a19884137d7be35b2579a76c2ac5d9752c/LICENSE) | 7 décembre 2026, dépôt global | Construction et ordonnancement d’étages PyTorch. L’API est documentée en alpha. La forme et le dtype des frontières doivent correspondre aux métadonnées des étages. Tester séparément les formes de Prefill et Decode ainsi que l’annulation avant toute intégration. [Contrat amont](https://docs.pytorch.org/docs/stable/distributed.pipelining.html) |

Hivemind fournit la DHT et des primitives de calcul collaboratif utilisées par Petals. Sa licence est MIT et le commit examiné date du 4 janvier 2026. Une DHT publique dépasse le périmètre du MVP privé. [Code et cas d’usage](https://github.com/learning-at-home/hivemind/tree/4bd43b77895019b20d18d81d0d0c1a5ab9a10847)

**Décision de Phase 0.** Conserver le moteur PyTorch contrôlé comme référence d’équivalence. Comparer Petals pour la reprise, prima.cpp pour le placement mémoire et llama.cpp RPC comme témoin LAN. Avant d’adopter un adaptateur, vérifier sur M1 les six capacités du §9.2, dont la troncature du KV et la libération après annulation. Comparer ensuite ITL, TTFT et mémoire à précision, prompt, batch et matériel identiques selon le §16.1. Le choix du moteur de production reste ouvert.

## T-061 · Capacités du moteur contrôlé sur M1

Le [rapport RTX 5090](../bench/results/t061_adapter_rtx5090.json) vérifie les
six points du §9.2 sur **une instance** de `QwenM1Engine`. Pour reproduire cet
essai avec le répertoire signé et le trousseau local déjà vérifiés de T-053,
lancer depuis la racine avec le paquet installé et l’extra E2

```powershell
py -m bench.t061_adapter models/qwen-m1-signed --report qualification.json
py -m pytest -q tests/test_qwen_m1.py tests/test_t061_adapter.py
```

| Capacité | Observation |
| --- | --- |
| Chargement partiel | La plage interne [10, 14) porte 1 864 462 336 octets de paramètres. La somme correspond aux tenseurs sélectionnés du manifeste signé. |
| Positions | Un Prefill synthétique de 16 positions est suivi d’un refus E_INVALID_STATE à la position 15 puis d’un Decode accepté à 16. |
| Frontière | Chaque sortie conserve la forme de l’entrée, 3 584 composantes BF16 finies par position. |
| KV | 147 456 octets réservés pour 18 positions. Après retour de 17 à 16, le suffixe est nul et la nouvelle sortie est identique à l’octet près. |
| Introspection | `capabilities()` déclare le profil, la classe numérique et les opérations disponibles. `telemetry_report()` compte paramètres et KV de la partition, hors allocations temporaires. |
| Annulation | Un crochet sur la première couche demande l’annulation pendant le calcul. Le moteur renvoie E_CANCELLED, annule l’écriture de la position 17 et efface les tampons lors de la libération. Le processus CUDA dédié se termine avec le code 0. |

La troncature conserve la réservation. Une erreur pendant cette opération rend
la session inutilisable jusqu’à sa libération. L’annulation est coopérative,
sans préemption des noyaux GPU. La sortie du processus délimite la vie du
contexte CUDA. Le banc ne mesure pas la VRAM du bureau après cette sortie.

Le §9.1 reste plus large. Les snapshots et la restauration du KV dans cet
adaptateur, la qualification des graphes T-062 et les essais comparatifs des
autres candidats restent ouverts. Ce résultat porte uniquement sur le profil
eager signé et une frontière synthétique. Il ne valide ni une autre classe de
GPU ni un trajet entre deux hôtes.
