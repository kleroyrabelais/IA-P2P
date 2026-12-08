# Glossaire / Glossary

Source : CDC v8, Annexe C. Chaque terme est donné en français puis en anglais.
Source: CDC v8, Annex C. Each term is given in French then in English.

| Terme (FR) | Definition (FR) | Term (EN) | Definition (EN) |
| --- | --- | --- | --- |
| Pipeline Parallelism (PP) | Exécution de plages successives de couches sur des nœuds différents | Pipeline Parallelism (PP) | Execution of successive layer ranges on different nodes |
| Tensor Parallelism (TP) | Découpage des calculs d'une couche sur plusieurs appareils, avec communications fréquentes | Tensor Parallelism (TP) | Splitting a layer's computations across several devices, with frequent communication |
| Prefill / Decode | Traitement du prompt / génération token par token | Prefill / Decode | Prompt processing / token-by-token generation |
| KV Cache | Clés et valeurs d'attention conservées pour ne pas recalculer le contexte | KV Cache | Attention keys and values kept so the context is not recomputed |
| ITL / TTFT | Intervalle entre tokens / temps jusqu'au premier token | ITL / TTFT | Inter-token latency / time to first token |
| Straggler | Nœud anormalement lent sans être déconnecté | Straggler | Abnormally slow node that is not disconnected |
| Hedged Request | Requête dupliquée vers un réplica pour réduire la latence de queue | Hedged Request | Request duplicated to a replica to reduce queueing latency |
| Réplica miroir | Réplica exécutant chaque token en parallèle, donc au KV cohérent | Mirror replica | Replica executing every token in parallel, hence with coherent KV |
| Journal d'activations | Copie des paquets de frontière envoyés, permettant de reconstruire le KV d'un étage | Activation journal | Copy of the boundary packets sent, allowing an stage's KV to be rebuilt |
| Working Latency | Latence mesurée sous charge réseau | Working Latency | Latency measured under network load |
| Bufferbloat | Hausse de latence due à des files réseau excessives | Bufferbloat | Latency increase caused by excessive network queues |
| `T_ready` | Temps entre l'attribution d'une partition et sa disponibilité en VRAM | `T_ready` | Time between a partition being assigned and it becoming available in VRAM |
| Placement collant | Préférence pour les nœuds possédant déjà la partition en cache | Sticky placement | Preference for nodes that already hold the partition in cache |
| Classe numérique | Ensemble moteur, backend, dtype, quantification et politique de batch produisant des résultats comparables | Numeric class | Set of engine, backend, dtype, quantization and batching policy producing comparable results |
| Test de coupure | Comparaison bit à bit entre exécution monolithique et distribuée | Cut test | Bit-by-bit comparison between monolithic and distributed execution |
| Plancher de bruit | Écart mesuré entre deux exécutions monolithiques sur des matériels différents | Noise floor | Measured deviation between two monolithic executions on different hardware |
| KAT | Test à réponse connue : exécution d'une partition de référence sur une entrée fixée | KAT (Known-Answer Test) | Execution of a reference partition on a fixed input |
| Options de sortie A à D | Lieu de la tête de sortie et de l'échantillonnage (§3.5, §9.5) | Output options A to D | Where the output head and sampling live (§3.5, §9.5) |
| Travail validé (W) | Couches × tokens exécutés, admis, non contestés, valorisés en millisecondes de référence | Validated work (W) | Layers × tokens executed, admitted, uncontested, valued in reference milliseconds |
| Engagement de sortie | Empreinte signée des sorties d'un étage, conservée pour audit différé | Output commitment | Signed fingerprint of a stage's outputs, kept for deferred audit |
| SSM / MoE | Architecture à état récurrent / architecture à experts activés par token | SSM / MoE | Recurrent-state architecture / architecture with per-token activated experts |