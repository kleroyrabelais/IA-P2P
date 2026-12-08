# ADR-0003 — Moteurs comparés : llama.cpp RPC, vLLM derrière adaptateurs

- **Contexte :** CDC §1.5 et §9.2. Le projet doit comparer des moteurs existants sans se lier trop tôt.
- **Options :** (a) ignorer les moteurs externes ; (b) llama.cpp RPC sur LAN de confiance uniquement,
  vLLM et autres derrière un adaptateur EngineAdapter (§9.1).
- **Choix :** (b). Le RPC llama.cpp est documenté comme fragile et non sûr ; le pipeline PyTorch
  amont est alpha ; la désagrégation vLLM est expérimentale. Aucun de ces états n engage le dépôt.
- **Conséquences :** un moteur n'est retenu que s'il prouve les six capacités du §9.2, pas seulement
  le chargement local du modèle ; évaluation par benchmarks reproductibles (§16.1).