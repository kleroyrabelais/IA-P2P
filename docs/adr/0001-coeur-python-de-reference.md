# ADR-0001 — Cœur de référence en Python / PyTorch

- **Contexte :** CDC §1.5 retient PyTorch avec code de modèle contrôlé comme moteur de référence. L'agent
  hôte est prévu en Rust (§2.3), mais la Phase 0 doit d'abord valider protocole et équivalence de coupure.
- **Options :** (a) tout en Rust dès le départ ; (b) cœur de référence Python, agent Rust ensuite.
- **Choix :** (b). Protocole, manifeste, aléa, admission et moteur sont écrits en Python (`src/p2pinfer`)
  avec des vecteurs de conformité (`conformance/`) qui serviront de contrat à l'implémentation Rust.
- **Conséquences :** l'implémentation Rust devra passer les mêmes vecteurs (§16.4). Le Python reste la
  référence des tests de coupure.
