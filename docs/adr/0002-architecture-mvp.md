# ADR-0002 — Architecture du MVP : Transformer decoder-only dense

- **Contexte :** CDC §1.5. Le MVP doit réduire les variables pour valider le contrat d'activation
  entre partitions (équivalence de coupure, §9.7).
- **Options :** (a) toute architecture dès le départ ; (b) Transformer decoder-only dense,
  batch 1 d'abord, liste blanche d'architectures testées.
- **Choix :** (b). Le format de frontière `[start, end)` semi-ouvert (§6.2) et la formule KV
  (§10.2) sont définis pour un attention globale GQA ; MLA, attention locale, hybride et SSM
  demandent une estimation mesurée par token dans le manifeste.
- **Conséquences :** autre architecture possible après les expériences M1/M2 (§17.2) ; chaque
  famille ajoutée à la liste blanche exige ses vecteurs de conformité.