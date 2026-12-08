# ADR-0008 — Modèles : M1 = 7–8B instruct, M2 choisi par la règle du §1.6

- **Contexte :** CDC §1.5, §1.6. Deux modèles jouent deux rôles distincts dans les expériences.
- **Options :** (a) un seul modèle pour tout ; (b) M1 valide l'équivalence de coupure, M2 démontre
  l'intérêt mémoire via la règle `poids + KV + workspace + marge > VRAM_utile(hôte)` et
  `≤ Σ VRAM_utile(hôtes)`.
- **Choix :** (b). M1 : 7 à 8B instruct ; M2 : modèle dense connu au profil de banc (≈ 12–14B en S,
  ≈ 24B en M, ≈ 30–32B en L, quantifié 4 bits ≈ 0,6 o/paramètre en estimation).
- **Conséquences :** un modèle qui tient sur un seul hôte ne démontre pas l'intérêt de la
  distribution ; le choix final de M2 est révélé par licence, architecture et disponibilité.