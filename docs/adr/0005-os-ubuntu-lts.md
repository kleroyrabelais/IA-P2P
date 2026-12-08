# ADR-0005 — OS : Ubuntu LTS d'abord, Windows 11 ensuite

- **Contexte :** CDC §1.5. La matrice de diagnostic doit rester petite pendant la Phase 0.
- **Options :** (a) supporter tous les OS dès le départ ; (b) Ubuntu LTS d'abord, Windows 11
  ensuite (Job Objects, TDR, tests GPU dédiés).
- **Choix :** (b). Un seul OS de référence réduit les variables non maîtrisées (pilotes,
  Ordonnanceur, limites mémoire).
- **Conséquences :** Windows arrive après stabilisation, avec ses propres tests GPU et sa gouverne
  mémoire (§5.5) ; la capacité de l'équipe peut faire évoluer cet ordre.