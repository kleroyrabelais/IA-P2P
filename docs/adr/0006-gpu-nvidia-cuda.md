# ADR-0006 — GPU : NVIDIA / CUDA d'abord

- **Contexte :** CDC §1.5. Le dimensionnement mémoire (§1.6, §10.1) et la classe numérique dépendent
  du backend.
- **Options :** (a) multi-vendeurs dès le MVP ; (b) NVIDIA / CUDA d'abord.
- **Choix :** (b). Moins de pilotes et de backends à qualifier ; les classes numériques restent
  comparables via les vecteurs KAT (§5.7, §16.3).
- **Conséquences :** AMD, Intel et Apple sont ajoutés après stabilisation ; chaque backend ajoute une
  classe numérique épinglée dans le manifeste.