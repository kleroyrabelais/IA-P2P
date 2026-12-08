# ADR-0009 — Contexte de recette : 4 096 tokens, puis 8 192 après mesure

- **Contexte :** CDC §1.5. Il ne faut pas confondre preuve du pipeline et test de contexte long.
- **Options :** (a) contexte maximal dès la recette ; (b) 4 096 tokens d'abord, 8 192 après mesure
  mémoire réelle.
- **Choix :** (b). Le KV par token est mesuré par architecture (§10.2) avant d'augmenter le contexte.
- **Conséquences :** la capacité KV réservée à l'admission (§10.3, §20.2) utilise le contexte mesuré ;
  un contexte plus long est une décision ultérieure, pas un défaut silencieux.