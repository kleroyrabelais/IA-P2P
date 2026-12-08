# ADR-0004 — Moteur de production unique, choisi en fin de Phase 0

- **Contexte :** CDC §1.5. Maintenir deux runtimes de production trop tôt double la surface de
  diagnostic (classes numériques, tolérances, KV).
- **Options :** (a) deux moteurs de production dès le MVP ; (b) un seul, choisi à la fin de la
  Phase 0 d'après les expériences du §17.2.
- **Choix :** (b). Le cœur Python de référence (ADR-0001) sert de contrat pendant la Phase 0.
- **Conséquences :** le second moteur devient une intégration ultérieure, jamais une exigence du MVP ;
  la classe numérique reste tracée dans le manifeste et les vecteurs KAT.