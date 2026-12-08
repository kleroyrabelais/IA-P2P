# ADR-0013 — Traçabilité des décisions : une fiche courte par décision structurante

- **Contexte :** CDC §1.5 (« Traçabilité des décisions ») et §1.5 du tableau : chaque décision
  structurante fait l'objet d'une fiche courte (contexte, options, choix, conséquences) dans le dépôt.
- **Options :** (a) décisions consignées uniquement dans le cahier des charges ; (b) une fiche ADR
  par ligne du tableau §1.5, réversible et auditable.
- **Choix :** (b). Les fiches `docs/adr/0001` à `0013` couvrent les 13 lignes du tableau §1.5
  (0001 : cœur Python de référence — moteur de référence).
- **Conséquences :** toute décision ultérieure structurante ajoute une fiche numérotée ; le choix reste
  révélé par la colonne « Condition de révision » du CDC §1.5, sans réécriture d'ADR publiés.