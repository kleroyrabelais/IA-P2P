# ADR-0012 — Données : aucun prompt, token ni activation dans la télémétrie par défaut

- **Contexte :** CDC §1.5, §12.4, §15.4. La minimisation des données doit valer dès le prototype.
- **Options :** (a) télémétrie riche pour le diagnostic ; (b) aucun prompt, token ni activation dans
  la télémétrie par défaut.
- **Choix :** (b). Minimisation dès le prototype ; les métriques de session (§15.2) portent des
  agrégats, pas du contenu.
- **Conséquences :** toute politique plus permissive exige une décision documentée avant la bêta ;
  les niveaux de confidentialité (§12.4) restent demandés par session et refusés explicitement s'ils
  ne sont pas négociés.