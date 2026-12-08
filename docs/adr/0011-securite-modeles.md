# ADR-0011 — Sécurité des modèles : aucun code distant, trust_remote_code désactivé

- **Contexte :** CDC §1.5, §12. Une entrée réseau, un manifeste ou un tenseur est non fiable (§0.4) ;
  l'exécution de code issu d'un modèle est hors périmètre.
- **Options :** (a) accepter `trust_remote_code` pour la commodité ; (b) aucun code distant, gabarits
  de chat évalués par un moteur sandboxé ou précompilés, dépendances et parseurs épinglés.
- **Choix :** (b). Évite l'exécution automatique de code tiers.
- **Conséquences :** le support d'une nouvelle famille de modèle n'entre dans la liste blanche qu'après
  audit ; les vecteurs `conformance/manifests/trust_remote_code_*.json` sont normatifs et doivent
  rester refusés explicitement (§7.6).