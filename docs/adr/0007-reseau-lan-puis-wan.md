# ADR-0007 — Réseau : LAN d'abord, privé WAN ensuite, public hors MVP

- **Contexte :** CDC §1.5, §4, §12.1. Le modèle de menace et le contrôle d'accès sont plus simples
  sur un réseau maîtrisé.
- **Options :** (a) ouvert dès le départ ; (b) LAN d'abord, privé WAN ensuite, public hors MVP.
- **Choix :** (b). Contrôle d'accès et débogage plus simples ; le but est « rendre possible, pas
  accélérer » (§0.1), aucun gain WAN n'est promis.
- **Conséquences :** l'ouverture publique exige un audit indépendant préalable (§12.1) ; les mesures
  réseau (§7.7) commencent en LAN.