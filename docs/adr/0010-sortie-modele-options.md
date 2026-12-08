# ADR-0010 — Sortie du modèle : option A au MVP, option D pour les profils confidentiels

- **Contexte :** CDC §1.5, §3.5, §9.5. Le lieu de la tête de sortie et de l'échantillonnage détermine
  le trafic retour par token et le niveau de confidentialité.
- **Options :** A (échantillonnage sur le dernier nœud), B (top-k approximatif), C (logits complets),
  D (tête locale sur GPU client).
- **Choix :** option A au MVP sur réseau privé de confiance ; option D pour les profils confidentiels
  à partir de la Phase 3.
- **Conséquences :** trafic minimal au MVP (§3.5 : quelques octets/token en A contre ≈ 250 Kio en C) ;
  le coût et la confiance de chaque option sont chiffrés en §3.5 et §9.5 ; la décision est révisée
  d'après les expériences E5 et E8 (§17.2).