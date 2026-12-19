# T-092 · T-364 · T-365 — Évaluation locale sur CPU

**Décision (CDC §7.6 et §12).** La politique expérimentale `local_test_v1`
refuse toujours la confiance de production (`production_trusted=false`,
`production_error=E_UNTRUSTED`), même pour `valid_test_only`. Aucun changement
de placement ni de niveau de confidentialité. Aucun repli automatique.

## Politique de test

Le vérificateur configure hors bande une clé publique Ed25519 de test,
une empreinte attendue de 32 octets et un défi de 32 octets. Il rejette
avant vérification tout format incorrect ou toute autre racine. Le corps
signé contient le domaine versionné, la clé publique, l'empreinte, le défi
et deux dates Unix en secondes (entiers non signés big-endian). Taille
fixe de 192 octets, dont 64 de signature. Après vérification Ed25519 avec
`cryptography`, le contexte doit correspondre et l'heure locale appartenir
à [émission, expiration), sans tolérance. Plafond expérimental de 300 s.
Il ne s'agit pas d'un certificat d'adhésion au réseau.

## Mesures locales

Exécuter depuis la racine avec Python ≥ 3.11 et les dépendances du dépôt.

```powershell
py -B -m pytest -q -p no:cacheprovider tests/test_t092_attestation.py
py -B bench/t092_attestation.py
```

19 tests réussis en 0,30 s. Le banc exporte sur stdout un tableau JSON
agrégé sans clé, empreinte, défi, preuve ni identifiant matériel.

| Verdict | Évaluations | Médiane (µs) | p95 (µs) |
| --- | ---: | ---: | ---: |
| valid_test_only | 1 000 | 50,8 | 95,2 |
| expired | 1 000 | 51,1 | 86,5 |
| unknown_root | 1 000 | 0,7 | 0,8 |
| bad_signature | 1 000 | 51,2 | 85,3 |

Une série par cas, 20 appels de chauffe exclus, p95 au rang 950.
Temps écoulé par appel avec `perf_counter_ns`, hors génération des clés,
signature, lecture de l'heure et export. Preuves synthétiques réutilisées
à heure fixe. La racine inconnue est écartée avant le calcul Ed25519.
Les 4 000 verdicts mesurés correspondent aux attentes. Les temps dépendent
de la charge locale.

## Limites et retrait

La signature authentifie une déclaration de test. L'empreinte est celle
d'une chaîne synthétique. Aucune mesure de machine, enclave, isolation,
confidentialité ou intégrité du calcul n'est établie. Absence de chaîne
constructeur, révocation, horloge protégée et registre anti-rejeu. Un défi
différent invalide la preuve, mais le même défi permet sa réutilisation
pendant la fenêtre. Aucune mesure réseau ni inférence. Pour retirer
l'expérience, cesser d'appeler le banc. Aucun état persistant ni branchement
au moteur.
