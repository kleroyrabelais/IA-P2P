# T-089 · T-358 · T-359 — Reprise SSM locale (§17.1)

Essai réussi sur Torch 2.15.0+cu134, CPU uniquement, un fil intra-op.
[Mesures agrégées](../bench/results/t089_ssm_cpu.json). 17 tests ciblés réussis.

Modèle causal synthétique non entraîné, graine 89, vocabulaire de 32 entrées.
Pour chaque canal de l’embedding x, quatre modes suivent h = a h_précédent + b x.
La lecture x + somme(c h) alimente une projection vers le vocabulaire.
Avec |a| ≤ 0,95 et |b x| ≤ 0,25, chaque mode reste borné par 5 en arithmétique réelle.
Les 8 × 4 valeurs FP32 occupent 128 octets quelle que soit la position.
La sauvegarde ajoute 40 octets (format, empreinte des poids et de la configuration, prochaine position)
et 32 octets de somme de contrôle SHA-256. Ces tailles excluent poids, objets Python,
temporaires et historique conservé uniquement par le banc.

## Mesures

Sur 4 128 entrées synthétiques imposées (graine 358), l’oracle à matrices denses FP64
avec les mêmes poids donne le même top-1 partout. Écart absolu maximal des logits
de 1,281 × 10⁻⁷ au plus pour un seuil de 10⁻⁶. Chaque reprise dans une nouvelle
instance restitue tous les logits du suffixe et la sauvegarde finale bit à bit
par rapport au passage continu FP32.

| Position | Suffixe | Sauvegarde (o) | p50 (µs) | p95 (µs) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4 127 | 200 | 6,3 | 6,5 |
| 64 | 4 064 | 200 | 6,2 | 9,8 |
| 1 024 | 3 104 | 200 | 6,3 | 9,2 |
| 4 096 | 32 | 200 | 6,3 | 6,4 |

Par position, 10 restaurations de chauffe puis 200 chronométrées en mémoire
avec perf_counter_ns, contrôles et reconstruction inclus, hors initialisation,
sérialisation, disque et réseau. Médiane et 190e valeur ordonnée. Mesures locales
sensibles à la charge de la machine.

## Compatibilité et retour arrière

Une instance par session, CPU FP32, format SSM1 little-endian, plafond de 65 536 pas.
Troncature, surplus, corruption et valeurs invalides donnent E_MALFORMED,
format inconnu E_VERSION, autres poids E_MANIFEST_MISMATCH, décalage de position
E_INVALID_STATE et dépassement E_LIMIT. Le refus laisse l’état courant intact.
Pour revenir en arrière, restaurer le dernier point valide de la même session
et rejouer le suffixe depuis sa position. Sans point valide, rejouer depuis zéro
ou arrêter si les entrées manquent. La somme de contrôle ne garantit ni authenticité
ni appartenance à la session. Réserver ces sauvegardes à un environnement local fiable.

Prototype isolé, sans intégration EngineAdapter ni qualification des six capacités
T-061. Aucun résultat sur Mamba, modèle entraîné, génération libre, concurrence,
transport ou portabilité bit à bit entre machines. Aucun changement du moteur par défaut.

## Reproduction PowerShell depuis la racine

```powershell
$env:PYTHONPATH = "src"
py -m pytest -q tests/test_t089_ssm.py
py -m bench.t089_ssm_cpu
```
