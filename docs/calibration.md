# Calibration et négociation expérimentales du Prefill

T-072 (T-328 à T-331) et T-073 (T-332 et T-333), CDC v8 §7 et §9.8.
Le banc utilise [MX01](codec-prefill.md) et le moteur de référence CPU.
Il ne change ni le protocole public, ni le manifeste dev, ni le worker.

## Reproduire T-072

```powershell
py -m bench.t072_calibration --seed 72 --cut 3 --report reproduction.json
py -m pytest -q tests/test_calibration.py tests/test_codec_negotiation.py tests/test_prefill_codec.py
```

Le [rapport de référence](../bench/results/t072_calibration.json) utilise
PyTorch 2.15.0+cu134 sur CPU, un thread, ModelConfig par défaut sauf BF16 et
contexte 512. La graine des poids définit la révision. La coupure 3 sépare
[0, 3) avec embedding et [3, 6) avec tête. Chaque partition est chargée après
vérification du manifeste signé et des poids. Chaque passe part d’un KV vide.

Chaque suite est formée des 513 premiers octets de SHAKE-256 appliqué à
`t072/g/i` en ASCII, avec g égal à 0 pour la calibration et 1 pour le contrôle,
et i de 0 à 3 en décimal. Chaque octet représente un identifiant du vocabulaire
dev. Les huit entrées de 512 positions doivent être distinctes, même si seule
la dernière cible diffère. Le vocabulaire est commun. Le banc réseau utilise
g = 2 et i = 0.

Sur la calibration seule, on classe les colonnes du résidu par maximum absolu
décroissant, puis par indice croissant en cas d’égalité. Les quatre premières
restent en FP16 (indices 1, 26, 34, 60). Ce budget fixe laisse 60 colonnes INT8.
Sur le contrôle, la seconde partition reçoit successivement le résidu BF16
et sa reconstruction MX01. Les deux passes utilisent les mêmes cibles décalées
d’une position. Les log-probabilités sont calculées en FP64 sur tout le
vocabulaire. La KL en nats est la moyenne des sommes de p × (log p − log q)
avec p natif et q reconstruit. Chaque perplexité est l’exponentielle de la
perte moyenne sur les 2 048 cibles.

| Critère fixé avant contrôle | Mesure | Seuil strict |
| --- | ---: | ---: |
| KL moyenne | 0,00005009 | 0,0001 |
| Écart absolu de perplexité | 0,04185 | 0,25 |

La perplexité passe de 424,7790 à 424,7371. Les seuils sont des budgets
expérimentaux pour ce petit modèle à poids aléatoires. Le signe de la variation
ne démontre aucun gain linguistique. Les deux critères doivent passer.
En cas d’échec, la CLI écrit les mesures puis retourne un code non nul.

Le profil v1 est une annexe locale au manifeste. Ed25519 signe le domaine
`p2pinfer/dev/MX01/v1` suivi d’un octet nul et du JSON de `profile` trié,
compact, ASCII, sans NaN. Le condensat négocié couvre ces mêmes octets.
Les résumés externes ne déterminent jamais la décision. La clé dev est
publique et reproductible, donc sans garantie d’origine en production.
Changer la révision ou la coupure exige une nouvelle calibration. Ne pas
remplacer le rapport commun par une reproduction locale sur un seul poste.

## Lancer T-073 sur deux machines

Prévoir les mêmes sources, le rapport de référence identique et la dépendance
LAN existante (Noise) sur les deux postes. Les adresses privées doivent partager
les trois premiers octets. TCP 49381 doit être accessible au principal.

Sur le Ryzen, démarrer le récepteur et attendre « Worker CPU prêt ».

```powershell
py -m bench.t073_lan ryzen 192.168.1.96
```

Dans les 180 secondes, lancer sur le principal.

```powershell
py -m bench.t073_lan principal 192.168.1.27 --report bench/results/t073_lan.json
```

Comparer les huit groupes sur les deux écrans. Saisir `OUI` sur chacun
uniquement si les empreintes concordent. Les pairs utilisent l’appairage
éphémère de T-038 et le canal Noise authentifié. Ils vérifient chacun leur
profil local, échangent deux offres de taille fixe et confirment le condensat
des offres ordonnées et du mode. Une version, phase ou capacité inconnue,
un Decode compressé ou un désaccord de profil font échouer le banc.

Le débit de décision est **modélisé à 20 Mbit/s**. Chaque poste mesure son
coût local médian sur sept conversions après une chauffe. Le principal mesure
l’encodage et le Ryzen le décodage. Si le coût cumulé atteint le temps de
transfert économisé ou si la qualité échoue, le mode reste NONE.

Le principal envoie la référence BF16 puis le flux négocié. Le Ryzen vérifie
le flux par réencodage de la référence et renvoie le condensat de la
reconstruction que le principal compare à la sienne. Les tailles attendues
sont déterminées localement. En mode mixte, `saved_bytes` vaut
65 536 − 36 908 = 28 628 octets (43,68 %), en-tête MX01 compris. En mode
NONE, il vaut zéro. Ce différentiel par activation exclut la référence
supplémentaire, les contrôles et les surcoûts Noise et TCP.

Le test sur paire de sockets locale vérifie le chemin applicatif. Seul un
lancement sur les deux postes valide le LAN. Le banc ne bride pas le lien,
ne mesure ni débit utile ni TTFT et ne valide pas E6. T-042 reste nécessaire
avant activation dans le worker, avec comparaison INT8 naïf et mixte.

### Passage entre les deux PC Windows

Le [rapport T-073](../bench/results/t073_lan_windows.json) confirme
`INT8_MIXED` aux deux extrémités, avec 77,2 µs d'encodage sur le principal
et 154,9 µs de décodage sur le Ryzen. Les deux pairs ont vérifié le profil,
la décision et la reconstruction. Le paramètre de coût de 20 Mbit/s reste
une hypothèse explicite de la décision.
