# T-042 · E6, Prefill compressé sur M1

Mesures du 19 décembre 2026 sur RTX 5090, M1 signé (Qwen2.5-7B BF16, manifeste
`32b07a0d…`), coupure à la couche 14. Rapports [qualité](../bench/results/t042_quality_rtx5090.json)
et [TTFT](../bench/results/t042_ttft_netem.json).

**État : le gain de temps est démontré sous simulateur, la qualité n'est pas jugée.**
Aucun seuil de KL ni de perplexité n'est fixé pour M1. Le mode reste NONE.

## TTFT à 20 Mbit/s et 30 ms de RTT

Médiane de quatre passages, conversions et calcul compris.

| Positions | Mode | TTFT | Étendue | Gain | Conversions | Octets utiles |
|---:|---|---:|---|---:|---:|---:|
| 512 | BF16 natif | 1 631 ms | 1 624 à 1 633 | — | — | 3 670 016 |
| 512 | INT8 naïf | 871 ms | 869 à 873 | 46,6 % | 13,3 ms | 1 837 100 |
| 512 | INT8 mixte | 895 ms | 893 à 903 | 45,1 % | 12,2 ms | 1 902 636 |
| 2 048 | BF16 natif | 6 473 ms | 6 414 à 6 501 | — | — | 14 680 064 |
| 2 048 | INT8 naïf | 3 470 ms | 3 436 à 3 502 | 46,4 % | 53,5 ms | 7 348 268 |
| 2 048 | INT8 mixte | 3 559 ms | 3 550 à 3 567 | 45,0 % | 50,6 ms | 7 610 412 |

La prévision, figée avant la série, s'écarte de 2,5 % au plus. Le critère de temps du
CDC §9.8 est rempli dans les quatre cas compressés. Le premier token est le même que
sans compression à chaque passage, sur deux prompts seulement.

## Écarts de qualité

Calibration sur huit suites du CDC v8, contrôle sur huit suites tirées de quatre autres
documents du dépôt, sans séquence commune de 13 tokens. Prefill de 512 positions, soit
4 096 positions de contrôle, puis 32 pas de Decode natif par suite.

| Mode | KL moyenne (nats) | Pire suite | Perplexité | Même token le plus probable | Premier token, 8 suites |
|---|---:|---:|---:|---:|---:|
| BF16 natif | 0 | 0 | 17,513 | 100 % | 8 |
| INT8 naïf | 0,01238 | 0,01535 | 17,560 | 95,4 % | 7 |
| INT8 mixte, 128 canaux | 0,00484 | 0,00755 | 17,518 | 97,3 % | 7 |

Pendant le Decode natif qui suit un Prefill compressé, la KL moyenne est de 0,0060 en
mixte et 0,0082 en naïf : l'erreur reste présente dans le KV du second étage.

Les 128 canaux FP16 ont été choisis sur la calibration seule, parmi 8, 32 et 128, puis
gelés avant le contrôle. C'est le plus grand budget essayé. Un budget supérieur pourrait
faire mieux, il n'a pas été testé.

## Ce qui manque pour clore E6

1. Un responsable H fixe les seuils M1 de KL et de perplexité (§9.8), avec leur motif.
   Les budgets du modèle de développement ne se transposent pas.
2. Le contrôle est rejoué sur **de nouveaux textes**. Les résultats ci-dessus étant
   publiés, ce corpus ne peut plus servir de contrôle indépendant à un seuil choisi après.
3. Si le résultat est favorable, les canaux sont publiés dans un manifeste signé, qui
   porte aujourd'hui une liste vide. Le worker n'annonce que NONE.

## Limites

- Lien simulé par netem dans WSL2, sans perte, deux étages sur un seul GPU. Ce n'est ni
  un WAN ni une mesure entre deux hôtes.
- Connexion TCP réutilisée : le TTFT d'une connexion neuve n'est pas mesuré.
- Prefill envoyé en un bloc. Le gain ne se transpose pas à un Prefill découpé.
- Corpus étroit, documentation technique d'un seul projet.
- Le profil ne vaut que pour cette révision, cette coupure et cette classe numérique.

## Reproduction

Dans cet ordre, GPU libre. Environ une minute puis deux minutes. Le second banc utilise
WSL2 et le profil gelé par le premier.

```powershell
$env:PYTHONPATH="src"
py -m bench.t042_quality
py -m bench.t042_ttft
```
