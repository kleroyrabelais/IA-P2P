# T-360 · Paliers du KV : restaurer ou recalculer

Comparaison du KV de M1 (Qwen2.5-7B, BF16, 28 couches) gardé en VRAM, descendu en
RAM ou sur NVMe chiffré, face au recalcul du préfixe. La règle est celle du
CDC §10.3 : restaurer seulement si c'est moins cher que recalculer.
[Rapport](../bench/results/t360_kv_tiers_rtx5090.json), un passage du 19 décembre 2026
sur RTX 5090, manifeste signé `32b07a0d…`, 30 répétitions par bras après trois
chauffes, ordre tiré au sort.

## Coût d'une reprise

Durée médiane jusqu'aux logits du token suivant, en ms, p95 entre parenthèses.

| Positions | KV | VRAM | RAM | NVMe chiffré | Recalcul direct |
|---:|---:|---:|---:|---:|---:|
| 128 | 7 Mio | 23,3 (31,3) | 26,0 (33,0) | 34,0 (60,1) | 23,8 (30,9) |
| 512 | 28 Mio | 23,2 (30,1) | 28,7 (34,6) | 43,5 (58,4) | 51,5 (52,6) |
| 2 048 | 112 Mio | 24,6 (32,6) | 34,8 (43,0) | 77,7 (87,7) | 249,1 (250,2) |

Le recalcul direct est un seul Prefill de n + 1 tokens, dont on ne calcule que les
derniers logits. C'est le recalcul le moins cher disponible. Les autres variantes du
rapport paient un Decode évitable et ne servent pas au verdict.

## Verdict

Le verdict n'est donné que si les intervalles p05–p95 sont disjoints. Le bilan ajoute
à la reprise la descente vers le palier, la libération de la VRAM et l'effacement.

| Positions | RAM, reprise | RAM, bilan | NVMe, reprise | NVMe, bilan |
|---:|---|---|---|---|
| 128 | indécis | indécis | recalculer | recalculer |
| 512 | restaurer | restaurer | indécis | recalculer |
| 2 048 | restaurer | restaurer | restaurer | restaurer |

Aucun seuil n'est déduit entre ces trois longueurs.

## Même budget de VRAM, huit sessions

Huit sessions de 2 048 positions se partagent quatre places en VRAM. Trois passages de
32 accès, éviction de la session la plus ancienne, descentes comptées dans les accès.

| Politique | Accès médian | p95 | Total par passage | Recalculs sur 96 accès | Mémoire allouée |
|---|---:|---:|---|---:|---:|
| VRAM, sinon recalcul | 237,6 ms | 248,1 ms | 4,5 à 5,4 s | 57 | 448 Mio |
| VRAM + RAM | 40,9 ms | 257,4 ms | 2,2 à 3,5 s | 24 | 784 Mio |
| VRAM + RAM + NVMe | 40,9 ms | 136,8 ms | 1,6 à 2,1 s | 0 | 1 124 Mio |

Seul le budget de **VRAM** est constant. Les deux dernières politiques utilisent 1,75 et
2,51 fois plus de mémoire au total. Leurs gains de 1,75 et 2,60 sur le temps des accès
s'achètent donc avec cette mémoire. Ils dépendent aussi de l'ordre des accès, publié
dans le rapport.

## Contrôles

- Pour VRAM, RAM et NVMe, octets KV et logits du token suivant identiques bit à bit à
  la session non interrompue, à chaque reprise.
- Fichiers chiffrés en AES-256-GCM, clé par descente gardée en mémoire. Le chiffrement
  lie le contenu à l'identité de rejeu, à la session, à la couche et à la longueur.
  Altération, troncature ou mauvaise identité sont refusées avant toute écriture dans
  le cache GPU (`tests/test_t360_kv_tiers.py`).
- Lecture et écriture sans cache Windows, vérifiées par le refus d'une écriture non
  alignée. Le banc s'arrête si ces drapeaux sont refusés.
- À la fin : aucune session, aucun fichier temporaire.

## Limites

- Un GPU, un processus, modèle complet, prompts synthétiques. Rien n'est mesuré sur un
  étage partiel, sur le LAN ou sous charge.
- La reprise va jusqu'au token suivant, pas jusqu'à la réponse d'un second tour de chat.
- Le recalcul direct utilise d'autres noyaux que le Decode : ses logits s'écartent
  de 1,03 au plus du témoin. Le recalcul n'est donc pas une reprise bit à bit.
- Lecture, déchiffrement et copie se suivent sans recouvrement. La relecture est proche
  de l'écriture : le cache interne du SSD n'est pas exclu.
- La mémoire allouée exclut 4 Mio de tampon GPU, 896 Mio de KV de contrôle propres au
  banc et les temporaires du moteur.
- L'effacement physique du SSD, des copies de clé d'OpenSSL et des temporaires CUDA
  n'est pas garanti.
- Le banc agit sur des attributs internes du moteur. Aucune rétention M1 n'est livrée
  en production, et l'accès d'un worker confiné à un cache disque reste à décider (T-064).
- Les formats Q8 et Q4 et leur qualité relèvent de T-090, les essais exhaustifs
  d'effacement de T-361.

## Reproduction

Environ 2 min 30, dont 106 s de mesures. GPU sans autre calcul, 23 Gio de VRAM libres.

```powershell
$env:PYTHONPATH="src"
py -m bench.t360_kv_tiers --essai
py -m bench.t360_kv_tiers
```
