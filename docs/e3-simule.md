# E3 sous réseau simulé (T-068)

**Verdict : réussi sous simulateur.** Sur les 16 cas du §17.2, l'ITL médiane du M1 s'écarte d'au plus 6,1 % de la prévision, pour 20 % admis. Les tokens sont identiques dans toutes les séries. Le critère de 1 ms de surcoût par saut sur LAN reste non évalué, car il demande deux machines (T-039).

## Montage

Les étages `[0, 14)` et `[14, 28)` du M1 signé tournent sous Windows sur une RTX 5090. Leur lien Noise traverse deux espaces réseau de WSL2, reliés par une vraie connexion TCP. `netem` y applique dans le noyau la moitié du RTT, le débit et les pertes, à chaque sens. Le client partage la machine du premier étage. Le débit est donc bridé dans les deux directions.

L'émulateur est contrôlé avant chaque cas : RTT mesuré à moins de 0,5 ms de la consigne, débit utile de 95,6 % de la consigne à cause des en-têtes, et paquets réellement perdus dans chaque cas à 0,5 %.

## Prévision

`ITL = ITL médiane sur lien nu + RTT + octets des deux trames ÷ débit`

La trame aller fait 7 282 octets par token, comme en E4, et la réponse 236. Les en-têtes Noise, TCP, IP et Ethernet sont ajoutés. L'étalonnage (28,6 ms) précède les 16 cas et aucun d'eux ne sert à l'ajuster. Les cas passent dans un ordre tiré au hasard, en trois blocs. Le témoin sur lien nu reste entre 28,3 et 29,5 ms après chaque bloc.

## Résultats

ITL en millisecondes, 192 intervalles par cas. [Rapport complet](../bench/results/t068_e3_m1_netem.json).

| RTT | Débit (Mbit/s) | Prévue | Médiane, sans perte | Médiane, 0,5 % | p95, sans perte | p95, 0,5 % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0,4 | 20 | 32,2 | 32,1 | 31,9 | 36,7 | 35,7 |
| 0,4 | 100 | 29,6 | 29,5 | 29,9 | 33,3 | 34,9 |
| 10 | 20 | 41,8 | 42,2 | 41,7 | 47,0 | 46,4 |
| 10 | 100 | 39,2 | 39,3 | 39,7 | 41,4 | 44,5 |
| 30 | 20 | 61,8 | 63,0 | 63,7 | 68,2 | 69,6 |
| 30 | 100 | 59,2 | 60,7 | 60,4 | 66,5 | 89,8 |
| 60 | 20 | 91,8 | 97,3 | 97,3 | 99,3 | 100,0 |
| 60 | 100 | 89,2 | 94,4 | 94,4 | 97,0 | 96,6 |

- À 60 ms, la mesure dépasse la prévision d'environ 5 ms, avec ou sans perte. La cause n'est pas établie. Un GPU qui ralentit pendant les attentes est une piste à vérifier.
- Les pertes touchent peu de tokens : la médiane ne bouge pas, alors que la moyenne et le p95 peuvent monter (30 ms, 100 Mbit/s). Le modèle n'a pas de terme de perte et ne prévoit pas la queue.
- À 60 ms et 20 Mbit/s, ce pipeline M1 à deux étages donne environ 10 tokens/s. Ce chiffre ne dit rien de M2.

## Limites

Pas de gigue, de trafic concurrent, d'asymétrie ni de NAT. Prompt court de 32 tokens et contexte sous 100 tokens. Les deux étages partagent un GPU et calculent l'un après l'autre. Un simulateur ne remplace ni T-039 ni T-047.

## Reproduire

Windows 11 avec WSL2 (Ubuntu, `iproute2`, module `sch_netem`) :

```
py -m bench.t068_e3_m1 PARTITIONS CLES TOKENIZER --report RAPPORT
```

Le banc crée en root, dans WSL, l'espace réseau `p2pinfer-e3` et l'interface `e3root`, puis les supprime. Il n'écoute que sur la boucle locale.
