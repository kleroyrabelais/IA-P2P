# T-071 · Régulation et mesure LAN CPU

Sur les deux PC Windows, utiliser le même checkout avec les dépendances LAN du projet.
Remplacer les adresses d'exemple par celles du principal puis du Ryzen.
Sur le Ryzen, lancer en premier

```powershell
py -m bench.t071_lan ryzen 192.168.1.10
```

Après « Worker CPU prêt », lancer sur le principal

```powershell
py -m bench.t071_lan principal 192.168.1.20 --report .\t071.json
```

TCP 49381, IPv4 privées distinctes du même /24, écoute sur l'adresse locale sélectionnée
pour le pair et filtrage de sa source. Utiliser un LAN direct sans routage VPN ni
redirection de port. Le contrôle du préfixe ne vérifie pas le chemin physique.
Confirmer par OUI des deux côtés uniquement si les huit groupes sont identiques.
Un appairage éphémère commun authentifie quatre connexions Noise distinctes.
Le rapport remplace le fichier indiqué après succès. Sans fichier, le principal affiche le JSON.

## Protocole T-326

Environ 28 s hors appairage. Chaque sens est testé séparément. Deux secondes au repos
(sondes seules) précèdent six fenêtres chargées de deux secondes dans l'ordre
FIFO, équitable, équitable, FIFO, FIFO, équitable. Trois sessions TCP concurrentes
restent alimentées par un ordonnanceur unique. Un quatrième canal sonde le RTT
applicatif chiffré par écho toutes les 50 ms au mieux, sans sondes simultanées.
Les blocs synthétiques de 16 Kio sollicitent le transport sur CPU, sans modèle ni GPU.
On sature le budget logiciel. Le test ne cherche à épuiser ni le processeur ni la carte réseau.

- Témoin FIFO sans partage équitable. Chaque lot disponible représente quatre blocs du
  premier producteur, deux du deuxième et un du troisième. Seul le plafond global
  de sécurité limite ces rafales de 112 Kio.
- Mode équitable. Les trois mêmes producteurs ont toujours des données disponibles.
  Un crédit par session et un choix au plus faible volume servi répartissent le budget.
  Le seau contient au maximum 32 Kio.
- Mode manuel identique à 80 % de 25 Mbit/s conventionnels, soit 2 500 000 octets/s
  utiles plus le crédit initial. Maximum absolu de 320 blocs par fenêtre, 60 Mio
  utiles sur l'essai complet. En-têtes, chiffrement, sondes et retransmissions en sus.

Le témoin impose donc une asymétrie reproductible (Jain théorique 49/63).
L'essai compare deux politiques complètes, incluant la taille des rafales.
Il ne mesure ni l'équité spontanée de TCP ni l'effet isolé du seul lissage.
Un LAN rapide pourra présenter très peu de hausse du RTT. Aucun gain n'est présumé.

## Lecture du JSON et T-327

Dans chaque sens, `idle_rtt_ms` décrit le repos. Chaque mode contient les essais
`runs`, les débits utiles cumulés et par session en Mbit/s décimaux
(octets reçus et confirmés × 8 / durée en secondes / 1 000 000), et Jain
(somme des débits au carré divisée par le nombre de sessions et la somme des carrés).
La durée inclut la confirmation finale des volumes. Les débits et Jain sont résumés
sur trois essais. Les RTT sont regroupés par mode, avec effectif, médiane et p95
au rang supérieur. Les deltas signés retranchent le même quantile au repos.
Le p95 de trois débits est leur maximum. Les horloges monotones restent locales à
l'émetteur. Le récepteur vérifie les volumes, pas les temps annoncés par son pair.

Un flux attendu à débit nul compte dans Jain. Une session hors essai est exclue.
Un ensemble vide, tous les débits nuls, un compteur absent ou une fenêtre sans
RTT invalident la mesure. Une rupture interrompt le banc.

## Utilisation de FairPacer (§7.3–7.4)

Un seul émetteur appelle `request` avec une taille en octets, puis `poll` avec
une horloge monotone en secondes. Il renouvelle les demandes encore actives avant
l'appel suivant et retire les autres avec `cancel`. Les données restent chez le
producteur. Une seconde demande en attente ou la limite de sessions provoque
`E_BACKPRESSURE`. Dans une classe, le retard entre flux continuellement demandeurs
est borné par la taille maximale d'un bloc. Les flux inactifs ne cumulent aucun droit.

Le plafond (70 à 85 %) régule Prefill et stockage. Urgent puis Decode sont prioritaires,
débitent le crédit disponible et peuvent dépasser ce plafond pour éviter tout délai
applicatif. Le banc n'utilise que Prefill pour les données. Hors mode manuel,
appeler `observe` avec les RTT de repos et de charge en ms à chaque fenêtre.
Au-delà de +25 ms ou +50 %, suspendre le stockage, puis réduire le débit Prefill
à 75 % du plafond si la hausse persiste. Deux fenêtres consécutives à +12,5 ms
et +25 % au plus restaurent un palier. Le plafond configuré reste fixe.

Tests unitaires sans réseau avec `py -m pytest -q tests/test_pacing.py`.

## Résultats Windows sur deux PC

[Mesures brutes](../bench/results/t071_lan_windows.json), trois passages par mode et par sens.
Le RTT au repos vaut 4,15 ms en médiane dans chaque sens.

| Émetteur | Mode | Mbit/s médians par flux | Jain médian | RTT médian / p95 (ms) |
|---|---|---|---:|---:|
| Principal | FIFO | 11,48 / 5,74 / 2,87 | 0,778 | 5,99 / 7,75 |
| Principal | Équitable | 6,72 / 6,66 / 6,66 | 0,99998 | 4,37 / 6,51 |
| Ryzen | FIFO | 11,48 / 5,74 / 2,87 | 0,778 | 3,94 / 5,57 |
| Ryzen | Équitable | 6,66 / 6,66 / 6,66 | 1 | 3,59 / 4,88 |

Le débit utile total médian régulé vaut 20,04 puis 19,99 Mbit/s.
Le crédit initial permet un léger dépassement sur deux secondes.
La comparaison porte sur la saturation du budget logiciel par des flux synthétiques.
La capacité physique du Wi-Fi reste inconnue.
