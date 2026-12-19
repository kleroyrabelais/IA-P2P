# T-077 et T-078 · Plan de réalisation

## T-077 — Réutiliser un préfixe privé (§8.9, §10.3, §12.3)

1. Vérifier le confinement de T-064 et le périmètre d'identité T-069 avant
   déploiement. Limiter le premier adaptateur au KV du moteur de développement
   en RAM locale. Refuser tout partage avec un autre client, même sur la même machine.
2. Lier chaque entrée à l'identité authentifiée, au réseau, à la session, à la
   révision du modèle, à la classe numérique, à la partition et à la route.
   Vérifier un engagement local du préfixe complet. Ne journaliser aucun contenu.
3. Retenir la session vivante entre les tours avec un bail de 600 s par défaut.
   Compter les octets réservés et appliquer une horloge monotone. À l'échéance
   exacte, purger avant toute lecture. Sous pression, évincer le plus ancien
   préfixe inactif. Exclure les sessions en cours de calcul.
4. Comparer les logits après reprise au recalcul complet et mesurer le temps
   du second tour. Tester faux préfixe, autre identité, révision, retrait,
   annulation, expiration et effacement physique des pages. Refuser la reprise
   distante tant que l'isolation du worker cible n'est pas établie.
5. Pour les paliers futurs, rendre explicite le coût RAM ou NVMe et vérifier
   que la restauration est moins chère que le recalcul. Aucun fichier KV en
   clair. Le mode RAM ne dépend pas d'un cache disque.

### Validation du palier RAM

`PrivateCache` est une instance locale dédiée au moteur complet, lié à sa
partition chargée, à sa classe numérique et au manifeste fourni par l'agent.
Il sérialise chaque tour. L'identité et la route viennent de l'appelant
authentifié. La comparaison du préfixe utilise un HMAC local avec une clé
éphémère. Le client représente son préfixe à chaque tour, aucun texte ni ID
du préfixe n'est conservé par le gestionnaire. L'horloge est contrôlable.
Chaque tour et chaque relevé de statistiques purgent les entrées expirées.
Sans activité l'agent doit appeler `stats()` périodiquement. Utiliser
`purge(scope)` au retrait d'une session et `purge()` à l'arrêt local.

[Deux essais Windows](../bench/results/t077_retention_windows.json) avec
`py -m bench.t077_retention`, dix tours doubles par machine, préfixe de
96 positions et suffixe de huit. Reprise à 599 s et purge à 600 s sur
horloge simulée. La médiane locale du tour repris est de 1,16 ms contre
2,77 ms pour le recalcul sur le principal, de 2,61 contre 5,01 ms sur le
Ryzen. Écart de logits nul sur les deux hôtes, réservation de 196 608 octets
par session et zéro octet restant. Ces chiffres incluent le coût de
vérification du préfixe en RAM. Ils excluent le réseau et la tokenisation.
Ce module ne rend aucun service distant par défaut. L'admission et le
confinement OS du worker complet restent nécessaires pour le déploiement.

## T-078 — Déporter la tête sur le client (§3.5, §9.5)

| Étape | Travail et condition de passage |
|---|---|
| Qualification | Partir de T-041. Vérifier manifeste signé, révision, classe numérique, tokenizer, dimension, dtype, normalisation finale et poids liés. Charger et tester la tête localement. |
| Admission | Réserver poids, buffers des logits et marge dans le budget du client. Contrôler sa capacité de calcul et la confidentialité de la frontière. Refuser avant envoi du prompt en cas de tête absente, incompatible ou hors budget. |
| Contrat | Négocier D explicitement aux deux extrémités. Vérifier session, opération, position et dimensions du dernier résiduel. Placer la normalisation exactement une fois. Le client conserve la graine et le compteur de tirage. |
| Parité | Comparer au chemin A sur le même moteur de développement. Vérifier logits, glouton, tirages à graines fixées, pénalités, masques, annulation et libération KV. Refuser les NaN et toute dégradation implicite vers A. |
| T-342 | Sur le LAN, alterner A et D à prompts synthétiques identiques, pour les deux sens qualifiés. Mesurer octets utiles et de trame, p50 et p95 de calcul, transfert, tirage et ITL. Distinguer chargement initial et régime chaud. |
| T-343 | Publier matrice des refus et limites. Sur M1, valider d'abord le principal comme client. Sur le Ryzen de 8 Gio, vérifier la RAM et les kernels réellement disponibles avant toute tentative. |
| Décision | Conserver A par défaut jusqu'à qualification du couple moteur et client et mesure d'un bénéfice ou d'un besoin explicite de confidentialité. Ne pas étendre le verdict du petit modèle à M1. |

### T-342 et T-343 — Résultats A et D

`ClientHead` charge uniquement la norme finale et la tête CPU, y compris
le cas de poids liés. Le contrôle du manifeste signé et des poids précède
l'inférence. Poids absents ou de mauvaise révision, signature refusée, classe
incompatible ou budget insuffisant arrêtent l'essai. Le budget de 51 328 octets
est une enveloppe pour les tenseurs de tête et une ligne, hors runtime et
poids source. Une session, position, index, taille ou valeur non finie incorrecte
interrompt le calcul. Aucune conversion automatique vers A.

[Mesures sur LAN Windows](../bench/results/t078_lan_windows.json) avec le modèle
dev BF16, un thread et AVX2 commun, MKLDNN désactivé. En mode natif les logits
divergent au pas 25 malgré un tirage identique. Ce mode est refusé. Sur le
profil commun les empreintes des logits et les tirages coïncident à chaque
pas des quatre séries, deux chauffes puis 32 mesures par série. Le mode
échantillonné utilise température 0,7, top-p 0,9, pénalité de répétition 1,1
et masque. Les requêtes alternent A/D puis D/A sur le même état du corps.
Chaque hôte tient la tête pour cette comparaison. Le contrôle de parité
et le calcul du corps sont exclus du chronométrage.

| Client | Tirage | Retour A p50 / p95 (ms) | Retour D p50 / p95 (ms) |
|---|---|---:|---:|
| Principal | Glouton | 7,95 / 11,19 | 8,06 / 11,69 |
| Principal | Échantillonné | 6,57 / 14,50 | 6,95 / 10,77 |
| Ryzen | Glouton | 3,54 / 7,12 | 3,83 / 6,23 |
| Ryzen | Échantillonné | 3,51 / 6,13 | 4,02 / 6,57 |

Retour mesuré de la requête du client au token disponible, tête et tirage
inclus. A transporte 4 octets utiles (29 encadrés), D 128 (156 encadrés),
hors Noise et TCP. Le rapport sépare tête et tirage, la tête D inclut la
validation de trame. La médiane favorise A sur les quatre cas. Garder A
par défaut. Aucune qualification M1 ou promesse de confidentialité.

Lancer `py -m bench.t078_lan ryzen IP_PRINCIPAL --report ryzen.json`, puis
`py -m bench.t078_lan principal IP_RYZEN --report principal.json`.
Confirmer uniquement les empreintes identiques. Réunir les deux sorties
par hôte. Pour le témoin natif, définir `P2P_T078_NATIVE=1` des deux côtés.
Le banc utilise des messages privés sur Noise et laisse le protocole public
inchangé.
