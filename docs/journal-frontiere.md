# Journal de frontière local — T-049

`p2pinfer.journal.BoundaryJournal` conserve les trames ACTIVATION envoyées à une partition, avec leur forme Prefill ou Decode d'origine. Le journal est lié à une session filaire, à la configuration, aux poids, à la plage de couches et à la classe numérique. `TorchReferenceEngine.replay_identity()` et `QwenM1Engine.replay_identity()` fournissent cette identité.

## Utilisation et confirmation

1. Construire le journal avec `BoundaryJournal(engine.replay_identity(), session_id, max_context, max_bytes)`.
2. Appeler `append(encode_frame(frame))` pour conserver le paquet complet : tenseur principal, éventuel historique, masque et compteurs de tirage.
3. Après confirmation effective du pas par le coordinateur, appeler `confirm(sequence_id)`. Un seul pas non confirmé est permis par journal. Une confirmation identique est idempotente ; un autre index est refusé.
4. Après perte de l'étage, appeler `replay(replacement_engine, new_session_id)`. Le moteur doit avoir la même identité. Une session KV neuve est réservée, puis seuls les pas confirmés sont rejoués, sans regroupement de formes et sans nouveau tirage. La sortie du dernier pas est retournée ; la session reste réservée, prête à continuer à `confirmed_position`.
5. Si un pas était en attente, `discard_pending()` l'efface avant de journaliser la continuation. `close()`, ou la sortie du bloc `with`, efface le tampon appartenant au journal et interdit sa réutilisation.

Le rejeu libère la nouvelle session KV s'il échoue. Il ne détruit pas une session déjà existante lorsque sa réservation est refusée. Une fermeture pendant le rejeu demande son annulation et attend la libération du verrou avant l'effacement.

## Bornes et confidentialité

Le budget réserve un unique tampon `bytearray`, plafonné à 256 Mio. Les octets de chaque trame et les 32 octets de son indexation sont décomptés dans ce tampon ; aucune liste croissante d'entrées n'est conservée à côté. Le décodage utilise temporairement une trame, bornée par les limites du protocole. Les objets Python de gestion ont une taille fixe indépendante du nombre d'entrées.

Un dépassement efface le journal, le rend indisponible et lève `E_LIMIT` avec la demande explicite de recalculer depuis les tokens. Aucun journal tronqué n'est présenté comme suffisant. Les données restent en RAM. L'effacement porte sur le tampon possédé par le journal ; les copies du paquet détenues par l'appelant restent sous sa responsabilité. Aucun token ni tenseur n'est inclus dans le rapport de recette.

## Recette et périmètre

```powershell
py bench/journal_qwen.py DOSSIER_QWEN --output bench/results/journal_qwen_rtx5090.json
```

Le banc utilise les poids M1 vérifiés de T-037, la partition `[14,28)`, un Prefill de 16 tokens et huit Decode synthétiques. Le dernier pas reste non confirmé : le rejeu doit reconstruire exactement les 23 premières positions dans une session KV neuve, puis reproduire la continuation. Les logits de chaque pas, l'exclusion du suffixe en attente, l'effacement du journal et la libération du KV sont vérifiés.

Ce composant ne branche pas encore la conservation automatique sur les liens du worker. La sélection et l'authentification du remplaçant, le transfert du journal, la restauration de l'état du sampler et la confirmation de la continuation relèvent de **T-043**. La recette locale avec poids résidents n'est ni un test de panne LAN ni une mesure de remplaçant froid.

## E7 sur secours chaud (T-043)

Depuis la racine du dépôt avec le paquet installé, lancer séparément les deux commandes.

```powershell
py -m bench.e7_recovery DOSSIER_QWEN --output bench/results/e7_qwen_rtx5090.json
py -m bench.e7_recovery --reference-cpu --output bench/results/e7_reference_cpu.json
```

Le banc conserve le KV amont et simule la perte de la session de l’étage final. Un second moteur chargé avec les mêmes poids attend sans KV. Après un Prefill de n − 1 positions et un Decode, deux sorties sont confirmées. La réponse du pas suivant est retenue pour simuler son retard. La reprise révoque son propriétaire, restaure le préfixe et soumet le pas en attente au secours. Les logits doivent être identiques bit à bit. Le registre TokenLedger confirme l’index 2 une seule fois et doit ignorer la réponse tardive de l’ancien moteur. La position KV atteint n + 1 et le prochain index de sortie vaut 3.

`BoundaryJournal.copy_confirmed(exchange)` crée un journal indépendant du même budget, sous verrou source. Chaque trame confirmée passe par une paire de sockets privés avec délai de 15 s par opération. La taille attendue vient du journal local. La copie vérifie les octets reçus puis réapplique les contrôles du journal. Un échec efface la copie partielle. L’appelant ferme la copie réussie. Le miroir est un instantané transféré avant la perte, sans calcul. En son absence, la copie se fait pendant la reprise. Le coût inclut validation, allocation et copies mémoire. Les octets indiqués couvrent les trames du préfixe, hors retransmission du pas en attente.

Après une chauffe, trois essais sans miroir par longueur calibrent séparément les médianes de transfert, de rejeu et de bascule avec continuation. Leur somme prédit le délai jusqu’à confirmation, en omettant le transfert pour le miroir. Cinq nouveaux essais par cas alternent l’ordre des stratégies. Le seuil de 25 % porte sur l’écart de la médiane à cette prévision locale. La détection et la reconnexion sont exclues. Cette calibration à longueur fixe ne valide pas une extrapolation vers un autre matériel ou débit.

Qwen M1 utilise les couches [24, 28) sur une seule RTX 5090. Le profil de 4 096 positions doit refuser une réservation de 8 001 positions. Le témoin CPU à deux couches et quatre fils exerce les trois longueurs avec un autre modèle. La panne du processus, le choix automatique d’un pair authentifié sur LAN et le chargement à froid restent hors de ce banc.

| Profil | Positions | Médiane avec miroir | Médiane sans miroir | Octets du préfixe |
| --- | ---: | ---: | ---: | ---: |
| [Qwen M1](../bench/results/e7_qwen_rtx5090.json) | 1 000 | 85,7 ms | 131,7 ms | 7 168 228 |
| Qwen M1 | 4 000 | 322,8 ms | 451,0 ms | 28 672 228 |
| [Référence CPU](../bench/results/e7_reference_cpu.json) | 1 000 | 2,2 ms | 6,6 ms | 64 228 |
| Référence CPU | 4 000 | 27,2 ms | 35,4 ms | 256 228 |
| Référence CPU | 8 000 | 125,7 ms | 121,2 ms | 512 228 |

Les 50 reprises mesurées conservent les logits et ignorent le doublon. L’écart maximal à la prévision atteint 7,3 % sur M1 et 16,5 % sur CPU. À 8 000 positions sur CPU, la médiane avec miroir dépasse celle sans miroir de 4,5 ms. Cinq essais ne permettent pas de conclure à un bénéfice du miroir dans ce cas.

## Perte du worker sur le LAN Windows

Le mode `--panne` de T-043 est limité au banc CPU de développement à deux étages, un seul pas en vol, une session et un secours local préchargé. Suivre la procédure d’[appairage de T-038](adr/0017-route-privee.md) avec les deux commandes suivantes, chacune à la racine du dépôt correspondant.

```powershell
# Sur le portable
.\scripts\test-lan.cmd ryzen IP_DU_PRINCIPAL --panne
# Sur le principal
.\scripts\test-lan.cmd principal IP_DU_PORTABLE --panne
```

Le portable doit armer lui-même l’arrêt. Le réseau ne transporte aucune commande de destruction de processus. L’agent du portable arrête uniquement le worker créé par le banc, après réception de sa réponse d’index 16 et avant son envoi au principal. La preuve attendue sur le portable est `worker_stopped=true`, avec 16 réponses livrées et une réponse retenue. L’arrêt forcé du processus ne fournit pas de preuve d’effacement préalable de son KV.

Le premier worker reste en service. Son agent conserve les trames de frontière dans un journal de 1 Mio et attend la confirmation du client avant de valider chaque pas. Seule une perte de pair pendant un pas avec un préfixe confirmé autorise la bascule. Les erreurs de confiance et de protocole interrompent le banc. Le secours a déjà négocié le même manifeste et la même classe numérique sur boucle locale. Il reçoit SESSION_OPEN puis les trames confirmées dans l’ordre d’origine. Chaque réponse de rejeu est comparée à la sortie déjà confirmée et reste interne à l’agent. Toute divergence arrête le test.

Le pas en attente est soumis une fois au secours. Les index livrés au client doivent être contigus et la séquence complète de 64 sorties doit correspondre au témoin monolithique. Le chronomètre de reprise démarre à la détection de la perte et s’arrête à la confirmation du pas en attente. L’intervalle entre confirmations comprend aussi le calcul distant perdu, l’arrêt et sa détection. Le rapport indique les octets applicatifs rejoués localement. Le contrôle final porte sur le tampon du journal source après fermeture.

### Résultat sur deux hôtes le 14 décembre 2026

Le [rapport du banc Windows](../bench/results/e7_lan_cpu_windows.json) réunit la sortie locale et le verdict confirmé par l’opérateur du portable. Après 16 réponses livrées sur le lien Ethernet/Wi-Fi, le Ryzen a retenu la réponse d’index 16 puis arrêté son worker. Le secours a reconstruit 31 positions à partir de 9 760 octets de trames locales (16 positions de Prefill et 15 pas unitaires). Il a repris à l’index 16. Les 64 sorties correspondent au témoin, les index sont contigus et le tampon source a été remis à zéro.

Le rejeu avec ouverture de session a duré 25,82 ms. La confirmation est arrivée 27,41 ms après détection de la perte et 58,96 ms après la précédente. Ces mesures décrivent un passage unique avec une autre suite pytest active sur le principal. Elles ne qualifient ni la latence habituelle ni le modèle M1.

### Reprise du M1 signé sur RTX 5090

Le [passage M1](../bench/results/e7_signed_worker_rtx5090.json) utilise trois
processus sur une carte. Le premier porte [0, 24), le dernier et son secours
chaud portent chacun [24, 28). Après 16 réponses, le dernier processus s’arrête
avant livraison de l’index 16. Le secours reconstruit 31 positions avec 224 032
octets, puis livre l’index 16. Les 64 sorties sont identiques à la référence
monolithique signée, sans trou ni doublon. Le journal source est effacé.

Le rejeu prend 410,14 ms. La confirmation suit la perte détectée de 418,80 ms,
avec 559,99 ms entre confirmations. Un seul passage en boucle locale sous Noise,
avec d’autres tests sur la machine, donne un ordre de grandeur. La recette
M1 entre machines et le contexte de 8 000 restent ouverts.

Avec le répertoire et les clés locales préalablement vérifiés et 24 Gio libres,
lancer `py -m bench.e7_signed_worker models/qwen-m1-signed --report reprise.json`.

### E7 à 8 000 positions sur Qwen

Le [rapport RTX 5090](../bench/results/e7_qwen_8k_rtx5090.json) utilise le
[profil local expérimental](adr/0018-banc-m1-local.md) de 8 192 positions.
Les poids épinglés sont vérifiés. Ce profil reste hors du chemin signé du LAN.

```powershell
py -m bench.e7_recovery DOSSIER_QWEN --experimental-8k --output e7-long.json
```

Le préfixe commun commence par 4 096 positions de Prefill, suivies de 3 904
Decode unitaires. Après perte simulée du KV de [24, 28), le secours chaud
rejoue 3 905 trames confirmées. La réponse en attente porte l’index 3 905.
Sa confirmation porte la longueur à 8 001 et le prochain index à 3 906.

| Journal | Prévision locale | Médiane observée | Octets copiés pendant la reprise |
| --- | ---: | ---: | ---: |
| Miroir préparé | 24,03 s | 23,93 s | 0 |
| Transfert à la demande | 25,08 s | 25,05 s | 57 789 170 |

Les deux écarts restent sous 1 %, pour une limite de 25 %. Les cinq paires
mesurées réutilisent le même préfixe. Chaque essai réserve et reconstruit un
nouveau KV. Le dernier pas confirmé et sa continuation sont identiques à
l’octet près et la réponse tardive est ignorée. La copie anticipée déplace
le transfert hors de la période d’interruption. Le rejeu reste nécessaire
et prend près de 24 s. Détection, reconnexion et chargement sont exclus.
Les résultats à 1 000 et 4 000 ci-dessus utilisent des préfixes beaucoup
moins fragmentés. Les durées ne s’extrapolent donc pas par simple proportion.
