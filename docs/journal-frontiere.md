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
