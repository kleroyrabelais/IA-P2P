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
