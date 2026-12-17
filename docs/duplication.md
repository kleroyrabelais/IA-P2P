# Duplication locale du Decode (T-060, CDC v8 §11.2)

Créer un `HedgeController(session)` par session et le conserver pendant les reprises.
Il arbitre un token à la fois, au prochain index de `session.ledger`. Son verrou
sérialise les appels concurrents au contrôleur. L'intégrateur doit synchroniser
les transitions de session et les accès directs au registre avec ces appels,
car `TokenLedger` ne partage pas ce verrou.

## Parcours d'une opération

1. Construire un `DecodeStep` à partir de la route locale validée. Utiliser un
   `operation_id` unique par token, commun à ses étages et aux deux exécutants.
   Seul un retour vrai de `begin(step)` autorise l'envoi primaire. Le premier
   primaire reste le propriétaire logique du claim. Les étages suivants doivent
   être contigus en plages semi-ouvertes et conserver la position KV initiale.
   Cette position peut inclure le prompt et différer de l'index de génération.
2. Après dépassement du seuil, appeler
   `try_hedge(step, peer, identity, replica="mirror", elapsed_ms=ms)`.
   Envoyer la copie uniquement sur retour vrai, avec les mêmes entrées et
   compteurs de tirage (§9.6). Le pair doit être distinct du primaire.
   Le scheduler fournit le rôle vérifié du pair et son état courant.
   Les identités doivent coïncider sur la session, la plage, l'empreinte des
   poids, la classe numérique, la position et l'empreinte de l'état KV.
   Les empreintes sont des chaînes de 64 chiffres hexadécimaux minuscules.
   La comparaison locale ne prouve pas l'authenticité d'une déclaration réseau.
   Un miroir entretient son KV à chaque token. Un journal ou une copie froide
   nécessite une reprise (§11.3).
3. Rattacher chaque réponse au descripteur d'origine et au pair authentifié.
   Appeler `accept(step, peer, valid=..., elapsed_ms=..., token_id=...)` après
   validation du résultat. Omettre le token aux étages intermédiaires.
   Seul l'étage marqué `final=True` confirme le token dans le registre.
   Un seul appel renvoie un `Winner`. Lui seul autorise la propagation et le
   décompte du travail utile. Si `Winner.cancel` est renseigné, envoyer au
   perdant une annulation ciblée sur cette opération et cet étage. Préserver
   le KV nécessaire au miroir. Une réponse invalide ou tardive rend `None`.
4. En cas d'abandon, appeler `abort(operation_id)` même après révocation.
   Annuler chaque destinataire retourné et reprendre avec un nouvel identifiant.
   Une réservation remplacée dans le registre reste intacte. Le transport doit
   ordonner envois et annulations, y compris si une réponse arrive juste après
   la réservation de la copie. Le contrôleur ne réalise aucune E/S.

## Seuil, coût et limites

Les durées sont des millisecondes entières depuis le départ du primaire,
mesurées localement avec une horloge monotone. Chaque plage conserve les
128 dernières latences primaires gagnantes par défaut. Les victoires du
miroir censurent les primaires lents, ce qui peut sous-estimer la queue.
Après 20 observations, le rang du p95 est `ceil(0,95 × n)` en base 1.
À égalité, aucune copie. La fenêtre configurable va de 1 à 4 096 et doit
contenir au moins `min_samples` observations pour activer la duplication.

Le scheduler fixe `work` en unités entières positives comparables entre étages
(par exemple des FLOP estimés). Pour `work == (N, D)` lu sur le contrôleur,
une copie de coût `w` exige `100 × (D + w) ≤ budget_percent × N`.
Le pourcentage entier va de 5 par défaut à 10 inclus. À 5 %, 20 unités
nominales validées permettent une unité supplémentaire. La réservation
débite immédiatement le coût complet, sans remboursement après annulation.
Ce plafond cumulatif par session exclut le coût permanent d'entretien du
miroir (double calcul et double KV sur l'étage), à prévoir à l'admission.

Le contrôleur conserve au plus 256 plages et `ledger.max_tokens + 4096`
identifiants distincts, abandons compris. Les doublons restent ainsi bloqués.
Une nouvelle clé au-delà du plafond provoque `E_LIMIT` avant tout nouveau
claim. Les paramètres mal formés provoquent `E_MALFORMED`, les incompatibilités
de progression ou de claim `E_INVALID_STATE`. Aucun contenu n'est journalisé.
