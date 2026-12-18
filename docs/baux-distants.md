# T-067 · Admission distante sur le LAN privé

Le principal émet une requête de création signée avec le contrat T-066.
Le Ryzen vérifie enveloppe, identité du canal, corps exact et clé d'idempotence
avant toute réservation. Le banc n'admet qu'une configuration CPU de développement
préétablie. Une connexion Noise dédiée porte les transitions. Une autre connexion
sert au constat de fin et ne prolonge jamais le bail de la première.

## Cycle d'un emplacement

`WorkerSlot.transaction` réserve l'emplacement entier auprès de `ResourceBudget`.
Les callbacks de lancement et d'ouverture sont choisis localement. Un verrou
non bloquant interdit deux occupations simultanées, y compris pour la même
session. Le gestionnaire reste seul propriétaire du budget pendant toute la
transaction, sans collecteur concurrent qui pourrait libérer les octets d'un
processus en cours de démarrage.

1. Le Ryzen réserve 2 Gio de RAM avec un TTL de 60 s pour la préparation.
2. Il démarre le worker CPU avec un quota Windows de 2 Gio et 50 % CPU.
3. Il vérifie le handshake, ouvre la session et contrôle l'ACK, le nombre de
   sessions et le KV réservé pour 64 positions.
4. Le coordinateur valide cette ouverture. L'agent contrôle l'échéance monotone
   et la vie du processus avant confirmation. Il attend encore l'accusé du
   coordinateur avant d'exposer le worker.
5. Le bloc de service terminé ou interrompu, le gestionnaire arrête le processus
   avant de rendre le budget. Si l'arrêt reste incertain, il bloque l'emplacement
   et conserve sa réservation.

Les appels de transport et de lancement ont leurs propres délais. Un appel
bloquant peut se terminer après le TTL. L'échéance interdit alors la confirmation.
Le gestionnaire suppose un canal surveillé par son appelant pendant le service.

## Essai Windows

Sur le Ryzen, lancer `py -m bench.t067_lan ryzen IP_PRINCIPAL`. Sur le principal,
lancer `py -m bench.t067_lan principal IP_RYZEN --report resultat.json`.
Comparer les huit groupes avant confirmation comme dans l'ADR-0017.
Le coordinateur ferme sa connexion sans répondre à la transition indiquée.
La reprise ouvre une nouvelle connexion et une nouvelle session sur le même
emplacement. La dernière transaction s'achève normalement.

| Coupure | Processus démarré | KV observé à l'ouverture | Réservation après arrêt |
|---|---|---:|---:|
| Après réservation | non | 0 | 0 |
| Après démarrage | oui | 0 | 0 |
| Après ouverture, avant validation | oui | 49 152 o | 0 |
| Après confirmation du bail | oui | 49 152 o | 0 |
| En service | oui | 49 152 o | 0 |
| Témoin sans coupure | oui | 49 152 o | 0 |

[Rapport des deux PC](../bench/results/t067_lan_windows.json).
Aucun processus worker vivant en fin de cas. Deux tentatives initiales ont
été interrompues à la première réservation par une erreur de lecture du
compteur, corrigée avant ce passage. Les tests de `tests/test_worker_lease.py`
couvrent aussi la concurrence, le lancement refusé, l'expiration et un arrêt
dont la réussite ne peut pas être établie.

Le banc coupe le lien du coordinateur et garde l'agent du Ryzen vivant.
Il ne mesure ni crash de l'hôte, ni réconciliation après perte de la base,
ni déploiement GPU multi-hôte. Il s'arrête à l'admission sans inférence.
Le traitement durable de deux créations de même clé signées avec des nonces
distincts relève du service de contrôle. L'exclusion ici porte sur le worker
actif et les réservations concurrentes.
