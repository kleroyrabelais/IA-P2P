# ADR-0019 — Enveloppe de contrôle signée (T-066, T-318)

Décision expérimentale pour les requêtes de contrôle du réseau privé.

## Contrat décrit par le code

L'enveloppe accompagne une requête du §8.8 sans en contenir le corps. Elle est signée en Ed25519 sur le marqueur `p2pinfer/control/v1\0` suivi du JSON canonique sans le champ `signature`. Le [schéma v1](../../schemas/control-v1.schema.json) est généré par `py -m scripts.control_schema`, l'option `--check` signale un écart avec le code.

Le schéma ne peut pas exprimer toutes les règles. Un vérificateur applique aussi :

- JSON ASCII aux clés triées, sans espace ni doublon, 4 096 octets au plus ;
- entiers stricts, `1.0` et `true` sont refusés ;
- durée de validité de 1 à 60 secondes ;
- corps de 65 536 octets au plus, présent pour les créations, vide sinon, lié par SHA-256 ;
- émetteur différent du destinataire et égal au pair du canal authentifié ;
- réseau et destinataire attendus, signature valide, nonce jamais vu pendant sa validité.

## Décisions de vérification

L'horloge de réception admet cinq secondes d'avance à l'émission. La borne
d'expiration est stricte. La dérive de 300 secondes réservée aux certificats
excéderait la durée d'une requête. Chaque transaction conserve le maximum
des heures d'acceptation. Un recul de cinq secondes au plus ne rouvre aucune
fenêtre expirée. Au-delà, refus jusqu'au rattrapage de l'horloge. Vérifier la
synchronisation de l'hôte en cas de refus, sans effacer la base.

Utiliser un fichier SQLite local dédié avec `ControlVerifier(..., database=chemin)`
pour chaque couple réseau et destinataire, fermer avec `close()`. Une transaction
immédiate filtre les doublons entre connexions et processus, y compris après
réouverture. Le mode en mémoire par défaut est réservé aux essais sans redémarrage.
La perte de la base ou la restauration d'une ancienne sauvegarde exige de suspendre
les admissions jusqu'à expiration des requêtes antérieures.

Sur 4 096 emplacements par défaut, un pair peut en occuper 1 024. Les requêtes
ordinaires sont limitées à 896 par pair et 3 584 au total pour réserver des
annulations. Une saturation renvoie `E_BACKPRESSURE` sans évincer de nonce
valide. Cela ne remplace ni la limitation de débit en amont ni l'idempotence
du service. Pour répéter une création, conserver sa clé et signer une nouvelle
enveloppe avec un autre nonce. Le profil signé restreint les identifiants de
session et clés d'idempotence OpenAPI à 1–128 caractères ASCII de ! à ~.

## Vérification sur deux PC

Lancer `py -m bench.t066_lan ryzen IP_PRINCIPAL` puis
`py -m bench.t066_lan principal IP_RYZEN --report resultat.json`.
Comparer les huit groupes comme dans l'ADR-0017. Le banc utilise le canal
Noise authentifié pour transporter des enveloppes de santé. Il ne valide pas
la pile HTTP/mTLS du futur service. Le récepteur rouvre la base entre requêtes.

[Résultat Windows](../../bench/results/t066_lan_windows.json). Première requête
acceptée, rejet du rejeu et de l'expiration avec `E_UNTRUSTED`, version
inconnue rejetée avec `E_VERSION`, nouvelle requête acceptée.
