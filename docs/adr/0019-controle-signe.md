# ADR-0019 — Enveloppe de contrôle signée (T-066, T-318)

Statut : **proposée**. Cette fiche décrit le code présent. Le responsable de T-066 valide le contrat.

## Contrat décrit par le code

L'enveloppe accompagne une requête du §8.8 sans en contenir le corps. Elle est signée en Ed25519 sur le marqueur `p2pinfer/control/v1\0` suivi du JSON canonique sans le champ `signature`. Le [schéma v1](../../schemas/control-v1.schema.json) est généré par `py -m scripts.control_schema`, l'option `--check` signale un écart avec le code.

Le schéma ne peut pas exprimer toutes les règles. Un vérificateur applique aussi :

- JSON ASCII aux clés triées, sans espace ni doublon, 4 096 octets au plus ;
- entiers stricts, `1.0` et `true` sont refusés ;
- durée de validité de 1 à 60 secondes ;
- corps de 65 536 octets au plus, présent pour les créations, vide sinon, lié par SHA-256 ;
- émetteur différent du destinataire et égal au pair du canal authentifié ;
- réseau et destinataire attendus, signature valide, nonce jamais vu pendant sa validité.

## À trancher dans T-066 avant tout usage réseau

Aucun appelant n'utilise encore ce module. La relecture de T-318 a reproduit ces points :

1. **Horloges.** Une trame émise par un PC en avance d'une seconde est refusée. Les certificats LAN tolèrent 300 secondes.
2. **Recul d'horloge.** Après une trame acceptée avec une horloge trop avancée, toutes les suivantes sont refusées jusqu'au rattrapage ou au redémarrage.
3. **Saturation.** Les 4 096 nonces sont communs à tous les pairs. Un seul pair autorisé peut bloquer les autres, annulations comprises.
4. **Redémarrage.** Les nonces sont en mémoire. Une trame encore valide est acceptée une seconde fois par une nouvelle instance.
5. **Identifiants.** L'enveloppe exige de l'ASCII imprimable sans espace, l'OpenAPI ne le précise pas.
