# ADR-0020 — Autorité d'adhésion locale (T-069, T-322)

Statut : **proposée**. Cette fiche décrit le code présent. Le responsable de T-069 valide le contrat.

## Contrat décrit par le code

L'autorité fonctionne hors ligne sur un seul PC. Elle émet les certificats et listes de l'[ADR-0017](0017-route-privee.md). SQLite conserve les membres, l'empreinte des invitations, la génération et la dernière liste. La clé de signature reste dans un PEM chiffré par mot de passe, hors de la base. Placer le dossier dans un emplacement à accès restreint : sous Windows, le mode des fichiers de sortie ne limite pas les lectures.

```powershell
py -m scripts.membership DOSSIER init
py -m scripts.membership DOSSIER invite pair.id pair.transport member pair.invitation
py -m scripts.membership DOSSIER redeem pair.invitation pair.cert
py -m scripts.membership DOSSIER rotate ancien.id nouveau.id nouveau.transport nouveau.cert
py -m scripts.membership DOSSIER revoke pair.id
py -m scripts.membership DOSSIER refresh revocations.bin
py -m scripts.membership DOSSIER export pair.id pair.cert
```

- Les fichiers `.id` et `.transport` contiennent les clés publiques brutes de 32 octets.
- Une invitation est liée à ces deux clés, sert une fois et expire après 10 minutes par défaut.
- La rotation révoque l'ancienne identité et délivre le nouveau certificat dans la même transaction, avec le même rôle.
- Après `rotate` ou `revoke`, lancer `refresh` et distribuer la liste. Elle est valable 24 heures au plus.
- Une identité ou une clé de transport déjà admise n'est jamais réadmise, même après révocation ou échéance.
- Une identité révoquée quitte la liste un jour après l'échéance de son certificat, déjà refusé par `Route`. Le plafond de 4 096 porte donc sur les certificats révoqués récents.
- `export` redonne le certificat d'un membre actif si son écriture a échoué.

## À trancher dans T-069

- Les certificats durent 7 jours et il n'existe pas de renouvellement à clés constantes, alors que le CDC prévoit un renouvellement automatique. Aujourd'hui, un membre doit changer ses deux clés chaque semaine.
- La distribution des listes, la restauration d'une ancienne sauvegarde de la base et la reconnexion sur deux PC restent à vérifier.
