# ADR-0020 — Autorité d'adhésion locale (T-069, T-322)

Décision expérimentale pour réseau privé à autorité locale.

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
py -m scripts.membership DOSSIER renew pair.id nouvelle-sortie.cert
```

- Les fichiers `.id` et `.transport` contiennent les clés publiques brutes de 32 octets.
- Une invitation est liée à ces deux clés, sert une fois et expire après 10 minutes par défaut.
- La rotation révoque l'ancienne identité et délivre le nouveau certificat dans la même transaction, avec le même rôle.
- Après `rotate` ou `revoke`, lancer `refresh` et distribuer la liste. Elle est valable 24 heures au plus.
- Une identité ou une clé de transport déjà admise n'est jamais réadmise, même après révocation ou échéance.
- Une identité révoquée quitte la liste un jour après l'échéance de son certificat, déjà refusé par `Route`. Le plafond de 4 096 porte donc sur les certificats révoqués récents.
- `export` redonne le certificat d'un membre actif si son écriture a échoué.

## Renouvellement et restauration

`renew` réémet à clés constantes dans les dernières 24 heures des sept jours,
rend le certificat courant avant cette fenêtre et refuse toute résurrection après
expiration ou révocation. L'autorité hors ligne doit être sollicitée pendant la fenêtre.
Il n'y a pas de tâche de fond qui déverrouille le PEM ou diffuse le certificat.
Les deux extrémités doivent épingler la même paire de certificats pour Noise.
Après restauration de sauvegarde, ne reprendre qu'avec une base à jour vérifiée
contre un état indépendant. Le plancher de génération refuse une liste ancienne
mais ne protège pas du retour simultané de la base et de son plancher.

## Reconnexion sur deux PC Windows

Lancer `py -m bench.t069_lan ryzen IP_PRINCIPAL`, puis sur le principal
`py -m bench.t069_lan principal IP_RYZEN --report resultat.json`.
Comparer les huit groupes comme dans l'ADR-0017. Le canal initial distribue
uniquement des clés publiques, certificats et listes. L'autorité temporaire du
Ryzen consomme l'invitation localement et refuse une seconde consommation.
Elle rouvre la base avant chaque tentative. Le client conserve délibérément sa
liste précédente pour chaque essai négatif. Le serveur vérifie la dernière
génération avant la négociation et confirme le verdict sur le canal initial.

[Résultat des quatre connexions TCP](../../bench/results/t069_lan_windows.json).
Les deux identités ont échangé une sonde chiffrée lorsqu'elles étaient valides.
L'ancienne après rotation et la nouvelle après révocation ont reçu un refus
local au serveur `E_UNTRUSTED`. Ce test ne déploie ni service permanent ni gossip.
