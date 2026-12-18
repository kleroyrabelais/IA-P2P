# ADR-0021 — Reçus bilatéraux du réseau privé

Décision expérimentale T-082, CDC v8 §12.5 et §13.2–13.4. Les crédits restent désactivés.

## Profil v1

Le [contrat OpenAPI](../../schemas/control-plane.openapi.yaml) décrit le reçu.
Ce profil restreint les valeurs pour rendre les octets signés reproductibles.

- JSON ASCII, clés triées, séparateurs virgule et deux-points sans espace,
  4 096 octets au maximum. Aucun champ libre ni champ supplémentaire.
- Session de 16 octets et identités Ed25519 de 32 octets en hexadécimal
  minuscule. Clés de reçu dédiées, distinctes entre elles et des deux identités.
  Les clés admises viennent d'un canal authentifié. Le vérificateur doit les
  conserver avec le contrat de session pour pouvoir vérifier un reçu hors ligne.
- Opération et temps monotone en entiers non signés de 64 bits, date UTC à
  la seconde, quantité entière positive au plus égale à 2⁵³−1 en W ou U.
  Seule métrique admise, la durée entière en ms de 0 à 86 400 000.
  Elle ne détermine pas la quantité.
- Le prestataire signe le préfixe ASCII `p2pinfer/receipt/v1/provider` suivi du
  document sans signatures. Le consommateur vérifie les termes locaux, dont
  la quantité et l'engagement recalculé, puis signe avec le suffixe `consumer`
  à la place de `provider`, en incluant la signature du prestataire.
  Chaque signature contient l'empreinte SHA-256 de la clé de reçu en hexadécimal
  et la signature Ed25519 en base64 canonique.
- Le dépôt vérifie les deux signatures et les termes attendus. L'avance
  autorisée est de cinq secondes. Le dépôt et l'ouverture d'une contestation
  sont refusés dès 72 heures après émission. Cette durée expérimentale reprend
  celle de [T-083](../simulation-credits.md).

## Conservation et litiges

Une base SQLite par réseau, dans un répertoire privé, conserve les reçus signés
et les événements. La transaction est exclusive en écriture. Une seule entrée
par session et opération permet de ne retenir qu'un gagnant lors d'une copie
spéculative. La désignation du gagnant et la validation du travail relèvent de
l'appelant. Un redépôt identique pendant la fenêtre renvoie la même empreinte.
Toute autre version, même signée, provoque `E_INVALID_STATE`. Il faut donc
réexpédier les octets originaux sans signer un nouvel horodatage.

Le responsable local authentifie et autorise les demandes avant d'appeler
`Ledger.transition`. Un reçu en attente peut être contesté. La décision après
audit peut faire l'objet d'un recours puis d'une décision finale. Le journal
expurgé de `Ledger.redacted` ne rend que l'empreinte du reçu, les actions et les
dates. Le module ne stocke aucun prompt, token, tenseur, secret d'engagement
ou clé privée. Les reçus locaux contiennent les identités publiques, donc leur
accès doit rester restreint. Le journal local ne protège pas contre un
administrateur capable de réécrire la base.

## Essai à deux machines

Lancer `py -m bench.t082_lan ryzen IP_PRINCIPAL` sur le portable puis
`py -m bench.t082_lan principal IP_RYZEN --report resultat.json`.
Confirmer les huit groupes selon l'ADR-0017. Sur le canal Noise authentifié,
chaque pair envoie sa clé publique de reçu. Le principal choisit une session
et un secret aléatoire de 32 octets. Les deux machines calculent séparément
la même génération CPU déterministe. L'engagement est un HMAC-SHA-256 de
la session suivie des 32 résultats uint32 en ordre réseau, avec le secret
éphémère. L'état lie réseau, manifeste et classe numérique. La quantité de
1 U est une convention de test sans conversion en crédits.

[Mesure Windows](../../bench/results/t082_lan_windows.json).
Les deux machines ont déposé le même reçu de 935 octets, ignoré le doublon
après réouverture, ouvert une contestation de test et vérifié le recalcul
avant décision. Les bases temporaires sont retirées en sortie. Le banc
utilise une entrée synthétique reproductible. Il ne valide pas un arbitre
tiers, la synchronisation avec un coordinateur indisponible ni le paiement.
