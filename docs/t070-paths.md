# T-070, T-324 et T-325 — sélection TCP privée

Implémentation locale validée. La recette entre deux NAT reste ouverte.

## Utilisation

Passer `relay=Relay(ip_relais, port_relais)` de `p2pinfer.relay` à
`lan.connect_agent` ou `lan.forward_agent`, avec `observer=metrics.connection`.
Sans cette option, une seule tentative directe. En mode repli, provisionner deux
adresses IP numériques distinctes par leur IP ou port, hors bande. Pour déployer
le relais sur un overlay privé, utiliser `AgentServer(listener, partial(splice,
host=ip_agent, port=port_agent), allowed=[ip_amont])` avec `functools.partial`
et `p2pinfer.relay.splice`. Restreindre aussi l'accès par pare-feu.

Les budgets de connexion TCP valent 1 s puis 2 s par défaut, plafonnés par
le délai de l'appelant et 5 s. Seuls une expiration TCP, un refus TCP ou un
réseau/hôte inaccessible autorisent une seconde ouverture. Chaque tentative
revérifie la même Route. Tout échec local ou après établissement TCP est
terminal, y compris une fermeture ambiguë pendant Noise. Aucun rejeu applicatif.
Noise a son propre délai, au plus 5 s. Les contrôles locaux et l'ordonnancement
s'ajoutent à ces budgets.

Le pair final est authentifié de bout en bout par Noise KK et preuve Ed25519.
Le relais opaque à destination fixe ne possède aucune clé. Son accès dépend
de l'overlay privé administré, sans authentification applicative séparée du
relais. Limites par circuit de 60 s et 64 Mio cumulés, négociation comprise.
Ce prototype ne fournit ni Circuit Relay v2, ni traversée NAT, ni qualification
du débit ou du RTT interactifs. L'API HTTP n'active pas le repli automatiquement.

## Diagnostic

Schéma 3. Dans `connections.attempts`, les compteurs `ok` indiquent le chemin
retenu. Les résumés `ok` et `failed` restent directs, leurs équivalents relayés
sont sous `connections.relay`. Le champ `fallback` vaut `not_attempted` ou compte
les motifs TCP, y compris si le relais échoue. Le rappel T-324 reçoit ses quatre
arguments habituels en direct et un cinquième, le motif, pour le relais.
L'alerte continue `network_path` demeure non mesurée. Les compteurs décrivent
l'ouverture du lien uniquement.

## Banc CPU Windows, Python 3.13.5

Exécuter `py -m bench.t070_paths` pour régénérer le [rapport agrégé](../bench/results/t070_paths.json).
Deux échauffements par chemin, puis 30 ouvertures chacun avec vérification d'un
écho chiffré de 4 Kio hors chronométrage. Durées de l'appel complet de connexion,
contrôles locaux compris, en millisecondes.

| Chemin | Succès | p50 | p95 | Max |
| --- | ---: | ---: | ---: | ---: |
| Direct | 30/30 | 2,58 | 18,97 | 24,92 |
| Relais après expiration | 30/30 | 61,50 | 73,84 | 74,73 |

Port direct réservé sans écoute pour le second cas. Sur cet hôte, 30 expirations
TCP pour un budget de 50 ms, médiane observée de 56,86 ms. Un autre OS peut
refuser immédiatement la connexion. Ces durées loopback incluent l'attente du
direct et ne prédisent aucune latence WAN.

Tests ciblés, 84 réussites avec `py -m pytest -q tests/test_t325_paths.py tests/test_lan.py tests/test_diagnostics.py tests/test_t324_connexion.py tests/test_t324_lan.py`.

## Essai sur les deux postes Windows

Exécuter `py -m bench.t070_lan ryzen IP_PRINCIPAL` sur le Ryzen, puis
`py -m bench.t070_lan principal IP_RYZEN --report mesure.json` sur le PC principal.
Comparer les huit groupes d’empreinte sur un canal indépendant avant confirmation.
Le [rapport](../bench/results/t070_lan_windows.json) regroupe 30 alternances.
Le direct a abouti 30 fois (médiane 7,63 ms et p95 27,27 ms). Pour les 30
autres essais, un port réservé sans écoute en boucle locale provoque une
expiration TCP avec un budget de 250 ms. Le relais du principal rejoint le Ryzen
sur le LAN. Les 30 replis réussissent (médiane 274,98 ms et p95 299,45 ms,
expiration comprise). Chaque lien transporte un écho de 4 096 octets vérifié,
hors temps d’ouverture. Ce montage ne traverse aucun NAT.
