# Choix d’une route interactive (T-059)

`p2pinfer.route_choice.choose_route` compare un instantané de routes complètes
déjà admises (CDC v8 §8.1–8.6). La fonction ne réserve aucune ressource, ne lit
aucune horloge et ne déplace aucun KV.

## Contrat d’admission

L’appelant vérifie les identités, le manifeste, la classe numérique, le profil,
l’option de sortie, les ressources et les budgets réseau et de mise en service.
Il fournit deux identifiants locaux issus de cette validation. Le premier,
`compatibility_id`, désigne le contrat d’exécution commun. Le second,
`trust_scope`, désigne le périmètre approuvé, y compris les pairs autorisés et
les frontières d’exposition. Une simple étiquette de niveau ne suffit pas.
Les valeurs attendues viennent de la session, jamais du candidat le mieux classé.

Toute divergence invalide le lot, même au premier choix. Un changement de
confiance exige un accord explicite et une nouvelle admission en amont.
En session, inclure la route active, encore utilisable et chaude. Si elle a
disparu, passer par la procédure de reprise. Omettre `active` signifierait
une nouvelle session et contournerait les protections du rééquilibrage.

## Coût interactive-v1

Chaque poids vaut 1. Les cinq poids de la trace suivent l’ordre ITL p95,
tête, file, mise en service, migration. Le coût estime le temps restant en
microsecondes entières pour N pas de décodage attendus (`expected_steps`).

    pas   = itl_p95_us + head_us
    fixe  = queue_us + ready_us + migration_us
    total = N × pas + fixe

L’ITL d’entrée couvre le chemin complet avec transferts, hors tête.
Compter la tête une seule fois, côté client pour D. Si le p95 inclut déjà
la tête, utiliser ce p95 et mettre la contribution supplémentaire à zéro.
La file compte uniquement l’attente restante. `ready_us` correspond au
T_ready résiduel. La migration couvre le transfert et la restauration du KV,
sans recouvrement avec T_ready. Elle vaut zéro au placement initial et pour
la route active. Les coûts déjà payés sont exclus.

## Décision et trace

Au placement initial, choisir le total minimal. En session, conserver la route
active sauf si toutes les conditions suivantes sont remplies.

- L’appelant signale une dégradation et un budget restant positif.
- La décision intervient entre requêtes ou à un point de synchronisation
  défini, jamais au milieu d’un token.
- Le gain par pas dépasse strictement 15 % (`100 × pas_candidat < 85 × pas_actif`).
- Le total candidat est strictement inférieur au total actif sur N pas.

Le minimum est pris après filtrage, avec départage par identifiant croissant.
`scores` reprend les entrées, les coûts et tous les motifs de blocage dans
cet ordre d’identifiants. `reason` vaut `initial`, `keep` ou `reroute`.
L’appelant conserve le budget retourné après application du choix. Seul un
changement consomme une unité. Le budget initial relève de la session.

```python
from p2pinfer.route_choice import ActiveRoute, RouteEstimate, choose_route

routes = [
    RouteEstimate("a", "private", "model1", 900, 100, 0, 0, 0),
    RouteEstimate("b", "private", "model1", 700, 100, 100, 900, 1000),
]
decision = choose_route(
    routes, trust_scope="private", compatibility_id="model1", expected_steps=10,
    active=ActiveRoute("a", degraded=True, at_sync_point=True, reroutes_left=1),
)
assert decision.chosen_id == "a"
assert decision.scores[1].blockers == ("not_amortized",)
```

Le gain de 200 µs par pas atteint exactement les 2 000 µs de frais à dix
pas. À onze pas, la route b économise 200 µs et le budget passe à zéro.

## Refus explicites

Les limites locales v1 sont de 1 à 4 096 routes distinctes, de 1 à 2³¹ − 1
pas et de 0 à 2³¹ − 1 reroutages restants. Chaque durée est comprise entre
zéro et 30 jours, avec ITL strictement positive. Les identifiants suivent
`[A-Za-z0-9._:-]{1,128}`. Les erreurs lèvent `AdmissionError` avec le code
`E_MALFORMED` (type, format ou doublon), `E_LIMIT` (borne), `E_NO_CAPACITY`
(lot vide), `E_UNTRUSTED` (confiance) ou `E_INVALID_STATE` (incompatibilité
ou état incohérent).

## T-074 · Plans et baux sur deux PC

`admitted_route` prend le plan local vérifié produit par `build_plan`, les
réservations confirmées par hôte et les estimations de disponibilité T-048.
La somme des composantes par hôte est arrondie vers le haut en µs.
Le maximum des hôtes correspond à des chargements parallèles. La fonction
refuse les trous de couverture, les dépassements du budget, un bail manquant
ou un dépassement du délai autorisé. L'appelant garde chaque bail vivant
pendant l'utilisation du plan et contrôle le contrat numérique et la confiance.
`RouteCursor` sérialise le choix et la confirmation de chaque pas et conserve
le budget de changements. Les tests couvrent les plans froids, un gain de
15 % exactement, le refus pendant un pas et le budget épuisé.

Lancer `py -m bench.t074_lan ryzen IP_PRINCIPAL` puis
`py -m bench.t074_lan principal IP_RYZEN --report resultat.json`.
Confirmer les huit groupes selon l'ADR-0017. Chaque hôte lance le même modèle
CPU de développement en entier, avec un bail T-067 de 2 Gio de RAM et une
limite CPU de 50 %. Le plan évalue les tenseurs à 1 652 711 octets, hors
coût du processus. Chaque worker effectue une sonde de deux sorties avant
confirmation. Le Ryzen annonce son bail sur le canal authentifié.

[Mesures Windows](../bench/results/t074_lan_windows.json).

| Route | Démarrage avec sonde | p95 prévu | p95 observé | Erreur relative |
|---|---:|---:|---:|---:|
| Principal | 2,32 s | 1,881 ms | 1,860 ms | 1,13 % |
| Ryzen via LAN | 3,54 s | 10,230 ms | 10,243 ms | 0,13 % |

Une première série de 64 sorties par route estime le p95 sur 63 intervalles
Decode, tête et transport compris. La file est vide, les deux routes sont
actives et leur délai de disponibilité résiduel est nul. Le sélecteur choisit
le principal avant une seconde série de 64 sorties par route qui confirme le
classement. Les quatre sorties complètes concordent et les baux sont rendus.
Le banc ne mesure ni migration de KV ni lancement à froid en cours de session.
