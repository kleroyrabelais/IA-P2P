# Simulation des crédits (T-083)

**Décision proposée : garder les crédits désactivés.** La politique candidate résiste aux attaques simulées tant que les audits fonctionnent. Si un groupe contourne les audits, aucun plafond testé ne suffit.

`py -m bench.t083_credits --report bench/results/t083_credits.json` rejoue la simulation. [Résultats](../bench/results/t083_credits.json) sur 30 graines : 40 nœuds honnêtes, 4 identités suspectes, 60 jours, 4 000 unités W par jour. Ce sont des tirages, sans reçu ni signature réels.

## Politique candidate

| Réglage | Valeur |
| --- | --- |
| Plafond payé par paire et par jour | 12 W |
| Probation | 14 jours, 100 W par jour au plus |
| Audits | 15 % en probation, puis 5 % |
| Contestation | 3 jours avant confirmation |
| Demi-vie du solde | 28 jours |
| Exclusion | Après 2 signaux |
| Bonus de file | 0,5 au plus |

## Abus

Gain indu par identité, en part du gain médian d'un nœud honnête (p95) :

| Attaque | Sans politique | Candidate |
| --- | ---: | ---: |
| Reçus mutuels fictifs | 639 % | 0 % |
| Identités renouvelées | 639 % | 0 % |
| Toutes les sorties fausses | 105 % | 0 % |
| 10 % de sorties fausses | 11 % | 0 % |

Les audits repèrent ces attaques dès le premier ou le deuxième jour, et l'exclusion annule la paie du jour : c'est ce qui explique les zéros. La fenêtre de contestation n'ajoute qu'un gain mesurable, sur les identités renouvelées (de 1,4 % à 0 %). Une opération réclamée par deux exécutants n'est payée qu'une fois.

**Audits contournés.** Quand l'auditeur est complice ou prévisible, le groupe garde 24 % du gain médian avec un plafond de 6 W, 46 % à 12 W, 92 % à 24 W et 513 % sans plafond. La limite proposée est de 10 %.

## Coût pour les participants honnêtes

- Le plafond de 12 W laisse 3,3 % du travail honnête impayé (p95). Le nœud le plus touché perd 19 %. À 6 W, la part impayée atteint 13 %.
- Les audits coûtent 5,3 % de calcul en plus. Aucun nœud honnête n'est exclu, avec une hypothèse d'un faux signal pour 100 000 audits qui reste à mesurer.

## Équité

File saturée : les parts suivent les poids à 0,5 % près au pire.

Inondation : un utilisateur au poids maximal dépose d'un coup deux fois la capacité, pendant que les sept autres en demandent la moitié. Les autres obtiennent toujours au moins 99,7 % de leur demande. Leur attente p95 passe de 4,1 à 7,8 unités de temps pour un bonus de 0,5, et à 18,6 pour un bonus de 4 (une tâche dure 1,25 en moyenne).

L'attente maximale d'un utilisateur sans crédit augmente avec le bonus : + 26 % pour un bonus de 0,5, + 51 % pour 1, et elle est multipliée par 3,2 pour 4. D'où un bonus proposé de 0,5.

## Réplication

Un miroir rejoue chaque token de son étage. Répliquer 10 % du travail avec 10 % de duplication ponctuelle atteint 1,20 fois le calcul payé, la limite proposée. Un miroir permanent le double. Ce coût n'est payé à personne, car seule la première réponse valide compte.

## Avant toute activation

1. Choisir les auditeurs au hasard hors du groupe audité, et mesurer si un nœud reconnaît un audit.
2. Ajouter l'analyse de graphe du §13.3, seule défense restante quand les audits échouent.
3. Mesurer le taux de faux signaux entre classes numériques (T-025).
4. Livrer les reçus signés et la procédure de litige (T-082), puis rejouer la simulation avec les volumes du réseau visé. Le plafond par paire dépend directement du nombre de pairs.

Les seuils d'acceptation viennent de cette simulation, pas du CDC, et restent à valider. Le stockage, les relais et les minutes de secours du §13.1 ne sont pas simulés.
