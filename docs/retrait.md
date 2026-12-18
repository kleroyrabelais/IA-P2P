# T-094 · Répétition du retrait sur deux PC

Répétition de procédure sur deux PC du propriétaire, avec le modèle CPU de développement. Ce n'est ni un retrait réel, ni une recette : le MVP reste [non évalué](recette-mvp.md). La liste des résidus vient de ce banc. Elle ne remplace pas la matrice des permissions et durées de conservation de T-051, qui attend le worker isolé.

Les résidus contrôlés et les 23 critères sont dans [`bench/t094_criteres.json`](../bench/t094_criteres.json), publié avant le passage mesuré (commit `fd5f58f`). Le banc refuse de démarrer si ce fichier n'est pas committé.

## Montage

Le nœud `r` porte le dernier étage sur le second PC. Les nœuds `c` et `x` portent chacun un premier étage sur le principal, avec leur propre identité. `x` est retiré et révoqué, `c` et `r` doivent continuer. Le déploiement par empreinte et le registre signé viennent de [T-093](lot-pilote.md), les certificats et listes des [commandes d'adhésion](adr/0020-adhesion-privee.md), utilisées sans modification. La version retirée est une copie qui ne diffère que par un commentaire.

## Procédure et résultats du 18 décembre 2026

[Rapport](../bench/results/t094_retrait_windows.json), un passage de 95,7 s, 23 critères sur 23 remplis.

| Étape | Résultat |
| --- | --- |
| Drainer la version | Session en cours terminée, 112 tokens sur 112 identiques au témoin. Nouvelle demande refusée (`E_NO_CAPACITY`). Trois arrêts complets, zéro KV |
| Retirer la version | Refusée sur les deux PC au démarrage, à la restauration et après un nouveau dépôt. 42 fichiers supprimés par PC |
| Drainer le nœud `x` | Session annulée après 0,3 s à 33 tokens sur 112, préfixe exact du témoin. `c` servait pendant ce temps. Arrêt complet, zéro KV sur les deux étages |
| Retirer sa capacité | `choose_route` passe de `x` à `c`, `build_plan` de `x, r` à `c, r` |
| Révoquer `x` | Avant diffusion de la liste, `x` se reconnecte et reçoit des réponses. Après, le second PC refuse (`E_UNTRUSTED`), certificat encore valide dans le temps |
| Rejouer l'ancienne liste | Refusée par le nœud en service, et par une route neuve munie du plancher de génération conservé |
| Révoquer `r` | Le principal refuse avant d'ouvrir une connexion, aucune reçue par le second PC |
| Service restant | `c` et `r` donnent les sorties du témoin après chaque retrait, la révocation et la purge |

Côté `x`, un refus du second PC se voit seulement comme `E_PEER_LOST` : le pair ferme sans donner de motif.

## Liens ouverts et pairs en retard

- **Lien actif.** La session en cours a été coupée 4,0 ms après l'installation de la liste. `x` avait reçu 6 tokens sur 112.
- **Lien sans trafic.** Il était toujours ouvert 2 s après. La route n'est revérifiée qu'au passage d'une trame. La demande suivante n'a rendu aucun token et le lien s'est fermé. Sans trafic, seul le délai du relais le ferme, 60 s dans ce banc.
- **Pair sans la nouvelle liste.** Il accepte et sert le nœud révoqué jusqu'à l'échéance de l'ancienne liste, 24 heures au plus. Cette échéance vient du code, elle n'a pas été attendue.

## Résidus

Relevés réels sur les deux PC avant, en service, après chaque purge et à la fin. La purge ne supprime que des chemins nommés, vérifiés sous le dossier du passage.

| Résidu | Constat final |
| --- | --- |
| Processus, ports | Aucun restant, PID et date de création comparés |
| Sessions et KV | Zéro dans les compteurs des workers |
| Version retirée, anciens registres, anciennes listes, temporaires | Purgés |
| Clés privées et certificats | Ceux de `x` purgés après sa révocation, sans copie ailleurs dans le dossier. Les autres à la fin |
| Registre et liste courants, état anti-rejeu | Conservés : ils font refuser la version et le nœud retirés |
| Base de l'autorité | Ligne révoquée conservée : elle interdit de réadmettre la même identité |
| Journaux des nœuds | Conservés, vides pendant ce passage |
| Blocs du disque, clichés, sauvegardes | Non vérifiable. Une suppression de fichier n'est pas un effacement sécurisé |
| RAM, fichier d'échange, vidages | Non vérifiable. Un compteur KV à zéro ne prouve pas l'effacement physique |
| Journaux SSH et Windows, antivirus, Prefetch | Non vérifiable sans droits d'administrateur |
| Accès SSH de l'opérateur | Conservé, accordé par le propriétaire hors du réseau du projet |

Témoin : un processus, un port, un fichier de version, une clé et un temporaire laissés exprès ont tous été détectés sur les deux PC, puis purgés. Le banc supprime ensuite ses deux dossiers, y compris ce qui était conservé. Aucun nouveau nom n'est apparu au premier niveau des dossiers temporaire, personnel et de données d'application.

## Risques résiduels

1. Le registre n'est lu qu'au démarrage. Une version retirée continue de servir tant qu'elle n'est pas drainée.
2. L'état anti-rejeu du registre de T-093 n'avance qu'à la première version acceptée. Avant cela, ou si cet état est effacé, l'ancien registre autorise encore la version retirée. Vérifier la version gardée sur chaque PC aussitôt après publication, et ne jamais purger cet état.
3. Sans plancher de génération conservé, une route recréée accepte l'ancienne liste et donc le nœud révoqué. `Route` le garde en mémoire seulement : l'appelant doit l'enregistrer.
4. Une ancienne liste installée par erreur coupe aussi les pairs autorisés. Après rétablissement de la bonne liste, `c` a dû rouvrir son lien.
5. `build_plan` lit un fichier de budgets tenu à la main. S'il n'est pas mis à jour, `x` y reste retenu après son retrait.
6. Le propriétaire d'un nœud retiré garde ce qu'il a copié avant la purge. Seule la révocation le bloque.

## Ce qui est simulé

- Le dépôt n'a pas d'annonce de capacité sur le réseau. L'état « prêt » passe par le canal de contrôle du banc, puis par `HealthDetector`, `choose_route` et `build_plan`, qui sont réels. Les estimations de route et les budgets sont fictifs.
- Le worker sait annuler et s'arrêter, pas laisser finir une session en refusant les suivantes. Ce drainage progressif est fait par le banc.
- La diffusion des listes passe par SSH. Aucun mécanisme du produit ne la fait, et le délai de propagation n'est pas mesuré.
- Le redémarrage avec une ancienne liste est une route recréée dans le même processus.

Limites : un seul passage, deux machines, un opérateur, requêtes synthétiques. `c` et `x` partagent le principal, donc la même adresse. La perte brutale d'un nœud pendant son retrait n'est pas testée.

## Reproduction

Même environnement que [T-093](lot-pilote.md), depuis la racine du dépôt :

```powershell
$env:PYTHONPATH="src"
.\.venv\lan-cpu\Scripts\python.exe -m bench.t094_retrait repetition utilisateur@192.168.1.20 --ssh-cle CLE --ssh-hotes KNOWN_HOSTS --python-distant PYTHON --dossier-distant DOSSIER --rapport resultat.json
```

Tests sans second PC : `py -m pytest -q tests/test_t094_retrait.py`.
