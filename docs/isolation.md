# T-064 · T-314 · T-315 — Recette CPU (CDC v8 §5.5 et §12.3)

**Sonde CPU validée sur Windows x64 et Ubuntu WSL2 x86_64.**
Les observations ponctuelles figurent dans `bench/t064_isolation.json`.
Aucune de ces recettes ne lance le moteur d'inférence ou du code fourni par un tiers.

## Exécution depuis la racine du dépôt

PowerShell, compte ordinaire, Python ≥ 3.11. Les variables ci-dessous sont
limitées au processus PowerShell courant. pytest doit déjà être disponible.

```powershell
py -B src/p2pinfer/isolation.py
$LASTEXITCODE
$env:PYTHONDONTWRITEBYTECODE="1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
py -m pytest -q -p no:cacheprovider --capture=sys tests/test_isolation.py
wsl -d Ubuntu --exec python3 -B src/p2pinfer/isolation.py
$LASTEXITCODE
```

Dans un shell Linux à la racine du dépôt, exécuter `python3 -B src/p2pinfer/isolation.py`.
Si pytest est déjà présent, lancer aussi
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -q -p no:cacheprovider --capture=sys tests/test_isolation.py`.
Aucun paquet supplémentaire pour la recette. Utiliser un répertoire temporaire
privé sur le système de fichiers natif, notamment /tmp sous WSL.

## Lecture du résultat

Le parent crée un dossier t064- aléatoire, deux fichiers de cache et un témoin
ordinaire à côté du cache. Il ouvre le témoin en
lecture et écriture et contrôle la connexion à son écouteur TCP IPv4 sur
127.0.0.1 et port éphémère. Le worker fixe lit 2, 3 et 5, écrit la somme
des carrés (38) dans le fichier de sortie et tente d'ouvrir le témoin en
lecture puis en ajout. Le parent vérifie résultat et intégrité du témoin.
Le worker tente aussi une création de socket et un connect sur une autre socket.
Le parent vérifie aussi la file des connexions et répète le contrôle positif après l'essai.

| Champ | Linux observé | Windows observé |
| --- | --- | --- |
| cache | 0, ouvertures après restriction | 0, ouvertures après restriction |
| read / write | 13 / 13, EACCES | 13 / 13, errno EACCES du runtime |
| socket / connect | 1 / 1, EPERM | 0 / délai expiré (4 s), aucune connexion reçue |
| cleanup | true | true |
| code de sortie | 0 | 0 |

Le parent attend au plus 10 s sous Linux et 15 s sous Windows pour le worker, termine le processus si nécessaire
et sort du contexte temporaire même sur exception. Une erreur de nettoyage
remonte. Pas de garantie après arrêt brutal du parent. Une erreur de lancement,
un mécanisme absent, une réponse inattendue ou un refus non démontré font
échouer la commande. ECONNREFUSED est toujours rejeté. Sous Windows le délai seul ne suffit pas.

## Linux

Processus Python isolé (-ISB), environnement vide, entrée nulle et sorties
canalisées. Le démarrage et le chargement de ctypes précèdent le confinement
du thread unique. no_new_privs, Landlock ABI ≥ 3 (15 premiers droits traités,
lecture de répertoire et lecture/écriture des fichiers du cache uniquement),
puis filtre seccomp BPF x86_64 par liste d'appels permis. Architecture
inattendue fatale, autres appels refusés avec EPERM, y compris socket,
connect, création de processus et exécution. Le filtre ne ferme pas les
descripteurs existants. La socket de test est réservée à cette sonde.
Les métadonnées via newfstatat peuvent rester visibles. Aucun namespace,
quota de ressources, test IPv6/UDP, GPU, pilote ou audit de résistance à
du code hostile. Un noyau sans Landlock actif échoue sans repli.

## Windows

Le parent crée un profil AppContainer éphémère, sans capacité, et lance
un CPython minimal suspendu sans héritage de handles. Il contrôle le jeton
primaire (TokenIsAppContainer et zéro entrée TokenCapabilities) avant reprise.
Le SID reçoit lecture et exécution sur le runtime temporaire, accès en
modification sur le cache à intégrité basse et lecture de la racine sans
héritage sur le témoin. Le profil et les fichiers sont supprimés à la sortie.
Le test suppose une installation CPython classique avec Lib et DLLs.
Aucune exemption de bouclage ni modification du pare-feu.

Une socket a pu être créée. Le connect TCP IPv4 a expiré, sans connexion
acceptée entre les deux témoins positifs. Le test accepte également WSAEACCES.
Il ne démontre ni l'absence de toute autre communication (LAN, UDP, IPv6,
IPC) ni l'inaccessibilité de tous les chemins système autorisés aux applications.
Le premier essai par emprunt de jeton, conservé dans le rapport, laissait
passer la connexion et a été abandonné.

Cette sonde fixe ne confine pas le worker d'inférence. Avant déploiement,
séparer le transport du calcul, qualifier l'IPC, les poids et bibliothèques
du moteur puis rejouer les contrôles d'accès avec le vrai processus.
