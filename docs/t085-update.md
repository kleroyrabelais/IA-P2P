# T-085 · Mise à jour locale et récupération

Recette T-354 et T-355 du CDC v8, §14.3 et §20.4. Exécution Windows CPU local,
Python 3.13.5, cryptography 46.0.3. Chaque installation réside dans un
TemporaryDirectory supprimé en fin de scénario. Les charges de 256 Kio sont inertes.

| Mesure | Résultat |
| --- | ---: |
| Tests ciblés | 17/17 en 0,63 s |
| Arrêts forcés pendant la mise à jour | 7/7 récupérés |
| Arrêts forcés pendant la restauration | 7/7 récupérés |
| Relances avant validation atomique | 12/12 réussies |
| Signature invalide, ancienne version, restauration révoquée | 3/3 refusées |
| Restauration autorisée hors interruptions | 1/1 réussie |
| Réouverture et vérification, médiane sur 14 lectures | 2,126 ms |
| Maximum observé | 4,029 ms |

Le fils quitte par os._exit après vérification, ouverture, écriture partielle,
écriture complète, fsync, fermeture ou remplacement atomique. Le parent rouvre
l'installation et compare tous les octets au paquet attendu. Les six premiers
arrêts conservent l'état initial, le dernier valide le nouvel état. La mesure
englobe la lecture et la vérification des versions conservées, hors lancement
du processus, comparaison et relance. Un passage par point, caches non purgés.

## Politique locale et hypothèses

- Une clé publique Ed25519 épinglée, un canal stable ou beta par installation.
  Le manifeste binaire signé contient le domaine P2Pupd01, le canal, la version
  entière positive sur 64 bits, la longueur et le SHA-256 de la charge (1 à
  4 194 304 octets). La signature couvre la charge via cette empreinte.
  Les clés de test sont éphémères. Aucun secret dans le rapport.
- Le premier provisionnement est explicite. Ensuite, toute installation doit
  dépasser le maximum des deux versions conservées. Seul un appel local explicite
  à restore autorise le retour à la précédente plus basse. Les deux paquets
  permutent, ce qui conserve le maximum après retour. La liste de révocation
  locale fournie à chaque ouverture interdit activation et démarrage. Si la seule
  sauvegarde est révoquée, le retour est indisponible.
- Un seul écrivain, répertoire privé de confiance, remplacement atomique sur
  le même volume. Le fichier pending est ignoré au démarrage puis réutilisé.
  Un état absent ou corrompu bloque la reprise. Protection contre le rejeu de
  paquets sous ces hypothèses uniquement. La substitution d'un ancien répertoire
  par un administrateur et la distribution des révocations restent hors périmètre.
- Ces essais couvrent l'arrêt du processus. Ils ne mesurent ni panne électrique,
  ni durabilité du répertoire, ni installation système Windows/Linux, ni migration
  de protocole N−1, ni intégration au client. Aucun réseau, GPU ou pilote requis.

## Reproduction depuis la racine

```powershell
py -B -m pytest -q -p no:cacheprovider tests/test_signed_update.py
py -B bench/t085_update.py
```
