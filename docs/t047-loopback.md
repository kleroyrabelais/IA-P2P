# T-047 — TCP et Noise sur boucle locale

Essai partiel du §7. Un seul flux continu entre deux extrémités du même
processus, sur 127.0.0.1 et ports éphémères. En direct, un segment TCP.
Avec relais, deux segments et deux threads de copie sans clés ni décodage.
Les tailles et temporisations restent observables. Le processus commun
ne fournit aucune isolation mémoire contre un relais hostile.

## Reproduction depuis la racine

Python ≥ 3.11 avec pytest et l’option LAN du projet. Sur le poste de mesure,
la ligne PYTHONPATH permet à py de réutiliser les paquets LAN déjà présents.
Elle est facultative si le projet et ses dépendances sont déjà installés.

```powershell
$env:PYTHONPATH="src;.venv\lan-cpu\Lib\site-packages"
py -B -m pytest -q -p no:cacheprovider tests/test_t047_loopback.py
py -B -m bench.t047_loopback --mib 8 --repeats 4 --output bench/results/t047_loopback.json
```

Sans --output, le rapport JSON est envoyé sur la sortie standard.
Le banc utilise directement la classe interne `p2pinfer.lan._Channel`
avec certificats temporaires, profil privé et Noise KK. Une nouvelle
connexion est établie par mesure. Après 1 Mio d’échauffement par chemin,
l’ordre des chemins alterne à chaque paire.

La charge est une suite de blocs de 256 Kio générés par SHAKE-256 à partir
de leur indice sur quatre octets en ordre réseau, en commençant à zéro.
Le débit utile divise les Mio envoyés par le temps entre le premier envoi
et la vérification de l’accusé SHA-256 chiffré. Il inclut les contrôles
de route, le chiffrement, la copie et le hachage côté réception. La génération
et la négociation sont hors chronométrage. Les compteurs du relais incluent
la négociation et comptent chaque octet TCP transmis une fois par sens.
Un échec interrompt la mesure. Les tests injectent aussi un condensat erroné
et une modification d’un bit du flux chiffré.

## Essai court sous Windows 11

| Chemin | Transferts vérifiés | Médiane (Mio/s) | Min–max (Mio/s) |
| --- | ---: | ---: | ---: |
| Direct | 4 × 8 Mio | 205,61 | 139,64–210,56 |
| Relais | 4 × 8 Mio | 201,70 | 138,36–207,22 |

Le rapport des médianes vaut 0,981 dans cet [essai](../bench/results/t047_loopback.json).
La dispersion dépasse largement l’écart observé. Ces valeurs ne permettent
pas d’estimer une pénalité stable. Aucun NAT, WAN, trafic concurrent,
worker d’inférence ou relais distant n’est testé. La recette entre deux
NAT et la qualification du RTT sous saturation restent à effectuer.
