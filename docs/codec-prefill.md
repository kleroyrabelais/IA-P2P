# T-058 · Codec expérimental de Prefill

Le module `p2pinfer.prefill_codec` traite les matrices BF16 CPU de forme
[positions, largeur]. Il sert au banc E6. Le worker, les valeurs négociées et
les vecteurs normatifs restent inchangés.

## Contrat local

L’appelant fournit la phase du protocole, le nombre de positions attendu et un
`MixedProfile` issu d’une source de confiance. Il lie l’empreinte SHA-256 du
manifeste, le numéro de frontière, la largeur et les indices FP16 strictement
croissants. Une liste vide sert uniquement de témoin naïf. La calibration par
révision et l’authentification du profil relèvent de T-072.

Le format interne MX01 est en petit-boutiste. Les 44 premiers octets contiennent
la version, le condensat du profil et les deux dimensions uint32. Le condensat
lie les paramètres et ne remplace ni signature ni intégrité du contenu.
Suivent une échelle FP32 par position, la matrice INT8 des colonnes ordinaires
dans leur ordre initial puis la matrice FP16 des canaux sélectionnés.

Chaque échelle vaut le maximum absolu des valeurs ordinaires de la ligne divisé
par 127, ou 1 pour une ligne nulle. L’arrondi va au pair le plus proche.
Le décodeur refuse -128, les échelles invalides, les valeurs non finies et toute
incompatibilité de taille ou de profil avant d’allouer la sortie. Les données
brutes et compressées doivent chacune tenir dans 32 Mio. Le traitement par blocs
borne les matrices temporaires à 65 536 éléments chacune.

`prefer_mixed` exige un Prefill d’au moins 64 Kio bruts, des canaux calibrés,
une KL moyenne et un écart absolu de perplexité strictement inférieurs aux seuils,
et un temps de conversion inférieur au temps de transmission économisé.
Les seuils et mesures proviennent du profil validé par l’appelant. Decode reste
en format natif. Toute tentative directe de compression en Decode est refusée.

## Témoin synthétique

```powershell
py -m bench.t058_prefill --report synthetique.json
py -m pytest -q tests/test_prefill_codec.py
```

Le [rapport](../bench/results/t058_synthetic.json) utilise un thread, une
chauffe et dix répétitions. Sur 3 584 colonnes synthétiques, une sur 112 a une
amplitude multipliée par 64. Ces 32 colonnes sont connues du banc. À 512
positions, les 3 670 016 octets natifs deviennent 1 853 484 octets, en-tête
inclus. L’erreur quadratique moyenne sous racine sur les colonnes ordinaires
passe d’environ 0,35 à 0,01 entre INT8 naïf et mixte. Les deux conversions
prennent ensemble 10,27 ms en médiane.

Les économies à 20 Mbit/s sont calculées sur le volume utile. Aucune mesure
de TTFT réel, de logits ou de perplexité ne découle de cet essai. T-042 doit
comparer des données de contrôle indépendantes après T-072. T-073 reste
conditionnée à une qualité et un gain de bout en bout démontrés.

[Mesures T-042 sur M1](e6-prefill.md) : TTFT à 20 Mbit/s et écarts de qualité.
