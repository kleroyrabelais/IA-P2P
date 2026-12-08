# Inventaire de l’agent hôte

Depuis ce dossier, `cargo run --locked --release` écrit un objet JSON sur la sortie standard et termine. La sonde échantillonne la charge CPU deux fois, en respectant l’intervalle de mesure du système. La RAM disponible inclut la mémoire récupérable estimée par l’OS. Une erreur de collecte CPU/RAM termine le programme avec un code non nul.

Par défaut, NVML recherche les GPU NVIDIA à l’exécution. Le champ `gpu.status` vaut `ok` après énumération, `unavailable` si la sonde échoue, ou `disabled` pour une compilation avec `--no-default-features`. Chaque GPU découvert expose les mesures disponibles. Un capteur indisponible rend `null`. Ces annonces décrivent les capacités observées et la qualification reste une étape distincte (§5.7).
