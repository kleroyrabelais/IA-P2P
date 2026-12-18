# Santé d’une session pair à pair — T-080, T-346, T-347

Le détecteur du CDC v8 §11.1 se consulte à la demande. Créer un
`HealthDetector` par pair et par session, sérialiser les appels et fournir
des événements authentifiés. Tous les temps sont locaux, en secondes
monotones. Aucun paquet n’est émis par ce module.

## Interpréter les observations

- **Lien** — Appeler `received()` sur trafic entrant confirmé. Un envoi local
  ne prouve rien. Le lien reste inconnu avant la première réception, puis
  expire après 45 s sans réception par défaut. Régler `idle_timeout` selon
  la négociation QUIC et planifier le keep-alive (15 s par défaut) en dessous
  de cette limite. L’état estimé ne remplace pas celui du transport.
- **Agent** — Appeler `heartbeat(sequence, ready=...)` toutes les 1 à 3 s
  (2 s par défaut). Le compteur non signé sur 64 bits augmente à chaque émission.
  Un doublon ou un ancien numéro renvoie False sans rafraîchir les horloges.
  Un battement frais rétablit immédiatement le lien et annonce la capacité.
  `snapshot().available` exige un lien actif et un agent prêt, éventuellement
  en retard. Une réponse QUIC seule ne lève jamais la suspicion applicative.
- **Calcul** — `start(task, stage, phase)` fixe le budget pour une opération
  unique. Consulter `timing(task).overdue` et appeler `finish(task, success=...)`
  même après annulation. Après cinq succès chronométrés du même couple
  étage/phase, le budget vaut 1,5 fois le p95 empirique au rang supérieur,
  borné entre 1 ms et 24 h. Avant cela il vaut 10 s par défaut. Les succès
  tardifs comptent, sauf durées nulles ou supérieures à 24 h. Un dépassement
  ne déclare pas le pair indisponible et ne déclenche aucune duplication.

## Calcul et limites

Pour un silence de durée t, φ = −log10 P(X > t) avec X normale ajustée
aux intervalles de réception, φ plafonné à 300. La moyenne initiale vaut
la période configurée et l’écart-type minimal vaut un quart de cette période.
Les sauts de séquence, intervalles nuls, silences suspects ou supérieurs
à trois périodes sont exclus de l’apprentissage. Soit D le maximum de la
période et de la moyenne. Le retard commence au-delà de 1,5 D. La suspicion
exige à la fois φ ≥ 8 par défaut et un silence supérieur à 2,25 D.
Une perte isolée à cadence nominale conserve donc la disponibilité.

Le modèle gaussien et les marges sont des choix à calibrer. Une forte gigue,
une pause locale ou une partition peuvent imiter une panne. Un battement
ancien encore inédit peut lever la suspicion. Il faut recréer le détecteur
au changement de session. Sans premier battement, l’agent reste inconnu.
La fréquence de consultation borne la précision des transitions observées.

Chaque historique conserve 128 mesures par défaut (5 à 1 024).
Par session, 256 couples distincts sans éviction et 1 024 tâches simultanées
sont admis. Utiliser des identifiants imprimables de 1 à 128 caractères.
Les entrées invalides, dépassements de capacité et reculs d’horloge lèvent
`ValueError`, une tâche inconnue lève `KeyError`. L’adaptateur réseau reste
responsable de la validation des trames et des codes du §7.6.

## Reproduction sur CPU

Depuis la racine, lancer `py bench/t080_health.py` puis
`py -m pytest -q tests/test_health.py`. Le test compare deux simulations
au fichier [de résultats](../bench/results/t080_health.json).
Avec la graine 80 et 32 battements, le budget Decode atteint 180 ms.
À 250 ms la tâche est en retard et l’agent reste prêt. À 4 s une perte
isolée laisse le pair disponible. Après reprise, un nouveau silence
déclenche la suspicion à 4,9 s malgré le trafic entrant (pas de 100 ms).
Le scénario vérifie ensuite l’expiration du lien, le retour occupé puis
la disponibilité. Ces temps simulés ne mesurent pas un réseau réel.
