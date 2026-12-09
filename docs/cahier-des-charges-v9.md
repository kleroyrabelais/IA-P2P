# Cahier des charges v9.0 — Plateforme décentralisée d'inférence IA distribuée en P2P

**Proposition complète du 9 décembre 2026, issue de la [v8.0](cahier-des-charges-v8.md).** La v8 reste la référence du dépôt jusqu’à l’adoption de cette proposition. DOIT et NE DOIT PAS expriment une obligation, DEVRAIT une recommandation forte, PEUT une option. Un objectif chiffré devient un résultat de recette lorsque son rapport identifie le matériel, le logiciel, les données et le protocole de mesure.

## 0. Synthèse de la révision

### 0.1 Objet de la v9

Le projet veut exécuter sur un réseau privé un modèle qui dépasse la mémoire de chacun des hôtes participants. Trois résultats permettent d’en suivre l’avancement. Le profil 0 vérifie la coupure sur une seule machine. Le banc M1 vérifie le service complet sur deux machines LAN. Le banc M2 établit le bénéfice mémoire sur une configuration S, M ou L. Les conditions de passage figurent aux §16.5 et §17.3.

### 0.2 Changements de recette depuis la v8

| Sujet | Ce que la recette doit désormais vérifier | Section |
| --- | --- | --- |
| Mémoire | Une coupure contiguë respecte le pic de chaque hôte, y compris les copies locales et les réservations concurrentes | §1.6, §10.1 |
| Latence | Le calcul tient compte du dernier chunk, des ressources partagées, du chemin de retour et du transfert d’un journal distant | §3.2–3.5, §10.5 |
| Qualité | E2 exige l’égalité binaire dans sa configuration déterministe. Une tolérance interclasse nécessite une calibration propre au modèle et à la grandeur comparée | §5.7, §9.7, §16.3 |
| Session | Un refus aval, un ACK perdu ou un ancien propriétaire ne peuvent ni publier un token indu ni monopoliser une réservation au-delà de son bail | §7.6, §8.7, §11.3, §20.2 |
| Confidentialité | La politique couvre embeddings, échantillonnage, caches, secours et audits, avant tout envoi de données d’inférence | §12.4, §12.9 |
| Interfaces | Le manifeste, les trames et l’API de contrôle renvoient à leurs contrats versionnés. L’API utilisateur se teste sur le pipeline réel | §8.8, §14.2, annexes A et B |

### 0.3 Preuves disponibles au 9 décembre 2026

| Élément | Résultat dans le dépôt | Preuve restant à produire |
| --- | --- | --- |
| E1 | Le [banc ITL](../bench/e1_itl_baseline.py) permet d’exercer le protocole de mesure sur CPU synthétique | Série appariée sur M1, matériel et moteur de recette |
| E2, profil 0 | Qwen2.5-7B-Instruct en BF16 sur une RTX 5090, coupure à la couche 14, deux processus CUDA. Les 3 649 536 logits comparés sont identiques sur 16 positions de Prefill et 8 pas de Decode en teacher forcing. Les empreintes et versions figurent dans le [résultat E2](../bench/results/e2_qwen_7b_rtx5090.json) | Recette du moteur intégré sur deux hôtes, aux formes et contextes déclarés |
| Qualité inter-GPU | La [première capture de M1](../bench/results/kat_qwen_7b_rtx5090.md) couvre 1 024 positions en BF16 sur la RTX 5090 | Seconde classe de GPU pour le plancher des logits, puis calibration spécifique des sorties du petit modèle KAT |
| Admission et API | Les [tests du pipeline loopback](../tests/test_pipeline_local.py) couvrent le refus aval et le réemploi du lien. L’[API locale](../client/api-locale.md) dessert le moteur synthétique CPU | Admission sur deux machines authentifiées, isolation du worker et requête HTTP traversant le pipeline LAN |
| E9 et E10 | La [comparaison E9](e9-alternatives.md) documente les alternatives. Le calcul du budget mémoire permet de présélectionner M2 | Mesures comparables des moteurs, exécution de M2 et pics observés sur chacun des hôtes |

### 0.4 Principes directeurs

1. **Mesurer avant de promettre :** tout SLO est associé à un banc, un modèle, une version de moteur et un profil réseau.
2. **Distribuer pour rendre possible**, pas pour accélérer automatiquement une conversation.
3. **Local-first :** le plus petit pipeline qui satisfait la contrainte mémoire et le profil de confiance est préféré.
4. **Un seul moteur de production au MVP.**
5. **Aucune dégradation silencieuse :** ni confidentialité, ni qualité, ni précision, ni contexte, ni mode réseau ne changent sans information et accord du client.
6. **Le client possède l'état conversationnel :** tokens confirmés, paramètres, graine et index de génération.
7. **Aucun pair n'est de confiance par défaut :** modèles, trames, activations, mesures et reçus sont des entrées non fiables.
8. **La protection de la machine hôte est prioritaire :** suspension locale possible à tout moment.
9. **Réutiliser avant de réécrire.**
10. **Le MVP est privé et petit :** ni crédits, ni DHT publique, ni marketplace avant validation du pipeline.
11. **La coupure ne change pas le calcul :** l'équivalence entre exécution monolithique et distribuée est démontrée avant toute optimisation.
12. **Seul le travail validé est récompensé :** ni le temps passé, ni les ressources annoncées.

## 1. Vision, périmètre et décisions

### 1.1 Objet

Plateforme permettant à plusieurs ordinateurs de mutualiser CPU, GPU, VRAM, RAM, stockage et bande passante pour exécuter des modèles de langage trop volumineux pour une seule machine, par pipeline de plages de couches Transformer réparties entre nœuds.

### 1.2 Modes de participation et types de réseau

- Modes : consommateur, contributeur, hybride. Les limites locales de l'utilisateur ont toujours priorité et la suspension immédiate reste toujours possible.
- Réseaux : **local** (une machine), **privé** (groupe autorisé : amis, établissement, association, PME ; cible prioritaire), **public** (ouvert, avec réputation ; hors MVP).

### 1.3 Cas d'usage priorisés

1. Réseau privé de 2 à 10 machines pour un modèle qui ne tient pas dans la VRAM d'un seul participant.
2. Pool LAN de machines proches (faible latence, débit élevé).
3. Swarm régional pour inférence interactive dégradée, après validation expérimentale.
4. Pool distant à forte latence pour Prefill, batch et tâches asynchrones, jamais présenté comme un chat fluide.

### 1.4 Hors périmètre initial

Entraînement et fine-tuning distribués ; performances équivalentes à un GPU local sur Internet ; confidentialité absolue sur des nœuds non approuvés ; preuve cryptographique complète de calcul ; monnaie, blockchain ou marché financier ; support universel des architectures, quantifications et backends.

### 1.5 Décisions recommandées pour démarrer

| Décision | Choix recommandé | Motif | Condition de révision |
| --- | --- | --- | --- |
| Architecture du MVP | Transformer decoder-only dense, batch 1 d'abord, liste blanche d'architectures testées | Réduit les variables et valide le contrat d'activation | Autre architecture après M1 et M2 |
| Moteur de référence | PyTorch avec code de modèle contrôlé (versions épinglées), accès direct aux blocs, aux états cachés et au KV par partition | Contrôle du forward, du KV et des tests numériques | Remplacé si un moteur mature offre les six capacités du §9.2 sans fork lourd |
| Moteurs comparés | llama.cpp RPC sur LAN de confiance uniquement, vLLM et autres derrière adaptateurs | La comparaison E9 documente les révisions et limites examinées | Évolution amont, sécurité, benchmarks reproductibles |
| Moteur de production | Un seul, choisi à la fin de la Phase 0 d'après les expériences du §17.2 | Évite de maintenir deux runtimes trop tôt | Le second devient une intégration ultérieure |
| OS | Ubuntu LTS d'abord ; Windows 11 ensuite (Job Objects, TDR, tests GPU dédiés) | Réduit la matrice de diagnostic | Capacité de l'équipe |
| GPU | NVIDIA / CUDA | Moins de pilotes et de backends | AMD, Intel, Apple après stabilisation |
| Réseau | LAN d'abord, privé WAN ensuite, public hors MVP | Contrôle d'accès et débogage plus simples | Audit indépendant avant bêta publique |
| Modèles | M1 : 7 à 8B instruct. M2 : modèle dense connu choisi par la règle du §1.6 | M1 valide l'équivalence, M2 démontre l'intérêt mémoire | Licence, architecture, disponibilité |
| Contexte de recette | 4 096 tokens ; 8 192 après mesure mémoire | Ne pas confondre preuve du pipeline et test de contexte long | KV mesuré par architecture |
| Sortie du modèle | MVP : option A (échantillonnage sur le dernier nœud) sur réseau privé de confiance. Option D (tête locale sur GPU) pour les profils confidentiels, à partir de la Phase 3 | Trafic minimal au MVP ; coût et confiance de chaque option chiffrés en §3.5 et §9.5 | Résultats des expériences E5 et E8 (§17.2) |
| Sécurité des modèles | Aucun code distant ; trust\_remote\_code désactivé ; gabarits de chat évalués par un moteur sandboxé ou précompilés ; dépendances et parseurs épinglés | Évite l'exécution automatique de code tiers | Support d'une famille après audit |
| Données | Exclure prompts, tokens et activations des logs, traces et métriques | Préserver le contenu conversationnel sur tout le chemin | Vérification à chaque changement d’instrumentation |
| Traçabilité des décisions | Chaque décision structurante fait l'objet d'une fiche courte (contexte, options, choix, conséquences) dans le dépôt | Décisions réversibles et auditables | — |

**Règle moteur :** un moteur n'est pas retenu parce qu'il sait charger le modèle localement. Il doit prouver les six capacités du §9.2.

### 1.6 Profils de banc et choix de M2

| Profil | Matériel | M2 indicatif | Ce que le profil valide |
| --- | --- | --- | --- |
| 0 | Une machine, deux processus (CPU ou un GPU) | Aucun (M1 seulement) | Correction du protocole et équivalence de coupure ; pas la valeur mémoire |
| S | 2 hôtes avec GPU de 8 Go | ≈ 12 à 14B quantifié 4 bits (≈ 7 à 9 Go de poids) | Valeur mémoire à petite échelle |
| M | 2 hôtes avec GPU de 12 Go | ≈ 24B quantifié 4 bits (≈ 14 à 15 Go) | Valeur mémoire intermédiaire |
| L | 2 hôtes avec GPU de 16 Go | ≈ 30 à 32B quantifié 4 bits (≈ 18 à 20 Go) | Profil de référence pour une démonstration complète |

**Choix de M2.** Fixer la révision, le dtype des poids et du KV, le contexte total de recette, la concurrence et les règles d’offload avant le calcul. Pour le profil GPU, comparer les candidats à politique identique de résidence en VRAM. Aucun hôte admissible ne doit pouvoir exécuter seul le modèle dans ce profil. Le budget de chaque hôte et l’assiette de la marge sont définis au §10.1.

La somme des VRAM utiles est un premier filtre. La preuve exige ensuite un plan de plages contiguës `[start, end)` et un budget vérifié pour chaque hôte, y compris embeddings, tête et copies des poids liés lorsqu’ils résident sur deux appareils. Exemple avec deux budgets disponibles de 7 Gio et deux groupes indivisibles de 7,5 et 2,5 Gio, tous frais compris. La somme de 14 Gio dépasse les 10 Gio requis, mais aucun hôte ne peut porter le premier groupe. Le rapport E10 fournit les pics mesurés pendant le chargement, le Prefill et le Decode, au contexte de recette.

L’estimation de 0,6 octet par paramètre en 4 bits sert à présélectionner les fichiers. Le rapport utilise leurs tailles réelles. Un troisième hôte sans GPU, un switch 1 Gbit/s, un simulateur WAN et une VM relais complètent le banc dès la Phase 2.

## 2. Principes d'architecture et plans fonctionnels

### 2.1 Trois plans

| Plan | Responsabilités | Règle |
| --- | --- | --- |
| Données | Activations, éventuelles données KV | Communication directe pair à pair ; le coordinateur n'est jamais sur le chemin critique |
| Contrôle | Découverte, admission, sessions, placement, files, identité, crédits | API versionnée, journal d'événements, état transactionnel explicite |
| Stockage | Manifestes, poids, shards, cache | Contenu adressé par empreinte, vérification avant chargement |

### 2.2 Règle local-first

Ordre de préférence à chaque requête : (1) nœud local seul, (2) nœud privé de confiance seul, (3) pipeline minimal dans le même LAN ou la même région, (4) pipeline étendu ou séparation Prefill / Decode si les mesures le justifient. La distribution n'est activée que pour résoudre une contrainte de mémoire, de disponibilité ou de débit agrégé. La décision est expliquée au client avant l'exécution (exemple : « ce modèle ne tient pas localement ; pipeline à 3 nœuds, ITL estimé 90 ms, confidentialité : réseau privé »). Aucune distribution ni dégradation n'est déclenchée sans que le client en voie le coût.

### 2.3 Composants et processus

| Composant | Fonction | Technologie de référence | Règle |
| --- | --- | --- | --- |
| Client desktop | Chat, consentement, API locale, source de vérité de la session | Tauri + React / TypeScript | Conserve l'historique de tokens et la graine d'échantillonnage |
| Agent hôte | Inventaire, quotas, réseau, thermique, supervision | Rust | Seul processus autorisé à ouvrir des connexions réseau |
| Engine Worker | Exécution des partitions | Adaptateur vers PyTorch, llama.cpp ou vLLM | Processus enfant sans réseau, IPC locale uniquement |
| Orchestrateur | Admission, placement, files, sessions | Service séparé | Coordinateur unique au MVP |
| Réseau P2P | Identité, découverte, connexions, relais | libp2p + QUIC, TCP / Noise en repli | Overlay chiffré (type WireGuard) possible pour le prototype |
| Store | Manifestes, cache, shards | SQLite + contenu adressé par hash | Schéma de base versionné |

Un hôte multi-GPU est un **nœud composite** : ses GPU peuvent héberger des partitions consécutives reliées par PCIe ou NVLink ; le contrat externe (partitions, frontière, KV) reste identique.

### 2.4 Coordination

- **MVP.** Un coordinateur unique sur le réseau privé. Pendant son indisponibilité, les routes déjà admises peuvent continuer dans la limite de leurs droits et réservations confirmés. Les nouvelles admissions s’arrêtent, les préparations incomplètes expirent (§20.2) et la reprise sur une autre route attend une autorité de placement disponible.
- **Ensuite :** cluster Raft de 3 ou 5 membres opérés sur des nœuds stables ; jamais de membre votant grand public. Sans quorum, les écritures transactionnelles (crédits, révocations, adhésions) sont suspendues.
- **Mode dégradé :** les reçus sont conservés localement et synchronisés au retour du coordinateur.

### 2.5 Interfaces stables et versionnement

- EngineAdapter, TransportAdapter et StoreAdapter sont les trois frontières de remplacement.
- Le protocole réseau, le schéma de manifeste, l'API de contrôle et le format du cache sont versionnés indépendamment de la version du cahier des charges, avec compatibilité n−1 au minimum pendant une migration contrôlée ; sinon refus explicite avec code d'erreur.
- Les messages de contrôle sont structurés et versionnés ; les activations utilisent un format binaire strict avec limites de taille.
- Chaque changement de schéma exige migration, test de compatibilité et retour arrière.

### 2.6 Contrat de données d'une requête

1. Le client conserve le texte, les paramètres d'échantillonnage, la graine et la séquence de tokens confirmés.
2. Le tokenizer et le gabarit de chat sont identifiés par empreinte. Un seul composant tokenise une requête donnée, et la tokenisation d'un jeu de textes de test produit des identifiants identiques sur tous les nœuds concernés (§16.4).
3. L'entrée est convertie en identifiants ; l'embedding et les couches initiales sont exécutés là où le plan le spécifie.
4. Chaque frontière transmet le paquet de tenseurs de frontière (§2.7) dont la forme, le dtype, la position, la phase et la classe numérique ont été négociés.
5. La tête de sortie et l'échantillonneur suivent l'option déclarée (§9.5) ; tout aléa est tiré par un générateur à compteur dépendant de la graine, de la session, de l'index de token et de l'indice de tirage (§9.6).
6. Le client conserve un préfixe ordonné de tokens confirmés. Un token n’est visible qu’après validation de la route et de l’index attendu. Le mode permettant la reprise après redémarrage enregistre la confirmation côté client avant publication.
7. Chaque index a un seul propriétaire de tentative autorisé à le confirmer. Un identifiant d’opération déduplique un message sur un lien. La reprise sur un nouveau lien doit aussi vérifier le préfixe confirmé et écarter les réponses tardives de la tentative précédente (§11.3).

### 2.7 Contrat de frontière de partition

- Entre deux partitions consécutives transite un **paquet de tenseurs de frontière** déclaré par le manifeste : liste nommée (nom, forme symbolique, dtype natif, rôle). Pour un Transformer dense standard, un seul tenseur (le flux résiduel, de forme tokens × d) plus les métadonnées de position.
- Les architectures à tenseurs annexes (états récurrents, embeddings par couche, KV partagé entre couches, informations de routage d'experts) déclarent ces tenseurs explicitement. Si leur volume dépasse 25 % du tenseur principal, l'architecture est exclue du MVP.
- Une coupure est **valide** seulement si l'exécution distribuée n'a besoin d'aucun état hors du paquet déclaré et des KV locaux. Le partitionneur le vérifie par analyse du graphe de calcul et la recette par le test de coupure (§9.7).
- Le dtype de frontière est le dtype natif du moteur ; un cast est une dégradation déclarée et testée (§9.8).

## 3. Modèle de performance et dimensionnement

### 3.1 Deux phases, deux goulets d'étranglement

- **Prefill :** calcul et bande passante montante (tout le prompt traverse chaque lien).
- **Decode :** latence cumulée des liens et bande passante mémoire des GPU (un token traverse toute la chaîne).

### 3.2 Formules de dimensionnement

Pour une séquence de `n > 0` tokens, utiliser des chunks de taille maximale `c`, avec `m = ceil(n / c)` et `c_j = min(c, n − (j−1)c)` pour `j = 1…m`. Relever le chemin et le sens de chaque transfert. Avec `k` nœuds de calcul, un client distinct et un retour direct du dernier nœud, un tour utilise `k + 1` liens dirigés. Un client colocalisé ou un retour relayé par les étages précédents change ce décompte.

- **Decode.** Pour une séquence, sommer sur le chemin critique le calcul de chaque étage, la lecture et le calcul de tête, l’échantillonnage, les transferts utiles et les attentes. Chaque durée intervient une fois. Si le temps d’étage inclut la tête ou si le transfert applicatif inclut sa file, isoler la composante avant d’ajouter une ligne de coût. Sur un lien, la propagation aller et la sérialisation des octets transmis sont distinctes. RTT/2 suppose un chemin symétrique.
- **Volume de frontière.** Un état caché dense de dimension `d` et de largeur native `b` occupe `d × b` octets par position. Pour `d = 8 192`, compter 16 Kio en FP16/BF16 ou 32 Kio en F32. Ajouter séparément les tenseurs annexes (§2.7), les descripteurs de trame et les octets du transport. Les débits en bit/s sont décimaux, avec 8 bits par octet. Kio, Mio et Gio utilisent les puissances de 1 024.
- **Prefill chunké.** Pour des étages en série traitant chacun un seul chunk à la fois, soit `s[i,j]` le service du chunk de taille `c_j` à l’étage `i`, au préfixe déjà traité. En partant de `F[0,j] = F[i,0] = 0`, calculer `F[i,j] = max(F[i−1,j], F[i,j−1]) + s[i,j]`. Le dernier chunk sort à `F[k,m]`. Exemple, deux étages mettent respectivement 10 et 11 ms, puis 1 et 100 ms pour leurs deux chunks. Les fins du second étage sont à 11 et 121 ms. Le goulet change entre les chunks.
- **Chevauchement.** Un transfert sortant qui bloque l’étage entre dans son temps de service. Si le lien travaille en parallèle, le représenter comme une ressource supplémentaire avec son propre calendrier. Une liaison partagée se réserve une seule fois à chaque instant. Sans chevauchement, sommer les services et transferts effectivement exécutés.
- **TTFT.** Mesurer sur l’horloge monotone du client le délai entre la soumission et le premier token confirmé. Inclure attente, mise en service froide, entrée, Prefill, tête, tirage et retour selon leur ordre réel et leurs éventuels recouvrements. Le premier token vient de la dernière position du Prefill. Pour HTTP, relever aussi le délai jusqu’au premier contenu SSE visible. Un en-tête ou un événement vide ne termine pas cette mesure.
- **Débit agrégé :** `R_agg ≤ min_i R_i(batch, contexte, dtype, moteur, bande passante)`. Il est publié séparément de l'ITL par session.
- **Spéculation.** Pour une probabilité conditionnelle d’acceptation constante `α` et `γ` propositions, `E[N] = 1 + α + … + α^γ`, soit 2,77 pour α = 0,7 et γ = 4. Gain mesuré `S = E[N] × T_decode_base / (T_draft + T_verify + T_réseau_extra + T_contrôle)` pour des composantes sans recouvrement. Désactiver si S < 1,1.
- **Mise en service.** `T_ready` va du début de la préparation du placement jusqu’aux partitions vérifiées, chargées, initialisées et prêtes au forward. Mesurer téléchargement, vérification, copie vers l’appareil, initialisation et warm-up sur leur chemin critique.
- **Reprise.** Du dernier service disponible jusqu’à la continuation, mesurer détection, sélection et reconnexion, préparation du remplaçant, acheminement des entrées absentes, rejeu au contexte réel et redémarrage du pipeline. Cumuler les durées sur le chemin critique. Le terme `2 × paramètres` approche les opérations denses par token et omet notamment l’attention au préfixe.
- **Surcoût par saut :** `T_saut = T_ipc + T_sérialisation + T_lancement_noyaux` ; budget ≤ 1 ms par saut en Decode sur LAN.

Toutes les formules sont des modèles d'estimation. Valeurs de référence, unités et hypothèses figurent avec chaque benchmark.

### 3.3 Exemple 1 — WAN à 20 Mbit/s, 70B Q4, 4 nœuds (ordre de grandeur)

Hypothèses illustratives, option A et client distinct avec retour direct. Les quatre étages lisent ensemble 40 Go hors tête à 500 Go/s. La tête ajoute 2 Go sur le dernier nœud. Chacun des cinq liens présente un RTT symétrique de 30 ms et 20 Mbit/s de débit utile dans le sens emprunté. Sous ces hypothèses, le chemin relève de la classe Continental du §4.1.

- Lecture des étages puis de la tête, soit environ 80 + 4 ms.
- Propagation sur cinq liens, soit 75 ms. Trois frontières transportent chacune 16 Kio par token, soit 3 × 6,55 ms de sérialisation. Les deux messages d’extrémité de quelques octets sont négligés dans cet exemple.
- **Total illustratif de 179 ms par token, soit environ 5,6 tokens/s**, avant files, tramage et variabilité.
- **Prefill de 2 000 tokens :** 2 000 × 8 192 × 2 octets ≈ 31,25 Mio par frontière, soit ≈ 262 Mbit : ≈ 13 s par lien à 20 Mbit/s, ≈ 2,6 s à 100 Mbit/s ; INT8 divise le volume par deux sans garantir le même gain de bout en bout. Avec chunks recouverts, le TTFT se rapproche du maximum entre le transfert d'un lien et le calcul d'un étage, plus le remplissage, au lieu de la somme.

Cette estimation suppose les débits soutenus indiqués. Le banc mesure la concurrence, les files et les distributions de latence.

### 3.4 Exemple 2 — LAN, M2 (profil L), 2 nœuds (ordre de grandeur)

Hypothèses de cet exemple à contexte long, distinct de la recette initiale à 4 096 tokens. Les deux plages lisent chacune environ 9,5 Go hors tête à 450 Go/s. Le lien offre 1 Gbit/s avec RTT d’environ 0,4 ms. Le KV est mesuré à 8 192 tokens.

- Lecture de 9,5 Go : ≈ 21 ms par étage, soit ≈ 42 ms. Réseau LAN (3 liens) ≈ 2 ms. Tête ≈ 3 à 4 ms. Surcoûts moteur et copies ≈ 2 à 3 ms.
- **ITL ≈ 45 à 55 ms (≈ 18 à 22 tokens/s)** dans ce modèle simplifié ; il ne devient un SLO qu'après benchmark.
- La taille des poids seule ne suffit pas à admettre un nœud : il faut ajouter le KV de sa plage de couches, les activations, les buffers, la fragmentation et une marge (§10.1).
- Sur LAN, le Prefill est dominé par le calcul ; sur une ligne résidentielle, par le transfert. Le moteur mesure et démontre le goulot réel.

### 3.5 Exemple 3 — coût de la tête de sortie

Avec 128 000 entrées et d = 8 192, la matrice de tête dense FP16 occupe 2 097 152 000 octets, soit 1,95 Gio. Une lecture complète à 500 Go/s coûte environ 4,19 ms. Le tableau suppose un retour direct, un identifiant de 4 octets et des valeurs FP16. Les durées de transfert couvrent la sérialisation des données utiles.

| Option | Transfert retour par token | Durée à 20 Mbit/s | Calcul de tête | Remarque |
| --- | --- | --- | --- | --- |
| A — échantillonnage sur le dernier nœud | 4 octets | 0,0016 ms | ≈ 4,2 ms sur le dernier nœud | Confiance élevée requise |
| B — top-k approximatif (k = 64) | 384 octets | ≈ 0,154 ms | ≈ 4,2 ms sur le dernier nœud | 64 paires (identifiant, score), hors normalisation éventuelle |
| C — logits complets (FP16) | 256 000 octets | 102,4 ms | ≈ 4,2 ms sur le dernier nœud | ≈ 2,05 ms de sérialisation à 1 Gbit/s |
| D — tête locale | ≈ 16 Kio | ≈ 6,6 ms | Client : ≈ 4 ms sur GPU à 500 Go/s, ≈ 40 ms sur CPU DDR5 à ≈ 50 Go/s (≈ 20 ms en Q8) | Un GPU côté client est quasi indispensable |

Conséquences :

1. La tête est un étage supplémentaire par sa lecture mémoire : l'étage qui l'héberge porte moins de couches (§8.2).
2. L'option D sans GPU côté client est déconseillée en interactif (≈ +40 ms par token).
3. L'option C est réservée au LAN ou aux liens montants ≥ 100 Mbit/s.
4. Avec la spéculation, les γ + 1 positions partagent une seule lecture des poids de tête : le coût reste voisin de celui d'une position tant que γ est petit.

### 3.6 Leviers d'optimisation

| Levier | Indicateur visé | Condition de bénéfice | Coût / risque | Phase |
| --- | --- | --- | --- | --- |
| Réduire le nombre de nœuds | ITL | Un nœud plus gros héberge davantage de couches | Moins de redondance, admission mémoire plus dure | 1 à 3 |
| Placement collant | T\_ready | Partitions déjà vérifiées en cache | Placement parfois non optimal | 3 |
| Chunked Prefill | TTFT | Chunk adapté au ratio calcul / transfert | Ordonnancement, buffers, TDR | 3 |
| Prefill sans blocage (Decode inclus dans le batch du chunk) | ITL multi-sessions | Plusieurs sessions sur un même étage | Complexité du batch | 3 |
| Compression des activations | TTFT sur lien lent | Gain de transfert supérieur au coût de quantification | Qualité, valeurs aberrantes | 3 |
| Micro-batching | Débit agrégé | Plusieurs séquences, GPU sous-utilisé | KV plus grand, ITL individuel | 3 |
| Prefix caching | TTFT | Préfixes identiques dans un même domaine de confiance | Fuite par timing si mal isolé | 3 |
| Persistance de session et paliers KV | TTFT des tours suivants | Conversations longues | Mémoire retenue | 3 |
| Décodage spéculatif | ITL WAN | α élevé, option de sortie compatible (§9.9) | Rollback du KV, calcul supplémentaire | 3 |
| Journal d'activations | Temps de reprise | Nœud de secours disponible | Bande passante miroir, mémoire | 4 |
| Réplicas et choix par le client | ITL p95 | Réplicas chauds | VRAM et énergie | 3 à 4 |
| Hedged requests | Latence de queue | Coût de cohérence du KV maîtrisé (§11.2) | Charge dupliquée | 4 |
| Prefill / Decode séparés | TTFT et ITL | Transfert du KV moins coûteux que le gain | Orchestration ; pas de gain de débit garanti | 6 |
| SSM / MoE | Mémoire, communication | Runtime adapté | Routage, état récurrent | 6 |

Un levier n'est activé par défaut qu'après un test A/B sur le même modèle, le même prompt, le même profil matériel et le même profil réseau.

### 3.7 Limite fondamentale à documenter

Pour une seule conversation sans spéculation, la dépendance autorégressive interdit de recouvrir les étages : un seul token est en vol dans la chaîne. Les gains de vitesse viennent donc d'un nombre de sauts réduit, de la spéculation ou de la concurrence entre sessions. Cette limite est expliquée à l'utilisateur dans l'interface.

## 4. Classes réseau et objectifs de service

### 4.1 Classes

| Classe | RTT p95 inter-nœuds | Débit montant utile | Usage par défaut |
| --- | --- | --- | --- |
| LAN | < 2 ms | ≥ 1 Gbit/s | Interactif ; Tensor Parallelism seulement si pile et benchmark le justifient |
| Régional | ≤ 25 ms | ≥ 50 Mbit/s | Pipeline interactif à 2–4 nœuds après benchmark |
| Continental | ≤ 60 ms | ≥ 20 Mbit/s | Interactif dégradé, Prefill séparé ou batch |
| Étendu | 60 à 120 ms | ≥ 20 Mbit/s | Batch, Prefill séparé, stockage |
| Mondial | > 120 ms ou instable | Variable | Batch asynchrone, distribution de modèles |

Mesurer entre pairs le RTT p50/p95, la latence sous charge et le débit utile dans le sens de transfert. Affecter d’abord un lien instable à la classe Mondial. Pour un lien stable, choisir la première ligne dont toutes les conditions sont remplies, de LAN à Mondial. Si aucune ne convient, conserver les mesures et classer la route « hors profil ». Attribuer une classe à la route selon son lien limitant et vérifier le SLO de bout en bout. Le reclassement dynamique applique une hystérésis.

### 4.2 SLO à valider

| Indicateur | Cible initiale | Condition |
| --- | --- | --- |
| ITL LAN, M1, 2 nœuds | ≤ 1,5 × mono-nœud (MVP), ≤ 1,3 × (Phase 3) | Modèle, GPU et backend fixés avant recette |
| ITL LAN, M2, 2 nœuds | ≤ 1,3 × l'ITL prédit par §3.2 à partir des mesures de M1 | M2 ne tient pas sur un hôte : pas de référence mono-nœud mesurable |
| 70B Q4, régional, 3–4 nœuds | ≥ 5 tok/s sans spéculation | Objectif à soumettre au banc régional du §17.3 |
| TTFT, prompt de 1 000 tokens, régional | ≤ 8 s | Profil matériel et réseau de référence documenté |
| Reprise après perte d’un nœud (4 000 tokens) | ≤ 10 s | Remplaçant prêt et journal miroir complet. Publier séparément le résultat sans miroir et le recalcul |
| Straggler | Bascule en ≤ 500 ms | Réplica miroir et route préétablie (§11.2) |
| Mise en service, partition de 10 Go en cache disque | `T_ready` ≤ 60 s | NVMe, de la préparation jusqu’au moteur prêt au forward (§3.2) |
| Time-to-ready, partition à télécharger | Estimation affichée à ± 25 % | Taille ÷ débit utile mesuré |
| Surcoût par saut en Decode, LAN | ≤ 1 ms | IPC, sérialisation, lancement de noyaux |
| Qualification d'un nœud (§5.7) | ≤ 2 min | Microbenchmarks, test à réponse connue, sondes réseau |
| Agent au repos | ≤ 1 % CPU et ≤ 200 Mio RSS | 10 minutes sans session |
| Arrêt des nouvelles admissions | < 1 s | Libération GPU ≤ 2 s si moteur et pilote le permettent |
| Intégrité des modèles | 100 % des chunks validés avant utilisation | Rejet si empreinte ou signature invalide |
| Détection d'un nœud falsifiant | Voir §12.5 | Taux d'audit fixé |

**Règle de publication :** un SLO n'est publié qu'après le protocole du §16.1, avec médiane, p95, dispersion, matériel, moteur et conditions réseau.

## 5. Détection des ressources et protection de la machine hôte

### 5.1 Inventaire

L'agent mesure : GPU (fabricant, modèle, VRAM totale et libre, backend, bande passante estimée, puissance, température, utilisation), CPU (modèle, cœurs, extensions, charge), RAM (capacité, pression mémoire, plafond autorisé), stockage (espace de cache, débit de lecture, latence), réseau (débit montant et descendant utile, RTT p50/p95, jitter, pertes, Working Latency, chemin direct ou relayé). Les capacités annoncées sont des indications ; le scheduler s'appuie sur la qualification (§5.7) et sur des mesures continues.

### 5.2 Quotas configurables

Plafonds RAM, VRAM, CPU, GPU et nombre de sessions ; débit montant total ; espace disque du cache ; puissance GPU maximale et température cible lorsque les interfaces matérielles le permettent ; horaires de contribution ; liste d'applications qui suspendent la contribution.

### 5.3 Mode jeu et dégradation locale

À la détection d'un jeu plein écran, d'une application prioritaire ou d'une charge locale excessive, l'agent suit quatre étapes distinctes : (1) arrêt des nouvelles admissions, (2) annulation des calculs, (3) libération des allocations du worker, (4) destruction du contexte GPU si nécessaire. Aucune garantie universelle de libération de la VRAM en 2 secondes n'est promise ; la suspension immédiate reste disponible depuis l'interface.

### 5.4 Gouverneur thermique et énergétique

Télémétrie à 1 s par défaut. L'agent réduit d'abord les admissions et la concurrence, puis suspend les travaux non critiques en cas de dépassement durable. NVML, ROCm SMI et RAPL sont des adaptateurs optionnels. La sécurité thermique du matériel prime sur les crédits et sur la continuité d'une session distante.

### 5.5 Mécanismes d'application des quotas

Un quota n'existe que si son application et ses limites sont documentées.

| Ressource | Linux | Windows | Limite connue |
| --- | --- | --- | --- |
| CPU | cgroups v2 (cpu.max, cpu.weight) | Job Objects | Contrôle par processus, pas de garantie de latence |
| RAM | cgroups v2 (memory.max, memory.high) | Limite de Job Object ou de processus selon la version | Le worker est tué en premier en cas de manque de mémoire |
| VRAM | Arène préallouée bornée par worker, admission et surveillance NVML | Même principe | Pas de quota matériel universel par processus sur GPU grand public |
| GPU | Limitation de concurrence, micro-batches, pauses entre chunks | Même principe | Pas de partage fin garanti ; suspension locale prioritaire |
| Réseau | Pacer applicatif, tc / eBPF en complément | Pacer applicatif | Contrôle OS variable selon les privilèges |
| Disque | Quota de répertoire, priorité d'E/S | Idem | Dépend du système de fichiers |
| Fichiers, handles | Namespaces, seccomp, Landlock | AppContainer ou jeton restreint | Pilote GPU hors du bac à sable |

- **VRAM :** le worker réserve poids, KV et workspace avant admission. Une session n'est admise que si le pic estimé plus la marge reste dans le budget. La plateforme ne prétend pas empêcher un autre processus de consommer la VRAM après coup ; elle détecte la pression, refuse les nouveaux travaux et libère ses allocations.
- **Windows et TDR :** la durée maximale d'un noyau GPU dépend de l'OS, du pilote et de la configuration. Les noyaux et chunks sont bornés ; le logiciel NE DOIT PAS modifier les paramètres TDR de l'hôte ; aucun délai fixe de réinitialisation n'est promis.
- **Affichage :** une marge de VRAM dédiée à l'OS et au bureau est configurable ; valeur initiale : le maximum entre 1 Gio et 10 % de la VRAM totale.

### 5.6 Détection d'activité locale

Signaux : application plein écran ou liste d'applications prioritaires, charge GPU externe, inactivité clavier / souris, batterie, mode économie d'énergie, température. Politique par défaut sur portable : contribuer uniquement sur secteur et après une inactivité minimale configurable. Les transitions appliquent une hystérésis.

### 5.7 Qualification de nœud

À l'enrôlement, à chaque changement de pilote, de version de moteur, de matériel ou de comportement thermique, et au moins toutes les 24 h :

1. **Microbenchmarks :** bande passante mémoire, débit matriciel par dtype, latence de lancement de noyau, surcoût par saut.
2. **Test à réponse connue (KAT).** Exécuter la partition sur l’entrée du vecteur signé. Consigner séparément « bit à bit » et « dans la tolérance calibrée », avec modèle, sortie, matériel, moteur et dtype correspondants (§16.3). Une route déterministe exige le premier verdict. Le test qualifie le comportement observé dans cette configuration.
3. **Sondes réseau** vers les voisins candidats (RTT, débit utile, Working Latency).

Les résultats sont signés par l'agent, horodatés, expirent (24 h par défaut), ne sont pas transférables et sont recoupés avec les mesures de production. Un échec du KAT place le nœud en quarantaine (aucune admission) jusqu'à requalification ; une classe déclarée mais non démontrée est ignorée.

## 6. Formats, manifestes et distribution des modèles

### 6.1 Séparer conteneur, dtype et quantification

Le manifeste DOIT décrire indépendamment : le conteneur (GGUF, Safetensors…), le dtype de chaque tenseur (F16, BF16, F32, FP8 précis, INT8…), la méthode de quantification et ses paramètres (`Q4_K_M`, AWQ, GPTQ…), le moteur, la version, le backend et les noyaux capables de les exécuter, la classe numérique et les résultats des tests d'équivalence. Une matrice de compatibilité explicite remplace toute association fixe format / quantification.

### 6.2 Partitionnement

Les fichiers physiques et les partitions exécutables sont distincts : un shard de téléchargement n'est pas nécessairement un bloc de modèle exécutable.

- Les plages de couches utilisent des indices à partir de zéro et l’intervalle semi-ouvert `[start, end)`. Les couches 0 à 9 forment l’intervalle `[0, 10)`, encodé en JSON par `"layer_range": [0, 10]`.
- Un partitionneur produit les listes de tenseurs, tailles mesurées, dépendances, fichiers sources, paquet de tenseurs de frontière (§2.7) et manifeste.
- Un nœud ne récupère que les poids de ses partitions, les dépendances communes requises et les réplicas prévus.
- Le découpage préserve les dépendances propres à l'architecture (embedding partagé, normes, RoPE, experts, états SSM).
- Le MVP ne supporte qu'une liste explicite d'architectures testées ; toute architecture non reconnue est rejetée, jamais chargée « au mieux ».

### 6.3 Manifeste signé

Identité (modèle, révision source, licence, conditions d'usage) ; architecture (couches, hidden\_size, têtes, têtes KV, head\_dim, vocabulaire, contexte, état SSM ou experts) ; tenseurs (nom, forme, dtype, quantification, plage) ; partitions (plage, dépendances, taille, racine Merkle, tenseurs de frontière) ; tokenizer et gabarit de chat avec empreintes ; runtime (adaptateurs, versions, backend, classe numérique) ; compression d'activations (canaux aberrants) ; mémoire (poids, KV par token, état SSM, buffers, marge) ; confiance (éditeur, signature Ed25519, expiration, révocation).

Le tokenizer et le gabarit sont des entrées non fiables. Le manifeste v1 identifie un gabarit déclaratif précompilé et signé. Le chargement refuse les gabarits Jinja bruts et tout code de modèle distant. Un format de gabarit supplémentaire nécessiterait un contrat versionné, un moteur isolé et un jeu de messages de référence. Vérifier les empreintes des fichiers et celles des identifiants de référence avant d’admettre le tokenizer.

### 6.4 Intégrité, cache et retrait

Vérification de chaque chunk avant écriture et avant exécution ; reprise après interruption ; téléchargement multi-sources avec priorité aux shards rares ; cache LRU pondéré par la rareté, quota et épinglage ; jamais de chargement d'un modèle incomplet ou non vérifié ; déduplication seulement si identité binaire et sémantique strictes.

**Retrait :** un manifeste révoqué (licence retirée, modèle vulnérable ou piégé) arrête les nouvelles sessions, déclenche la purge des shards sous un délai configurable et prévient les pairs ; le journal de transparence conserve la trace.

### 6.5 Time-to-ready et placement collant

Le temps de mise en service est un coût de première importance :

- 10 Go à 100 Mbit/s utile ≈ 13 minutes ; 40 Go ≈ 53 minutes ; 10 Go sur LAN à 1 Gbit/s ≈ 1,5 minute.
- Chargement du disque vers la VRAM : ≈ 4 s pour 10 Go sur NVMe, ≈ 20 s sur SSD SATA, plus d'une minute sur disque mécanique.

Exigences :

1. L'orchestrateur DOIT estimer `T_ready` pour chaque candidat avant de lui attribuer une partition.
2. Le coût de placement inclut `w_ready × T_ready` (§8.2) : le **placement collant** préfère les nœuds possédant déjà la partition.
3. **Préchargement :** les partitions des modèles épinglés par l'administrateur sont préchargées hors des périodes d'usage, dans le quota de débit de l'utilisateur.
4. États d'un nœud par partition : ABSENT, EN\_CACHE (disque, vérifié), CHARGÉ (VRAM), ACTIF (dans une session), visibles dans l'interface.
5. Sur LAN, le seeding depuis un pair local est tenté avant toute source distante.
6. L'estimation d'attente est affichée au client, qui peut annuler.

### 6.6 Schéma normatif

Le [schéma JSON du manifeste](../schemas/manifest.schema.json) et les contrôles de signature, de validité et de cohérence du validateur sont complémentaires. L’annexe A renvoie à un exemple signé du dépôt et aux résultats attendus.

## 7. Réseau P2P et protocole de transport

### 7.1 Échelle de connectivité

1. **IPv6 direct** lorsque les deux pairs en disposent.
2. **QUIC direct IPv4** avec ouverture automatique de port (UPnP-IGD, NAT-PMP ou PCP) si l'utilisateur l'autorise.
3. **Hole punching** (DCUtR).
4. **Relais** Circuit Relay v2, chiffré de bout en bout et limité en durée et en volume.
5. **Exclusion** du rôle interactif si le relais ne tient pas le débit et le RTT requis.

Beaucoup d'accès résidentiels et mobiles sont derrière un NAT d'opérateur (CGNAT) où le hole punching n'est pas garanti : l'IPv6 et un relais auto-hébergé sont les recours. Pour un réseau privé, un **overlay chiffré maillé** géré par l'administrateur (de type WireGuard) PEUT remplacer cette échelle. La DHT ne sert qu'à découvrir pairs et fournisseurs, avec des nœuds bootstrap stables. Le statut « relayé » est visible dans l'interface et pénalisé dans le coût de placement.

### 7.2 QUIC : réglages

L'implémentation (par exemple Quinn) et sa version sont épinglées ; seuls les paramètres documentés de cette version sont utilisés : timeout d'inactivité, keep-alive, fenêtres de réception, nombre de streams, contrôle de congestion.

- Le keep-alive reste inférieur au timeout d'inactivité négocié des deux pairs ; une seule extrémité l'active en général.
- Les fenêtres de stream et de connexion sont dimensionnées à partir du produit débit × RTT, puis bornées par un budget mémoire par pair.
- Le heartbeat applicatif (état de santé, capacités) est distinct du keep-alive QUIC.
- Aucun paramètre interne non documenté n'est utilisé ; un changement de version de bibliothèque exige un test de non-régression réseau.

### 7.3 Flux et priorités

| Classe | Exemples | Priorité |
| --- | --- | --- |
| Urgent | CANCEL, erreurs de session, contrôle de flux | Très haute, jamais bloquée derrière un transfert |
| Decode | Activations du token en cours | Haute |
| Prefill | Chunks de prompt | Moyenne, cède au Decode |
| Stockage | Téléchargement et seeding de poids | Basse, suspendable |

La priorité est appliquée par l'ordonnanceur d'émission : ouvrir plusieurs streams QUIC ne suffit pas. Les messages Decode (≈ 16 Kio) ne sont ni regroupés ni retardés par l'application ; l'effet du délai d'acquittement et de la fenêtre initiale de congestion sur ces petits échanges est mesuré (expérience E3, §17.2).

### 7.4 Pacing anti-bufferbloat

Plafond initial de 80 % du débit montant utile (configurable, 70 à 85 %), ajusté par la Working Latency avec hystérésis. Valeur de départ : réduire d'abord le stockage puis le Prefill si la latence sous charge dépasse la baseline de plus de 25 ms ou de 50 % (seuils à calibrer). Mode manuel pour les réseaux maîtrisés. Aucune augmentation du débit sur la foi d'un test ponctuel.

### 7.5 Trame binaire et garde-fous

- En-tête versionné : type, session, identifiant d'opération, séquence, index de token ou chunk, phase, dtype, rang et dimensions, compression, taille utile, flags.
- La taille annoncée est vérifiée avant toute allocation : plafonds global, par session et par type de message.
- Dimensions, rangs, produits, offsets, alignements et tailles calculées utilisent des opérations avec détection de débordement.
- Dtype, architecture, classe numérique et compression figurent dans la négociation ; toute valeur inconnue est rejetée.
- Contrôle de flux par fenêtre de crédits par saut ; le producteur s'arrête lorsque le consommateur applique une backpressure.
- La déduplication porte sur les opérations récentes d’un même lien. Sa fenêtre bornée peut expirer. Un changement de lien exige le contrôle de tentative et d’index du client (§2.6).
- Le CRC32, s'il est conservé, détecte une corruption accidentelle ; il ne remplace ni l'authentification ni l'intégrité cryptographique du canal.
- Une erreur de parseur ne laisse jamais le worker partiellement alloué ni ne réutilise un buffer non validé.

### 7.6 Handshake, négociation et erreurs

HELLO négocie le lien (version, capacités, classe numérique, manifeste, dtype et crédits). Après autorisation de la route, SESSION_OPEN demande l’admission de la session sur ce lien. SESSION_ACK confirme son acceptation par la chaîne aval. ACK et CREDIT servent respectivement à l’acquittement et au contrôle de flux. Les champs et limites sont précisés dans la [spécification filaire v1](protocole.md).

Le client PEUT enchaîner SESSION_OPEN et le premier Prefill avant le retour de SESSION_ACK, dans les crédits négociés, sur une route dont tous les destinataires sont déjà autorisés. Chaque étage réserve son KV avant calcul. Le premier token reste en attente de l’acceptation de toute la chaîne. Un refus ou un délai dépassé déclenche l’abandon et la libération des ressources (§20.2). Cette anticipation est applicative et suppose un canal déjà établi.

| Code | Signification | Fatal |
| --- | --- | --- |
| `E_VERSION` | Version de protocole incompatible | Oui |
| `E_MANIFEST_MISMATCH` | Empreinte de manifeste, tokenizer ou configuration différente | Oui |
| `E_NUMERIC_CLASS` | Classes numériques incompatibles | Oui |
| `E_UNTRUSTED` | Identité ou certificat refusé | Oui |
| `E_NO_CAPACITY` | Mémoire, KV ou concurrence insuffisante | Non, nouvelle sélection |
| `E_BACKPRESSURE` | File saturée, fenêtre de crédits épuisée | Non |
| `E_CANCELLED` | Annulation par le client ou l'hôte | Non |
| `E_INTERNAL` | Défaillance interne du moteur | Oui |
| `E_MALFORMED` | Message, tenseur ou manifeste mal formé | Oui |
| `E_LIMIT` | Taille, dimension ou autre valeur hors plafond | Oui |
| `E_UNSUPPORTED` | Option ou paramètre non pris en charge | Oui |
| `E_INVALID_STATE` | Transition de session interdite | Oui |
| `E_PEER_LOST` | Saut perdu ou délai expiré | Non, nouvelle sélection |

Le caractère fatal s’applique à l’opération ou à la tentative concernée. Un échec HELLO ferme le lien incompatible. Un refus de capacité à l’ouverture peut laisser le lien réutilisable après restitution des crédits et traitement des trames en vol. La perte d’un pair peut clore la tentative en FAILED et laisser au client une reprise possible (§11.3).

### 7.7 Mesures réseau

RTT sur flux réels (p50, p95), débit utile par sondes courtes et mesures passives, Working Latency, asymétrie par sens sous charge. Les mesures annoncées par un pair sont recoupées avec celles de ses voisins pour détecter les annonces mensongères.

## 8. Orchestration, placement et formation des swarms

### 8.1 Admission d'un nœud

Un nœud n'est admis qu'après validation de son identité, de son statut de confiance, de sa classe numérique démontrée (§5.7), de ses ressources réelles et de son chemin réseau. Le scheduler s'appuie sur les mesures et les réservations, pas sur les annonces.

### 8.2 Placement des partitions

Les contraintes éliminatoires précèdent le scoring : identité et confiance valides, manifeste identique, classe numérique compatible, mémoire suffisante, température et puissance dans les limites, chemin réseau autorisé, time-to-ready acceptable.

Fonction de coût indicative :

`J = w_lat·ITL_p95 + w_queue·T_queue + w_net·T_transfer + w_risk·P_failure + w_thermal·P_thermal + w_mig·T_migration + w_ready·T_ready`

Les poids sont versionnés par mode d'usage et affichés dans les traces de décision.

- **Mode latence :** minimiser la somme des temps de calcul et de transfert du chemin complet ; choisir le plus petit nombre d'étages possible, en remplissant d'abord les nœuds les plus rapides jusqu'à leur limite de VRAM.
- **Mode débit :** minimiser le temps de service maximal des étages, soit `max_i (L_i / s_i)`, donc `L_i` proportionnel à la vitesse soutenue `s_i`, borné par la VRAM (poids, KV, activations, workspace, fragmentation, marge).
- **Tête de sortie.** Imputer ses poids et son calcul à l’appareil qui l’exécute, y compris au client en option D (§3.5). Valider le plan complet couche par couche avec le budget local du §10.1 avant d’en comparer le coût.
- **`T_ready` :** les partitions déjà chargées ou en cache sont privilégiées lorsque le gain de latence ne compense pas le téléchargement et le chargement d'une nouvelle partition.
- **Hystérésis :** pas de migration pour un gain prédit inférieur à 15 % ou non amorti sur la durée attendue de la session.
- Jusqu'à environ 10 nœuds, programmation dynamique ou ILP ; au-delà, heuristique et recherche locale. Toute décision est évaluée par un benchmark de chemin complet.

### 8.3 Objectifs par mode

| Mode | Objectif | Contrainte |
| --- | --- | --- |
| Interactif | Minimiser TTFT et ITL p95 | Mémoire par session, latence maximale tolérable |
| Batch | Maximiser les tokens/s agrégés | Équité, budget de latence par tâche |
| Confidentiel | Minimiser l'exposition | Nœuds autorisés, frontière locale selon profil |
| Résilience | Minimiser le risque de perte de session | Réplicas bornés en mémoire et en énergie |

### 8.4 Rééquilibrage

Entre deux requêtes ou à un point de synchronisation défini ; hystérésis (gain prévu > 15 % et transfert amorti) ; migration en cours de token hors MVP.

### 8.5 Démarrage à froid

Réseaux privés par invitation, nœuds bootstrap maintenus par l'administrateur, petits modèles d'abord, capacité réelle affichée par modèle, rejet explicite si la capacité est insuffisante.

### 8.6 Routage multi-chaînes et équilibrage de charge

- Chaque partition PEUT avoir plusieurs réplicas. Pour chaque session, le client choisit la chaîne de coût minimal (plus court chemin dans le graphe des réplicas disponibles : temps de calcul estimé avec file d'attente, plus coût de lien).
- Équilibrage par « deux choix aléatoires » sur la charge annoncée, pour éviter les ruées sur le nœud le plus rapide.
- La route reste **collante** pendant la session (préservation du KV) sauf dégradation, avec un budget de re-routage borné.

### 8.7 Machine à états de session

| État | Transitions | Actions |
| --- | --- | --- |
| CREATED | → ADMITTING | Contrôle des droits et du profil de confidentialité |
| ADMITTING | → LOADING, → REJECTED | Placement, réservations locales sous bail et annulation des réservations partielles (§20.2) |
| LOADING | → READY, → REJECTED | Téléchargement, chargement, vérification des classes |
| READY | → PREFILL | Connexions établies, fenêtres de crédits ouvertes |
| PREFILL | → DECODE, → RECOVERING, → DRAINING | Chunks, pacing |
| DECODE | → DECODE, → DEGRADED, → RECOVERING, → DRAINING, → RETAINED | Tokens, reçus |
| RETAINED | → PREFILL (tour suivant), → DRAINING | KV retenu entre deux tours jusqu'au TTL (§8.9) |
| DEGRADED | → DECODE, → RECOVERING | Hedged request, relais, ralentissement |
| RECOVERING | → PREFILL (recalcul), → DECODE (journal, réplica ou snapshot), → FAILED | Reconstruction du pipeline |
| DRAINING | → CLOSED | Libération et effacement du KV, émission des reçus |

**Invariants.** Le client valide un propriétaire et un seul par index. Les transitions émettent uniquement l’état, l’identifiant technique, la durée et le code d’erreur. Chaque attente a un délai maximal. En cas d’annulation, de refus ou d’échec, libérer les ressources acquises. FAILED conserve le préfixe confirmé côté client. Le calcul anticipé du §7.6 ne rend pas la session admise avant le dernier ACK.

### 8.8 Contrats du plan de contrôle

Le [contrat OpenAPI du plan de contrôle](../schemas/control-plane.openapi.yaml) définit la création, la consultation et l’annulation de session, les annonces de capacités, les reçus, le catalogue et la santé du réseau. Les créations concernées portent une clé d’idempotence. Une même clé avec le même corps restitue le résultat initial, sa réutilisation avec un autre corps renvoie HTTP 409. Appliquer le périmètre d’identité de la clé, l’authentification mTLS et les limites de débit prévues par le service. La conformité statique du schéma et l’interopérabilité de deux services se vérifient séparément. L’API de chat adressée aux utilisateurs relève du §14.2.

### 8.9 Persistance de session entre deux tours

- Entre deux tours de chat, la session est **retenue** (KV et route collante) pendant un TTL configurable (défaut 10 minutes) si la mémoire le permet. Au-delà, le KV descend d'un palier (RAM, puis NVMe local, §10.3), puis est libéré.
- Le coût mémoire de rétention est affiché. Une nouvelle admission peut évincer les sessions retenues les plus anciennes avant de refuser.
- À la reprise : (a) KV en VRAM : le TTFT se limite au Prefill du nouveau message ; (b) KV en RAM ou sur NVMe : restauration si `T_restauration < T_recalcul` ; (c) sinon Prefill de l'historique via le prefix caching ou recalcul depuis les tokens conservés par le client.
- La route reste collante tant que les nœuds sont disponibles ; sinon recalcul. L'estimation du TTFT du tour suivant est affichée selon le palier.

## 9. Moteur d'inférence et exécution distribuée

### 9.1 EngineAdapter

| Opération | Contrat fonctionnel |
| --- | --- |
| `load_partition` | Charger une partition (manifeste, plage de couches, dtype, périphérique) |
| `forward` | Exécuter une étape (session, paquet de frontière, positions, phase Prefill / Decode / spéculative) |
| `cancel` | Annuler une étape en cours et libérer proprement le contexte GPU |
| `kv_reserve`, `kv_release` | Réserver et libérer l'état de session (la libération efface les pages, §10.3) |
| `kv_truncate` | Retirer l'état au-delà d'une position, indispensable au rejet de tokens spéculatifs |
| `kv_snapshot`, `kv_restore` | Sauvegarder et restaurer l'état si le moteur le permet |
| `output_head` | Produire token, top-k ou logits selon l'option de sortie, avec paramètres et compteur d'aléa |
| `self_test` | Exécuter le test à réponse connue (§5.7) |
| `telemetry_report` | Mémoire, charge, température, puissance, temps de calcul par partition |
| `capabilities` | Architectures, dtypes, quantifications, tailles de batch, classe numérique, dtype natif de frontière |
| `health` | État du moteur et du contexte GPU |
| `unload_partition` | Décharger proprement les poids |

### 9.2 Choix du moteur

Un moteur candidat DOIT prouver sur M1 les six capacités suivantes :

1. Charger une plage de tenseurs ou de couches sans charger obligatoirement le modèle complet.
2. Exécuter un forward sur un paquet de frontière et des positions fournis.
3. Retourner le paquet de frontière dans le dtype natif ou un dtype négocié.
4. Réserver, mettre à jour et tronquer le KV de la partition.
5. Exposer mémoire, erreurs, capacités et classe numérique.
6. Annuler une étape et libérer proprement le contexte GPU.

La [comparaison E9](e9-alternatives.md) identifie les révisions examinées et les conditions des mesures accessibles.

- **PyTorch avec code de modèle contrôlé.** Candidat de référence pour valider l’API de partition et le protocole. Épingler la version et tester les formes de Prefill et Decode ainsi que l’annulation.
- **llama.cpp RPC.** Témoin de performance sur un LAN de confiance isolé. Le projet réserve les communications de production à l’agent authentifié.
- **vLLM.** Candidat pour le serving GPU. La désagrégation Prefill / Decode relève de la Phase 6 et nécessite un benchmark de bout en bout.
- **Candle ou autre runtime Rust :** candidat seulement après preuve des six capacités et mesure comparative.

Le MVP retient un seul runtime après la Phase 0. Aucun code Python arbitraire issu d'un dépôt distant n'est exécuté : trust\_remote\_code est désactivé, les dépendances sont épinglées, les architectures non prises en charge sont rejetées.

### 9.3 Pipeline, micro-batching et Prefill sans blocage

- **Chunked Prefill :** taille de chunk c choisie pour que `c·d·b / B ≈ temps de calcul du chunk`. Tailles de départ à benchmarker : 128, 256, 512 tokens. La durée d'un noyau GPU reste bornée (TDR, §5.5).
- **Prefill sans blocage :** sur un étage partagé par plusieurs sessions, un chunk de Prefill ne doit pas retarder les Decode en cours au-delà du budget. Le temps d'un chunk est borné à une fraction de l'ITL cible (≤ 50 % par défaut) et le même forward embarque les tokens de Decode des autres sessions (batch mixte). La taille du chunk s'adapte à la charge Decode.
- **Micro-batching :** au moins k micro-batches en vol pour occuper les k étages.
- **Continuous batching avec plafond d'ITL :** une séquence n'est ajoutée à un batch que si l'ITL p95 prédit reste dans le budget des sessions interactives déjà admises.
- Double buffering, buffers préalloués, copies CPU / GPU limitées, CUDA Graphs seulement si formes et backend le permettent. Surcoût par saut ≤ 1 ms (§4.2).

### 9.4 Niveaux de copie réellement supportés

| Niveau | Portée | Exigence |
| --- | --- | --- |
| IPC local | Processus d'un même hôte | CUDA IPC ou mécanisme OS documenté, synchronisation explicite |
| RDMA / GPUDirect RDMA | Matériel, pilotes et topologie compatibles | Option avancée détectée à l'exécution |
| Réseau standard | LAN et WAN génériques | Buffers alignés ou épinglés ; ne pas appeler cela zéro-copie |

### 9.5 Frontière de sortie : tête de sortie et échantillonnage

Le tableau chiffré des quatre options (trafic, durée, calcul) figure au §3.5.

- **A — échantillonnage sur le dernier nœud :** le dernier nœud applique les paramètres et le compteur d'aléa transmis par le client et renvoie le token. Il voit les logits et choisit le token : il doit être approuvé.
- **B — top-k approximatif :** le dernier nœud renvoie k candidats et leurs logits ; le client échantillonne parmi eux. La troncature change en général la distribution : ce n'est pas un échantillonnage exact. En revanche, B est **exact pour le décodage glouton** (le meilleur candidat appartient au top-k, pénalités éventuelles appliquées avant la sélection) et les log-probabilités des candidats sont exactes si le nœud renvoie aussi la constante de normalisation sur le vocabulaire complet.
- **C — logits complets :** le client échantillonne exactement ; le coût réseau est élevé hors LAN.
- **D — tête locale :** le dernier nœud renvoie l'état caché final ; le client exécute normalisation, tête et échantillonnage. Le dernier nœud voit encore un état caché potentiellement révélateur : D ne garantit pas la confidentialité.

Règles obligatoires : le plan de session indique l'option retenue, son niveau de confiance, son coût réseau et son coût de calcul ; l'option B est présentée comme « top-k approximatif » ; si l'exactitude de la distribution est requise, on utilise A (nœud approuvé), C ou D ; le client conserve la graine et l'état de génération, et le mode distant implique une confiance dans l'exécution du sampler par le nœud choisi.

### 9.6 Aléa et paramètres d'échantillonnage

**Générateur à compteur.** Le profil de référence utilise Philox4x32-10 avec dérivation de clé et compteurs définis par les vecteurs du dépôt. Le même quadruplet (graine, session logique, index du token, indice de tirage) restitue le même tirage. Le token tiré dépend également des logits et de l’état du sampler. Rejouer un index conserve la même session logique. L’idempotence de publication est vérifiée séparément (§11.3).

| Paramètre | A | B | C et D |
| --- | --- | --- | --- |
| temperature, top-p, top-k, min-p | Exact (au nœud) | Approximatif (parmi les k candidats) | Exact (client) |
| Pénalités de répétition, présence, fréquence | Exact : état de pénalité tenu par le dernier nœud | Appliquées avant la sélection des k candidats, sinon approximatives | Exact (client) |
| logit\_bias | Envoyé à l'ouverture, appliqué au nœud | Idem | Client |
| Sorties structurées, grammaires | Masque de tokens autorisés (≈ 16 Kio) envoyé par le client à chaque pas, transporté avec l'activation | Idem, appliqué avant la sélection | Client |
| logprobs | Non disponibles, ou top-k sur demande | Exacts pour les candidats avec la constante de normalisation | Exacts |
| Séquences d'arrêt | Client | Client | Client |
| Graine, reproductibilité | Générateur à compteur | Idem | Idem |

Tout paramètre non supporté par l'option du plan est refusé explicitement (§14.2) ou entraîne un changement d'option avec l'accord du client.

### 9.7 Déterminisme et équivalence de coupure

- **Test de coupure E2.** Comparer tous les logits des positions annoncées entre le monolithe et la coupure avec les mêmes poids, tokens, état initial, dtype natif, politique de batch, formes et noyaux déterministes. Inclure Prefill puis Decode à entrées imposées. E2 réussit si les sorties sont identiques bit à bit. Toute divergence fait échouer le scénario. Consigner la première position concernée, corriger la cause et rejouer le test avant de qualifier la configuration.
- **Entre classes différentes.** Calibrer puis tester la compatibilité séparément (§16.3). Le HELLO filaire v1 exige l’égalité de la classe négociée. Une mesure de tolérance seule ne permet pas de relier deux identifiants de classe différents en v1.
- Un chemin déterministe n'est déclaré que s'il est testé bit à bit. Sur un chemin non déterministe, une reprise produit une continuation valide mais pas nécessairement identique ; les tokens déjà confirmés ne changent jamais.
- Certains noyaux dépendent de la taille du batch : la classe numérique inclut la politique de batch, et les audits (§12.5) rejouent avec la même configuration ou une tolérance.

### 9.8 Compression des activations

- Le dtype de frontière est le dtype natif du moteur ; tout cast est une dégradation déclarée et validée.
- **Prefill :** quantification INT8 par token ou par groupe avec échelle, FP8 si le matériel le permet.
- **Valeurs aberrantes :** les états cachés des LLM contiennent quelques canaux de très grande amplitude ; une quantification naïve dégrade la qualité de façon silencieuse. Règle : quantification mixte, canaux aberrants conservés en FP16 et reste en INT8 avec échelle par token. La liste des canaux, calibrée hors ligne par modèle, est publiée dans le manifeste.
- **Decode :** pas de compression (volume négligeable devant le coût).
- **Décision adaptative par lien :** compresser seulement si `t_quant + t_transfert_compressé + t_déquant < t_transfert_brut`. Valeur de départ expérimentale : pas de compression sous 64 Kio par message (à calibrer, expérience E6).
- **Validation :** écart de KL des logits et de perplexité par rapport au non-compressé sous un seuil fixé par profil ; compression désactivée si le seuil est dépassé.

### 9.9 Décodage spéculatif distribué

- Un modèle brouillon, ou une méthode sans modèle (prompt lookup, n-gram), propose γ tokens ; le modèle cible distribué les vérifie en un seul passage, `kv_truncate` retirant les tokens rejetés sur chaque étage.
- L'algorithme de vérification préserve la distribution cible (speculative sampling) ; une acceptation heuristique ne suffit pas. Tokenizer, vocabulaire, gabarit et positions sont compatibles entre brouillon et cible.
- **L'exactitude dépend de l'option de sortie :**

| Brouillon et échantillonnage | A | B | C | D |
| --- | --- | --- | --- | --- |
| Glouton (température 0), tout brouillon | Exact ; seuls les tokens du brouillon vont au dernier nœud | Exact | Exact ; (γ + 1) × 250 Kio de logits | Exact ; (γ + 1) × 16 Kio d'états |
| Échantillonnage, brouillon sans modèle (distribution ponctuelle) | Exact : acceptation avec probabilité p(x), sinon tirage dans p privé de x | Approximatif | Exact | Exact |
| Échantillonnage, brouillon avec modèle (distribution q complète) | Exact seulement si q est transmise au dernier nœud (≈ γ × 250 Kio) : non recommandé | Approximatif | Exact | Exact, recommandé (le client détient q et p) |

- Le contrôleur adapte γ à α mesuré, au RTT, au temps de brouillon et au temps de vérification. La spéculation est désactivée si S < 1,1 ou si le test statistique de distribution échoue.
- Le gain n'est pas fixé à ×2 ou ×3 dans ce cahier : il dépend du brouillon, de α, de γ, du calcul de vérification et du réseau.
- Première version en Phase 3 avec une méthode simple ; arbres de candidats en Phase 6.

## 10. Mémoire, KV Cache et contextes longs

### 10.1 Calcul de capacité

Pour chaque appareil, calculer `utile = max(0, VRAM_totale − max(1 Gio, ceil(10 % × VRAM_totale)))`. Appliquer aussi le quota local et retrancher les budgets déjà engagés. Éviter de déduire deux fois une réservation déjà comprise dans la capacité disponible. Pour la partition candidate, le sous-total couvre ses poids effectivement résidents, le KV ou l’état SSM réservé au contexte maximal et à la concurrence demandée, le pic des activations, les buffers moteur et la fragmentation. Ajouter au sous-total une marge d’au moins 10 %, arrondie à l’octet supérieur. Cette marge de charge et la réserve OS/affichage ont des assiettes distinctes.

Vérifier le pic de chargement, de Prefill et de Decode, la RAM et la VRAM de chaque hôte. Imputer une même allocation physique partagée une seule fois sur l’appareil qui la porte. Compter chaque copie de la tête ou des embeddings matérialisée sur un autre appareil. Une économie par partage ou déchargement doit être démontrée pour la configuration de recette.

### 10.2 KV Cache Transformer

Pour un Transformer à attention globale et GQA : `KV_par_token = 2 × couches_attention × têtes_KV × dimension_tête × octets_par_valeur`.

Exemple (80 couches, 8 têtes KV, dimension 128, FP16) : 2 × 80 × 8 × 128 × 2 = 327 680 octets, soit **320 Kio par token**, ≈ 2,5 Gio à 8 192 tokens et **40 Gio à 131 072 tokens** pour le modèle complet, avant métadonnées, fragmentation et alignements. Pour un étage de 20 couches : 80 Kio par token.

Cette formule ne s'applique pas telle quelle à MLA, à l'attention locale, aux architectures hybrides ou SSM : le manifeste porte alors une estimation mesurée par token et par partition. La mémoire KV est répartie selon les couches hébergées et n'est jamais comptée deux fois.

### 10.3 Politiques KV

- **Paged KV** (blocs) pour limiter la fragmentation si le moteur le permet.
- **Quantification du KV** (Q8, Q4) seulement après validation de la qualité et de la performance.
- **Prefix caching isolé :** la clé de cache combine l'empreinte du manifeste, la classe numérique, le **domaine de confiance**, les tokens du préfixe et la position. Le partage entre utilisateurs est **interdit par défaut** : un succès de cache révèle par timing qu'un autre utilisateur a envoyé le même préfixe. Il n'est autorisé qu'au sein d'un même utilisateur ou pour des préfixes déclarés publics (par exemple le prompt système du réseau).
- **Paliers de KV :** VRAM, puis RAM, puis NVMe local pour les sessions retenues (§8.9). Règle : restaurer si `T_restauration < T_recalcul`. Exemple : le KV d'un étage de 20 couches pèse 80 Kio par token, soit ≈ 470 Mio pour 6 000 tokens ; sa restauration depuis un NVMe à ≈ 3 Go/s prend ≈ 0,2 s, contre quelques secondes de recalcul (§3.2).
- **Éviction sélective** (H2O, StreamingLLM) uniquement en mode dégradé explicite : elle peut altérer le rappel du modèle.
- **Budget de contexte :** le contexte maximal est réservé à l'admission ; au-delà, la session reçoit un refus propre « contexte plein » ou une proposition de résumé, jamais une erreur mémoire.
- **Effacement :** les pages KV et les buffers d'activation sont mis à zéro à la libération ou avant réutilisation par une autre session ou un autre utilisateur. Le coût est négligeable (≈ 5 ms pour 2,5 Gio à 500 Go/s) devant le risque de fuite entre sessions.

### 10.4 Snapshots et migration du KV

Le KV est une optimisation, pas la source de vérité : le client conserve les tokens et les paramètres. Un snapshot est optionnel, versionné et lié au modèle, au backend, au dtype, à la quantification et à la disposition des couches.

**Règle de décision :** transférer un snapshot seulement si `temps_transfert < temps_recalcul`. Pour 4 000 tokens, le KV du modèle complet pèse ≈ 1,3 Go ; à 20 Mbit/s, son transfert dure ≈ 9 minutes, bien plus qu'un recalcul. Le snapshot réseau est réservé au LAN ou aux liens à fort débit ; sur WAN, la voie par défaut est le journal d'activations (§10.5) ou le recalcul depuis les tokens.

### 10.5 Journal d'activations de frontière

Le journal conserve les entrées nécessaires pour reconstruire le KV d’un étage. Son intérêt dépend de la taille de ces entrées, de leur emplacement et du coût de rejeu sur le remplaçant.

- **Principe :** l'expéditeur de chaque frontière (le client pour la première, l'étage i pour la frontière i → i+1) conserve, par session, les paquets de frontière envoyés (index de token, tenseur). Ils suffisent à reconstruire le KV de l'étage suivant sans repasser par les étages amont. Pour la première frontière, les tokens du client (4 octets chacun) suffisent.
- **Coût mémoire.** Compter l’ensemble du paquet de frontière, les positions et l’indexation. Pour le tenseur principal seul en FP16 avec d = 8 192, compter 16 Kio par token, soit 128 Mio à 8 192 tokens. Dans l’exemple avec 80 Kio de KV par token pour l’étage, la charge de ce tenseur est cinq fois plus petite que celle du KV.
- **Journal miroir :** un nœud de secours reçoit une copie du flux de frontière, en réception seule, sans calcul. Le coût de bande passante est celui du flux nominal (16 Kio par token en Decode) ; en Prefill, le miroir double l'envoi, d'où une activation selon la criticité de la session.
- **Reprise.** Le remplaçant rejoue le journal ordonné de sa plage pour reconstruire son KV. Mesurer ce rejeu pour la longueur de contexte, le moteur, le dtype et le matériel retenus. Les autres étages peuvent conserver leur KV s’il correspond au préfixe confirmé. Le rapport sépare préparation, transfert éventuel, rejeu et première continuation (§3.2).
- **Sans miroir :** le voisin amont renvoie le journal : 62,5 Mio pour 4 000 tokens (≈ 26 s à 20 Mbit/s, ≈ 0,5 s à 1 Gbit/s), contre ≈ 312 Mio pour le snapshot KV du même étage (≈ 130 s à 20 Mbit/s).
- **Audits :** le journal est l'entrée des audits par rejeu d'un étage sur un nœud indépendant (§12.5).
- **Confidentialité :** le journal expose les mêmes informations que le flux nominal. Le nœud de secours appartient au même niveau de confiance que le nœud remplacé ; le journal est conservé en mémoire ou chiffré au repos, borné par un budget, et effacé à la fin de la session. Si le budget est dépassé, la reprise se fait par recalcul depuis les tokens.

## 11. Résilience, reprise de session et stragglers

### 11.1 États de santé distincts

| Mécanisme | Rôle | Valeur de départ |
| --- | --- | --- |
| Heartbeat applicatif | État de l'agent, capacité à recevoir du travail, télémétrie | 1 à 3 s en session active |
| Keep-alive QUIC | Éviter l'expiration d'une connexion inactive | Environ 15 s, sous l'idle timeout négocié |
| Suspicion | Marquer un nœud indisponible | Détecteur à accumulation (de type phi-accrual) fondé sur la latence observée, pas sur un paquet perdu |
| Deadline de tâche | Détecter un calcul bloqué | Par étape et par phase, d'après la distribution historique |

### 11.2 Stragglers et hedged requests

Dupliquer une étape n'a de sens que si le réplica produit la même sortie : mêmes poids, même classe numérique et **KV cohérent à la position courante**. La cohérence a un coût :

- **Réplica miroir :** il exécute chaque token en parallèle (double calcul et double KV sur cet étage) ; seul il permet une bascule sub-seconde.
- **Réplica à journal.** Il doit disposer des entrées jusqu’à la position de reprise puis reconstruire son KV (§10.5). Sa bascule utilise les mesures du §3.2.

**Duplication en Decode.** Autoriser uniquement un réplica miroir, avec seuil dérivé de la latence p95 et budget de duplication plafonné (environ 5 à 10 % du travail, à calibrer). Parmi les réponses admissibles pour la tentative courante, le client en confirme au plus une par index et ignore les suivantes. L’égalité des sorties exige aussi l’équivalence numérique du chemin (§9.7).

### 11.3 Reprise après panne

Après la perte d’un étage, arrêter l’ancienne tentative, conserver le préfixe confirmé, vérifier droits, manifeste, classe et budget du remplaçant, puis reconstruire une route. Pour un prompt de P tokens et G tokens générés déjà confirmés (indices 0 à G−1), le prochain index de sortie est G. Dans le Decode causal standard sans anticipation, juste après la confirmation du dernier token et pour G ≥ 1, le KV contient P + G − 1 positions. Réinjecter le dernier token confirmé à la position P + G − 1 pour calculer la sortie G. Pour G = 0, utiliser la sortie du Prefill ou le rejouer. Aligner ou tronquer le KV de chaque étage sur ce préfixe, y compris si un calcul avait pris de l’avance.

Stratégies, de la plus rapide à la plus lente :

1. **Bascule vers un réplica miroir :** quelques centaines de millisecondes.
2. **Nœud de secours avec journal.** Transférer les entrées manquantes et mesurer le rejeu de l’étage (§10.5).
3. **Réplica avec snapshot compatible :** réservé au LAN ou aux liens à fort débit.
4. **Nouveau pipeline avec recalcul complet** depuis les tokens du client.

Le client choisit la stratégie d’après les durées mesurées. Après une coupure au milieu d’un flux, annoncer le dernier index confirmé et l’état de la tentative. Si la livraison au consommateur est ambiguë, le client doit pouvoir rapprocher cet index de son historique avant toute continuation. Fermer ou isoler les anciens liens afin qu’une réponse tardive ne soit jamais acceptée sur la nouvelle tentative. Recette avec G confirmations, une panne, un résultat tardif, puis vérification du préfixe et de la première sortie d’index G.

### 11.4 Disponibilité, churn et réplication

La disponibilité utile est la probabilité qu'un nœud reste exploitable pendant la durée demandée, pas un pourcentage d'uptime moyen.

- `a_i(T)` : probabilité de survie du nœud i pendant une session de durée T, estimée sur l'historique (présences, départs planifiés, déconnexions, throttling) ; valeur prudente pour un nœud nouveau.
- Sans réplica et sous hypothèse d'indépendance : `P = Π a_i(T)`. Quatre étages à 0,98 donnent ≈ 0,922.
- Avec R réplicas indépendants par étage : `P_étage = 1 − (1 − a)^R`. Pour a = 0,98 et R = 2 : P\_étage ≈ 0,9996 ; quatre étages ≈ 0,998.
- Ces valeurs sont des bornes illustratives. Les réplicas évitent la même alimentation, le même foyer, le même routeur, le même FAI et, si possible, la même zone géographique (anti-affinité).
- Le scheduler choisit le plus petit nombre de réplicas atteignant l'objectif de continuité sans dépasser les budgets mémoire, réseau et énergie. Réplicas miroirs pour les étages critiques, réplicas à journal ou en cache disque pour les autres.

### 11.5 Départ planifié

Un nœud qui part annonce son retrait, termine ses sessions ou les transfère à un réplica, puis quitte. Un préavis minimal configurable est exigé en contrepartie de crédits (§13).

## 12. Sécurité, confiance et confidentialité

### 12.1 Modèle de menace

Tout pair, relais, manifeste, modèle, activation ou mesure annoncée peut être malveillant.

| Adversaire | Cible | Scénario | Contre-mesure | Test de recette |
| --- | --- | --- | --- | --- |
| Nœud curieux | Prompts et réponses | Inversion des activations reçues | Niveaux de confiance, frontière locale, tête de sortie chez le client | Rapport d'inversion (§12.4) |
| Nœud malveillant | Intégrité des réponses, crédits | Falsifier des activations, simuler du travail | Canaris, audits, redondance, réputation, engagements de sortie | Injection de fautes (§16.2) |
| Pairs Sybil ou éclipse | Réseau | Multiplier les identités, isoler une victime | Certificats de réseau, invitation, diversité de la table de routage | Simulation Sybil |
| Client malveillant | Ressources des hôtes | Requêtes abusives, contextes géants, déni de service | Authentification, quotas, plafonds de contexte, limitation de débit | Charge hostile |
| Éditeur ou manifeste compromis | Poids, tokenizer, gabarit | Modèle piégé, gabarit exécutant du code | Signatures, journal de transparence, révocation, formats sans code, gabarits sandboxés | Manifeste falsifié, gabarit hostile |
| Attaquant réseau | Canal | Rejeu, interception, relais curieux | QUIC authentifié, 0-RTT désactivé, chiffrement de bout en bout | Rejeu et trames malformées |
| Observateur de trafic | Longueur du prompt, nombre de tokens, cadence | Mesures sous chiffrement | Padding par paliers pour les profils confidentiels (§12.4) | Test de corrélation longueur / trafic |
| Autre utilisateur du même swarm | Préfixes et KV d'autrui | Timing du prefix cache, pages KV non effacées | Clé de cache par domaine, effacement des pages (§10.3) | Test de fuite inter-sessions |
| Coordinateur compromis | Placement, crédits | Routes biaisées, crédits falsifiés | Routage piloté par le client, reçus signés, journal vérifiable | Coordinateur hostile simulé |
| Logiciel hôte compromis ou évasion | Machine du contributeur | Sortie du worker, canaux auxiliaires | Isolation (§12.3), mises à jour signées | Tests d'isolation |

### 12.2 Identité, adhésion et chiffrement

- **Identité de pair :** paire de clés Ed25519 générée localement.
- **Réseau privé :** une **autorité de certification du réseau** (clé de l'administrateur, idéalement conservée hors ligne) émet des **certificats courts** (7 à 30 jours, renouvelés automatiquement) liant la clé du pair, son rôle (membre, contributeur, administrateur) et son réseau. L'adhésion se fait par **jeton d'invitation** à usage unique et à durée limitée, échangé hors bande (lien ou QR code).
- **Révocation :** liste de révocation signée, distribuée par le coordinateur et par gossip ; la durée courte des certificats borne la fenêtre d'exposition.
- **Réseau public :** pas d'autorité centrale unique ; coût d'identité et réputation (§12.5).
- **Canaux :** mTLS pour le plan de contrôle, QUIC authentifié pour les données, TCP avec Noise en repli, sans double chiffrement injustifié. Les relais ne déchiffrent rien.
- **Séparation des clés :** identité, session (éphémère), signature de manifeste (éditeur) et signature de reçu, avec rotation et expiration.
- **Horloge :** tolérance de dérive de ± 5 minutes pour les certificats ; les reçus combinent compteur monotone et horodatage.

### 12.3 Isolation

- Worker sans accès réseau direct, système de fichiers limité au cache, quotas CPU / mémoire / handles / threads / temps GPU.
- seccomp et Landlock (Linux), AppContainer ou jeton restreint (Windows).
- Le worker valide tout tenseur reçu (forme, dtype, bornes) et rejette NaN et Inf en entrée.
- Mises à jour signées avec protection contre le retour en arrière, SBOM, analyse de vulnérabilités, fuzzing des parseurs (GGUF, Safetensors, Protobuf, trames, gabarits).
- Effacement des pages KV et des buffers à la libération (§10.3).
- **Risque résiduel documenté :** un bac à sable logiciel n'isole pas complètement les pilotes GPU ni les canaux auxiliaires matériels.

### 12.4 Niveaux de confidentialité et mesure de la fuite

| Mode | Nœuds autorisés | Information affichée |
| --- | --- | --- |
| Public | Pairs inconnus, même réputés | Prompts, activations ou états intermédiaires peuvent être inférés ; aucune donnée confidentielle |
| Privé | Membres d'un groupe contrôlé | Exposition limitée au groupe ; confiance envers administrateurs et participants |
| Confiance renforcée | Pairs explicitement approuvés | Empreintes de clés, identité et périmètre de confiance visibles |
| Local | Machine de l’utilisateur, y compris processus reliés en loopback | Aucune donnée d’inférence ne quitte l’hôte |

Le profil demandé couvre tous les destinataires de tokens, d’activations et d’états dérivés, y compris embedding, tête, cache partagé, nœud de secours et nœud d’audit. Avant le premier envoi de contenu et à chaque changement de route, vérifier l’identité autorisée et sa validité. En cas d’échec, attendre, refuser ou recueillir un consentement distinct. La recette vérifie une identité révoquée et un remplacement par un pair hors profil avant tout transfert.

**Évaluation empirique :** avant de qualifier un profil, le projet publie un rapport sur plusieurs attaques de reconstruction ou d'inversion et plusieurs profondeurs de couches : exact-match de tokens, reconstruction partielle, similarité sémantique, récupération d'attributs. Le rapport décrit le modèle attaquant, ses données auxiliaires, son budget de calcul et les limites de l'expérience. Aucun seuil universel ne constitue une garantie ; le nombre de couches gardées en local est choisi par politique de risque et présenté comme une réduction empirique de l'exposition. Les données sensibles restent en local ou sur des nœuds explicitement approuvés.

**Canaux auxiliaires :** la longueur du prompt (nombre de chunks de Prefill), le nombre de tokens générés et leur cadence sont observables par tout nœud, même sous chiffrement. Les profils confidentiels PEUVENT activer un **padding par paliers** (longueur du prompt arrondie au multiple de chunk supérieur, au coût d'au plus c − 1 tokens de calcul). Ce risque est documenté à l'utilisateur.

### 12.5 Détection du calcul incorrect

**Modèle probabiliste :** si une fraction p des unités de travail est auditée de manière indépendante et qu'un nœud falsifie une fraction f de son travail, la probabilité de détection après N unités est `P = 1 − (1 − p·f)^N`.

- f = 100 % et p = 10 % : 50 unités donnent ≈ 99,5 %.
- f = 10 % et p = 10 % : ≈ 460 unités pour atteindre 99 %.

Ce modèle ignore la collusion, les audits prévisibles, les erreurs corrélées et la falsification ciblée : les audits sont aléatoires et imprévisibles depuis le nœud audité.

**Politique :**

- 10 à 20 % d'audits pour un nouveau pair, baisse progressive jusqu'à un plancher défini par le risque et les coûts, hausse automatique après anomalie.
- Canaris synthétiques à résultat connu, recalculs sur un nœud indépendant, redondance ciblée, contrôles NaN / Inf et engagements signés de sortie. Mesurer si les pairs peuvent distinguer les canaris du trafic ordinaire avant d’appliquer le modèle probabiliste à ce mécanisme.
- **Audit par rejeu :** un étage est rejoué sur un nœud indépendant à partir du journal d'activations (§10.5) ; la comparaison utilise la tolérance de la classe (§16.3).
- Le KAT éprouve la classe déclarée sur les entrées testées (§5.7). Sa réussite est une condition d’admission et laisse nécessaires les contrôles en session.
- Un reçu ou une signature atteste une opération et un accord, pas la justesse du calcul. L'exclusion exige plusieurs signaux ou un audit reproductible ; une erreur numérique tolérée ne suffit pas à accuser un pair.

### 12.6 Chaîne d'approvisionnement des modèles

Liste de clés d'éditeurs intégrée avec rotation et révocation authentifiées ; manifeste signé et hash par chunk ; journal append-only de publication ; licence obligatoire ; aucun format contenant du code dans le chemin de chargement ; gabarits sandboxés (§6.3) ; retrait de modèle (§6.4) ; builds reproductibles et signés.

### 12.7 Données personnelles et RGPD

- Définir responsable de traitement et sous-traitant selon le service réellement opéré, finalités, bases légales, destinataires, hébergement, durées de conservation, transferts hors EEE.
- Exclure prompts, tokens et activations des logs, des traces et de la télémétrie, y compris en mode de diagnostic. Les jeux publics dédiés à la qualification ont leur propre stockage de banc.
- Droits d'accès, rectification, effacement, limitation, opposition, portabilité selon la base légale.
- Consentement distinct et explicite pour le partage de ressources, avec explication des données vues par les autres participants.
- Adresses IP des pairs : données personnelles exposées aux autres participants ; en informer l'utilisateur, les restreindre aux membres du réseau privé, utiliser un relais lorsque c'est pertinent.
- Analyse d'impact (AIPD) avant toute exploitation à grande échelle.

### 12.8 Licences et responsabilités

La licence de chaque modèle et composant (poids, tokenizer, gabarit, dépendances) est référencée et présentée avant téléchargement ou redistribution ; le catalogue ne publie que les modèles dont les conditions de partage ont été vérifiées. Une validation juridique (RGPD, règlement européen sur l'IA, services numériques, conditions d'utilisation) est requise avant toute bêta publique. Cette spécification ne constitue pas un avis juridique.

### 12.9 Abus et contenu

Authentifier les clients, appliquer les quotas et plafonds de contexte et définir les modalités de signalement. Le plan de session indique qui reçoit les identifiants d’entrée à l’embedding, les éventuels états de pénalité ou biais, les activations et le token échantillonné. Une tête locale conserve le tirage sur le client. Les pairs amont gardent accès aux données que leur rôle exige, et certains états permettent une inférence du contenu (§12.4).

## 13. Crédits, contribution et équité

*Les crédits sont hors du MVP ; ils arrivent en Phase 4. Avant leur activation, le projet publie une grille de conversion versionnée et testée.*

### 13.1 Comptabilité du travail validé

**Principe :** on récompense le **travail validé**, jamais le temps passé ni les ressources annoncées. Une rémunération au temps GPU mesuré favoriserait la lenteur, le throttling et l'occupation fictive : un GPU lent gagnerait plus pour le même travail.

- **Unité de travail :** `W = Σ (couches_exécutées × tokens_traités × coût_réf(modèle, dtype, phase))`, où `coût_réf` est le temps d'exécution d'une couche pour un token, mesuré **hors ligne sur un banc de référence** (millisecondes de référence), distinct pour le Prefill (calcul) et le Decode (mémoire) et pour chaque combinaison modèle / dtype / classe numérique. Un nœud lent ne gagne donc pas davantage pour le même travail ; un nœud rapide en réalise davantage par heure.
- **Ce qui est compté :** les travaux admis, terminés, mesurés et non contestés. Une étape dupliquée (hedged) ne rémunère que la première réponse valide ; une étape qui échoue à un audit ne rémunère rien.
- **Comptabilités séparées :** stockage et seeding (octets servis et vérifiés, coefficient de rareté plafonné), relais (octets relayés et durée de service vérifiés), secours (minutes de réservation prouvées, plafonnées, non cumulables avec du calcul simultané fictif).
- **Unité normalisée indicative :** `U = w_W·W + w_storage·GiB_servis + w_relay·GiB_relayés + w_reserve·minutes_secours`. Les coefficients sont calibrés sur un banc de référence, publiés avec une version et révisés sans réécriture rétroactive des reçus confirmés.
- Plafonds par session et par paire, période probatoire et quota minimal de démarrage. Les crédits ne sont ni monnaie ni droit financier au MVP.

### 13.2 Reçus signés bilatéraux

Contenu : identifiants des parties, opération, session, horodatage (monotone et date), quantité `W` ou `U`, empreinte d'état, métriques, **engagement de sortie** (§12.5) et signatures des deux parties. Synchronisation avec les coordinateurs, stockage local en mode dégradé.

### 13.3 Collusion et fraude

- Plafond de crédits par paire de nœuds et analyse de graphe (échanges en circuit fermé).
- Crédits en attente pendant une fenêtre de contestation (24 à 72 h, à calibrer) avant confirmation.
- Période probatoire et gain plafonné pour les identités nouvelles.
- Décroissance des crédits inactifs (demi-vie de plusieurs semaines) pour éviter l'accumulation spéculative.

### 13.4 Litiges

Le demandeur peut contester un reçu dans la fenêtre ; l'arbitrage s'appuie sur un recalcul d'audit (§12.5) ; la décision est journalisée et susceptible de recours.

### 13.5 Équité

File WFQ par utilisateur ou groupe, bonus de contribution plafonné, anti-starvation, priorité de la sécurité et de la compatibilité sur le score, aucun token financier ni transfert monétaire au MVP.

## 14. Client, interface et API

### 14.1 Écrans minimum

- **Tableau de bord :** nœuds, état du swarm, ressources consommées et contribuées.
- **Catalogue :** taille, quantification, contexte, licence, capacité disponible, estimation d'attente, `T_ready`.
- **Chat :** modèle, streaming, annulation, historique local, explication du plan (§2.2) avec option de sortie et niveau de confidentialité.
- **Session :** nœuds participants, étapes, mode dégradé, niveau de confidentialité, état de rétention (§8.9).
- **Réseau :** chemin direct ou relayé, RTT, débit utile, Working Latency.
- **Ressources :** quotas, température, consommation, mode jeu, pause immédiate.
- **Confidentialité :** niveau permanent, pairs approuvés.
- **Contribution :** crédits, reçus, contestation.

### 14.2 API locale

- Compatibilité avec les schémas de base de l'API OpenAI sur les routes réellement implémentées (chat completions, streaming SSE, modèles), documentée endpoint par endpoint.
- Écoute sur 127.0.0.1 par défaut, clé d'API locale, exposition sur d'autres interfaces seulement sur option explicite.
- **Les paramètres non supportés sont refusés explicitement**, jamais ignorés en silence. Le support de chaque paramètre dépend de l'option de sortie du plan (matrice du §9.6) : pénalités, logit\_bias, sorties structurées, logprobs et n > 1 sont annoncés comme supportés, approximatifs ou refusés selon l'option.
- La recette de Phase 1 appelle `GET /v1/models` et `POST /v1/chat/completions` avec une clé locale, sur le modèle servi par le pipeline LAN. Vérifier la réponse JSON, le flux SSE normal, l’erreur HTTP avant en-têtes, puis une erreur terminale identifiable sur un flux déjà ouvert. Une déconnexion annule le travail et libère le KV de la chaîne. Publier les capacités réellement exposées par route et mode. La présence d’un masque dans le protocole filaire ne suffit pas pour annoncer les grammaires HTTP.
- Des en-têtes d’état optionnels exposent au client autorisé le niveau de confidentialité, l’option de sortie et les nœuds utilisés.

### 14.3 Installation, mises à jour et exploitation

Installeur Windows signé et paquet Linux ; contrôle de la version minimale du pilote GPU ; mode headless (démon et CLI) pour les serveurs ; mises à jour signées avec canaux stable et bêta et retour en arrière ; compatibilité n−1 du protocole pendant les migrations ; diagnostic exportable sans contenu de conversation.

### 14.4 Accessibilité et langues

WCAG 2.2 niveau AA (clavier, focus, contrastes, annonces d'état pour le streaming, lecteurs d'écran), vérifiée par tests automatisés et manuels. Interface en français et en anglais.

## 15. Observabilité et exploitation

### 15.1 Métriques globales

Nœuds connectés et disponibles par rôle, chemins directs et relayés, swarms et sessions par état, VRAM et RAM déclarées, réservées et utilisées, débit utile par classe QoS, volumes de modèles distribués, crédits en attente, confirmés et contestés.

### 15.2 Métriques de session

- TTFT, ITL p50/p95, tokens/s, durée de Prefill, latence par frontière, temps de file, volume et dtype des activations.
- VRAM, RAM, taille du KV, pression mémoire, température, puissance, throttling.
- Hedged requests, migrations, reprises, tokens annulés.
- `T_ready`, `T_head`, surcoût par saut, temps de blocage du Decode par le Prefill.
- Taux d'acceptation α et gain S de la spéculation ; taux de compression et écart de KL ; taux de réussite du prefix cache par domaine de confiance.
- Taille du journal d'activations et durée des reprises ; résultats des tests à réponse connue ; taux d'audit et échecs.
- Énergie par token lorsque mesurable.

### 15.3 Traces et exportation

Traces OpenTelemetry avec un span par saut et par étape, métriques Prometheus, aucune charge utile de conversation dans les traces.

### 15.4 Données et vie privée

Logs, traces, reçus de diagnostic et métriques de production excluent prompts, tokens et activations. Tester cette règle sur les chemins normaux, les refus et les erreurs. Documenter rétention et contrôles d’accès des métadonnées techniques. L’historique de reprise et son éventuel export sont des données de l’utilisateur, gérées côté client.

### 15.5 Alertes

Nœud indisponible, mémoire saturée, température excessive, chute de débit, erreurs répétées, nœud suspect, échec de test à réponse connue, SLO dégradé (p95 au-dessus du budget), `T_ready` anormal.

## 16. Tests, benchmarks et critères d'acceptation

### 16.1 Environnement reproductible et statistiques

- Pour le profil 0, consigner le nombre de processus et de GPU physiques. Pour la recette LAN, identifier les deux machines, leurs GPU / CPU / VRAM, les liens empruntés et la mesure mono-hôte de M1 (§1.6).
- Simulateur WAN : RTT, jitter, pertes, asymétrie, bande passante, bufferbloat, NAT et CGNAT ; profils réseau publiés.
- Scripts, modèle, empreintes, manifeste, prompts, paramètres de génération, graine, versions de runtime et de pilote, température de départ : versionnés.
- Warm-up puis au moins 30 répétitions par scénario lorsque le coût le permet, davantage pour les distributions instables. Publier médiane, p95, IQR et intervalle de confiance.
- Comparer les modes sur des séries appariées lorsque possible (même machine, même prompt, ordre randomisé) avec bootstrap apparié ou Wilcoxon ; Mann–Whitney est réservé aux échantillons indépendants. Publier la taille d'effet ; une p-value seule ne suffit pas.
- Contrôler les facteurs confondants : throttling, fréquence GPU, cache froid ou chaud, contention réseau, charge de fond, taille de contexte, batch.
- **Régression :** déclarée si la médiane se dégrade de plus de 5 % et que l'intervalle de confiance de la différence exclut zéro, ou si le p95 franchit un SLO ; sinon alerte informative.
- La règle IQR / médiane < 5 % qualifie un banc contrôlé ; elle n'invalide pas un profil résidentiel intrinsèquement variable, pour lequel on publie une distribution et un intervalle plus large.
- Comparer M1 sur un puis deux hôtes à poids, précision, prompt, batch et génération identiques. Pour M2 qui dépasse chacun des hôtes, publier le temps distribué mesuré et la prédiction du §3.2 avec ses hypothèses. Une mesure sur une autre machine plus grande est un témoin additionnel identifié séparément.

### 16.2 Matrice de tests

Le rapport indique pour chaque ligne la phase, le matériel et le verdict (réussi, échoué ou non évalué avec motif). Les essais WAN, de compression, de journal et d’audit deviennent obligatoires lors de la qualification de la fonction associée. La recette minimale du LAN figure au §16.5.

| Domaine | Tests par périmètre | Résultat attendu |
| --- | --- | --- |
| Fonctionnel | Connexion de 2 pairs, chargement de partitions, Prefill, Decode, streaming, annulation | Réponse cohérente, aucun doublon de token, erreurs propagées |
| Équivalence de coupure | Monolithe et partitionnement sur la même classe déterministe (§9.7) | Tous les logits comparés identiques bit à bit |
| Ressources | VRAM saturée, RAM limitée, charge CPU/GPU externe, température au seuil, jeu plein écran | Admission réduite ou refusée sans déstabiliser l'hôte |
| Réseau | NAT différents, CGNAT, relais, coupure, perte, upload saturé, bufferbloat | Chemin mesuré, backpressure, pacer et repli propres |
| Performance | Mono-nœud, 2 nœuds LAN, n nœuds, WAN simulé, concurrence de 1 à k sessions | TTFT, ITL p50/p95, tokens/s, mémoire, volume transmis |
| Mise en service | Cache froid, tiède, chaud ; LAN et WAN | `T_ready` conforme à l'estimation affichée (± 25 %) |
| Résilience | Nœud tué, worker bloqué, straggler, coordinateur indisponible | Détection, reprise ou échec contrôlé, conversation conservée |
| Reprise par journal | Perte d'un étage à 4 000 tokens, avec et sans miroir | Durée conforme au modèle du §3.2, aucun doublon |
| Sécurité | Identité invalide, certificat révoqué, manifeste falsifié, trame malformée, accès fichier, rejeu, gabarit hostile | Rejet, isolement, journalisation |
| Isolation inter-sessions | Prefix cache entre deux utilisateurs, pages KV réutilisées | Aucune fuite mesurable ; pages effacées |
| Vérification | Nœud simulé falsifiant une fraction f du travail | Nombre d'unités avant détection conforme au modèle du §12.5 |
| Confidentialité | Attaques d'inversion à chaque profondeur de couche | Rapport publié, nombre de couches locales justifié |
| Qualité IA | Logits, perplexité, conversations, tokens spéculatifs, compression | Dégradation chiffrée et dans les seuils du profil |
| Conformité de protocole | Vecteurs normatifs (§16.4) | 100 % de réussite |

### 16.3 Qualité numérique et tolérances

La classe numérique décrit le moteur et sa version, le backend, le matériel et le pilote, les dtypes, la quantification, les noyaux et la politique de batch. Conserver les formes d’entrée et les paramètres du calcul dans le rapport.

- **Même classe et chemin déterministe.** E2 compare les sorties binaires (§9.7). Un verdict « dans la tolérance » ne qualifie pas ce chemin.
- **Classes différentes.** Exécuter M1 monolithique sur deux classes de GPU avec la même révision, le même tokenizer, le même dtype et des entrées identiques. Utiliser au moins 1 000 positions en teacher forcing, un corpus versionné avec cibles de perplexité et une répartition Prefill/Decode documentée. Fixer la référence A, puis publier l’accord top-1, la moyenne de KL(P_A ∥ P_B) sur le vocabulaire complet, le p99 et le maximum des écarts absolus entre logits alignés, ainsi que les deux perplexités et leur différence absolue.
- **Seuils de compatibilité.** Fixer la règle de calibration avant l’essai, puis figer les seuils avant l’évaluation du chemin candidat sur des entrées distinctes. Pour chaque métrique d’erreur, multiplier le plancher observé par le facteur annoncé (2 par défaut). Utiliser le désaccord top-1 : 99 % d’accord à la calibration donne 1 % de désaccord et un plafond de 2 % à la recette. Une erreur de référence nulle donne un plafond nul avec cette règle. Consigner séparément chaque verdict, l’échantillon et les versions.
- **KAT de partition.** Calibrer les sorties de la partition normative par tenseur, classe et dtype (notamment F32 et BF16). Les amplitudes des logits de M1 et des états intermédiaires du petit modèle sont différentes. Les tolérances provisoires ne qualifient aucune nouvelle paire de classes. Une modification de référence signée ou de vecteur suit le versionnement du §16.4.
- **Spéculation :** test statistique d'adéquation entre la distribution de sortie et celle du décodage normal, sur au moins 10 000 échantillons par contexte de test.
- **Compression :** écart de KL et de perplexité sous le seuil du profil (§9.8).
- L'égalité binaire n'est exigée que pour un chemin déterministe déclaré et testé.

### 16.4 Vecteurs de conformité

Les jeux normatifs publics couvrent les trames, manifestes, reçus, tokens et gabarits, tirages à compteur et tests à réponse connue par classe. Vérifier les octets ou valeurs attendus pour les cas valides et le code d’erreur précis pour les cas invalides. Associer le verdict à la version et au périmètre testés. Une évolution normative de vecteur exige une nouvelle version du contrat correspondant et des tests de migration. La version du cahier des charges est indépendante de ces contrats.

### 16.5 Critères de recette du MVP

Le profil 0 fournit une preuve d’équivalence locale (§9.7). Les critères 1 à 11 qualifient le **pipeline M1 sur LAN privé**. Le critère 12 qualifie en plus le **bénéfice mémoire de M2**. La recette complète exige les deux résultats.

1. Deux machines du même réseau privé s'authentifient et établissent un lien direct sur LAN.
2. M1 est chargé et partitionné sans mélange de révisions, de tokenizers ou de classes numériques ; les vecteurs de tokenisation sont conformes.
3. E2 réussit pour la configuration déterministe déclarée de M1 (§9.7). Tout chemin interclasse proposé en plus possède sa propre qualification selon le §16.3.
4. Les activations sont transmises avec contrôle de taille, forme, dtype, séquence, session et version avant allocation.
5. L’admission vérifie le budget du §10.1 pour chaque hôte. Un refus aval, un ACK absent ou un coordinateur arrêté pendant la préparation rend chaque réservation récupérable à échéance. Vérifier les crédits sur les liens restés ouverts et la réussite d’une nouvelle demande.
6. Les quotas CPU, RAM, VRAM applicable, réseau et température sont vérifiés par tests.
7. TTFT, ITL p50/p95, tokens/s, volume réseau, mémoire, `T_ready`, temps de file, `T_head` et surcoût par saut sont enregistrés.
8. La perte d’un pair conserve l’historique confirmé et produit une erreur contrôlée ou une reprise au prochain index. Vérifier l’absence de doublon et le rejet d’une réponse tardive (§11.3).
9. Les chunks et manifestes sont vérifiés avant chargement ; une signature, une empreinte ou un gabarit invalide est rejeté.
10. Le worker n'a ni accès réseau direct ni accès aux fichiers hôtes hors cache autorisé ; le moteur RPC expérimental n'est pas exposé ; le KV est effacé entre sessions.
11. L’API locale authentifiée expose les deux routes du §14.2 sur le pipeline M1 des deux machines, avec streaming, erreurs explicites et annulation. Vérifier la libération des ressources après déconnexion du consommateur.
12. M2 passe E10 sur un profil S, M ou L, à 4 096 tokens de contexte total. Documenter les budgets prouvant qu’aucun des hôtes ne suffit seul, la coupure effective, les pics par hôte et l’exécution correcte jusqu’à la fin du scénario. Publier précision, contexte, concurrence et politique d’offload identiques entre comparaison et démonstration.

La recette ne fixe pas de tokens/s universels : elle valide d'abord la correction, puis compare les performances mesurées à la référence.

## 17. Feuille de route et critères de passage

### 17.1 Phases

| Phase | Objectif et livrables | Critère de passage |
| --- | --- | --- |
| 0 — Faisabilité | M1, contrat EngineAdapter, manifeste, protocole, mesures E1/E2/E4, comparaison E9 et modèle de latence. Présélection de M2 par le §1.6 | Six capacités du §9.2 démontrées pour le moteur retenu, E2 réussi. Le profil 0 autorise le travail d’intégration LAN. Consigner les mesures encore à faire sur deux hôtes |
| 1 — Pipeline LAN | Deux machines authentifiées, worker isolé, qualification minimale, M1, réservation KV, intégrité, transport borné, annulation et API de chat minimale | M1 satisfait les critères 1 à 11 du §16.5. Mesurer E3 sur LAN et réviser la prédiction si l’écart dépasse 20 %. Valider ensuite E10 sur S/M/L pour prononcer la recette complète |
| 2 — P2P privé | libp2p / QUIC ou overlay WireGuard, invitations, NAT / relais, pacing et qualification des chemins | Deux NAT testés, chemin direct ou relayé identifié, latence sous charge mesurée et profil WAN documenté |
| 3 — Scheduler et optimisations | Placement avec `T_ready`, placement collant, chunked prefill sans blocage, micro-batch, compression du Prefill, prefix cache isolé, persistance de session, spéculation simple, option D | SLO du banc LAN et au moins un profil régional atteints ou révisés sur preuve |
| 4 — Résilience et crédits | Heartbeats, réplicas, journal d'activations, reprise, hedging limité, audits, reçus et contestations | Scénarios de panne validés ; budget de duplication respecté ; comptabilité antifraude testée |
| 5 — Client et sécurité | Tauri, API étendue, ergonomie du consentement, durcissement de la sandbox, mises à jour signées, rapport d’inversion et audit externe | Aucun défaut critique ouvert, recette de sécurité approuvée |
| 6 — Avancé | PD-disaggregation, MoE, SSM, KV avancé, spéculation en arbre, exécution de confiance | Benchmark, compatibilité, retour arrière et profil d'échec documentés par fonction |

Chaque phase produit code, tests, documentation de protocole, rapport de performance et registre de risques mis à jour.

### 17.2 Expériences de faisabilité et de qualification

La Phase 0 prépare E1 à E10. Chaque rapport précise le prérequis matériel et la portée du résultat, même si une expérience est exécutée plus tard. E5/E6 conditionnent les options de sortie ou de compression correspondantes, E7 la reprise par journal, E8 une affirmation de confidentialité et E10 la preuve mémoire. Un prérequis absent donne « non évalué ».

| ID | Question | Protocole | Critère de succès |
| --- | --- | --- | --- |
| E1 | Quel est l'ITL de référence mono-nœud de M1 ? | 30 exécutions, 3 longueurs de contexte, moteur de référence | Médiane, p95 et IQR publiés ; banc stable (IQR / médiane < 5 %) |
| E2 | La coupure change-t-elle le calcul ? | M1, monolithe contre 2 processus, même classe déterministe, Prefill et Decode à entrées imposées | Identité bit à bit de toutes les sorties comparées (§9.7) |
| E3 | Quel surcoût réseau et par saut, sur LAN puis sous simulateur ? | Pipeline à 2 nœuds ; RTT 0,4 / 10 / 30 / 60 ms ; pertes 0 et 0,5 % ; upload bridé à 20 et 100 Mbit/s | Modèle du §3.2 à ± 20 % sur l'ITL ; surcoût par saut ≤ 1 ms sur LAN |
| E4 | Quels volumes traversent la frontière ? | Inspecter dtype, forme et taille des tenseurs par position, compteurs du transport | Principal = `d × b` sans compression. Publier annexes, trames et octets réellement transmis séparément |
| E5 | Combien coûte la tête de sortie, option par option ? | Options A, B, C, D sur M1, tête sur GPU et sur CPU | Tableau du §3.5 confirmé ou corrigé ; option par défaut confirmée |
| E6 | La compression INT8 mixte est-elle acceptable ? | Prefill avec et sans canaux aberrants, KL et perplexité | Écart sous le seuil du profil ; gain de TTFT mesuré à 20 Mbit/s |
| E7 | Combien dure la reprise d’un étage par journal ? | Arrêt à 1 000 / 4 000 / 8 000 tokens, miroir présent ou absent, remplaçant chaud ou froid | Mesures à ± 25 % de la prédiction du §3.2, coûts séparés par scénario, aucun doublon |
| E8 | Quelle fuite par profondeur de couche ? | Attaques d'inversion de référence sur M1 | Courbe publiée ; politique de couches locales proposée |
| E9 | Que valent les alternatives existantes ? | llama.cpp RPC (LAN de confiance), PyTorch pipelining, Petals, exo, distributed-llama, prima.cpp | Tableau commit, licence, maintenance, limites, performance ; décision construire / adapter / réutiliser |
| E10 | La distribution rend-elle M2 exécutable ? | Budgets mono-hôte, coupure contiguë puis exécution distribuée à 4 096 tokens au même profil | Aucun hôte seul admissible, pics locaux compatibles, résultat correct et reproductible (§16.5, critère 12) |

### 17.3 Portes de décision

- **Faisabilité locale.** E2 échoue dès qu’un bit diffère dans la configuration déterministe déclarée. Corriger puis rejouer avant de qualifier le moteur pour M1. Les mesures de boucle locale peuvent guider l’intégration LAN.
- **LAN et bénéfice mémoire.** Publier distinctement le verdict M1 sur deux machines et le verdict M2 sur le profil nommé. Tant que E10 manque, le bénéfice mémoire reste à démontrer.
- **Positionnement régional.** Après mesure d’E3 et de M2 sur les configurations régionales déclarées, réviser le modèle si son écart à la mesure dépasse 20 %. Si aucune configuration testée n’atteint 4 tokens/s sur M2, recentrer l’usage interactif sur le LAN et privilégier le batch à distance. Le seuil de décision de 4 tokens/s et l’objectif de 5 tokens/s pour le scénario 70B du §4.2 ont des usages distincts. En l’absence de banc régional, le verdict reste ouvert.
- **Avant le réseau public :** audit de sécurité, AIPD, validation juridique et rapport d'inversion publié.

### 17.4 Plan de réalisation et ressources

- **Rôles minimaux :** architecture et réseau (Rust, QUIC), moteur et ML (PyTorch, CUDA), client et interface (Tauri, React), sécurité et qualité (peut être à temps partiel). Dans une petite équipe, les rôles se cumulent ; la priorité reste P0.
- **Effort relatif :** Phase 0 moyen, phases 1 à 5 élevé chacune, Phase 6 continu. Aucune date n'est figée avant la porte de la Phase 0.
- **Livrables documentaires :** schéma de manifeste, spécification de protocole, OpenAPI, vecteurs de conformité, rapport de benchmark, rapport de sécurité.
- **Dépôt et qualité :** licence du code choisie après inventaire des licences des composants réutilisés, CI (tests, performance, fuzzing nocturne), revue de code obligatoire, fiches de décision (§1.5).
- **Réutilisation :** avant de construire un composant (overlay, moteur, transport), documenter l'alternative existante et la raison du choix.
- **Gestion de la portée :** toute fonction hors MVP exige une fiche de décision et un critère de succès chiffré avant d'entrer dans une phase.

## 18. Registre des risques et décisions ouvertes

### 18.1 Risques

| Risque | Probabilité | Impact | Mitigation |
| --- | --- | --- | --- |
| Latence WAN rend l’interactif inutilisable | Élevée | Élevé | Mesures régionales et décision LAN ou batch selon le §17.3 |
| Moteur sans API de partition | Moyenne | Élevé | Six capacités exigées, EngineAdapter, expérience E9 |
| La coupure change le résultat | Faible | Élevé | Test de coupure bit-exact (E2), porte de la Phase 0 |
| Hétérogénéité numérique | Moyenne | Moyen | Classes numériques, plancher de bruit, qualification |
| Coût caché de la tête de sortie | Moyenne | Moyen | Tableau du §3.5, tête sur GPU, option par défaut validée (E5) |
| KV trop grand, contextes longs | Moyenne | Moyen | Budget de contexte, paliers, quantification KV validée, admission |
| Bufferbloat domestique | Moyenne | Moyen | Pacing adaptatif, QoS, suspension des transferts de shards |
| Nœud malveillant, fuite de prompts | Moyenne | Élevé | Niveaux de confiance, frontière locale, rapport d'inversion, audits |
| Fuite inter-utilisateurs par cache ou KV | Moyenne | Moyen | Clés isolées par domaine, effacement des pages |
| Fraude aux crédits, rémunération de la lenteur | Moyenne | Moyen | Travail validé, reçus, fenêtre de contestation, audits |
| Temps de mise en service trop long | Élevée | Moyen | `T_ready`, placement collant, préchargement |
| Reprise trop lente | Moyenne | Moyen | Journal d'activations, réplicas miroirs, SLO du §4.2 |
| Churn des nœuds domestiques | Élevée | Moyen | Réplicas, anti-affinité, historique de disponibilité |
| CGNAT et connectivité | Élevée | Moyen | IPv6, relais, overlay chiffré |
| Coordination fédérée complexe | Moyenne | Moyen | Coordinateur unique au MVP, Raft plus tard |
| Dépendances amont instables | Moyenne | Moyen | Versions épinglées, CI d'intégration, références datées |
| Risque juridique (licences, RGPD) | Moyenne | Élevé | §12.7 et §12.8, validation juridique avant bêta publique |
| Banc matériel insuffisant | Moyenne | Moyen | Profil 0 pour E2. Deux hôtes LAN pour M1 et profil S/M/L pour E10. Publier les essais encore non évalués |
| Portée trop large pour l'équipe | Élevée | Élevé | MVP strict, portes de décision, réutilisation |

### 18.2 Décisions encore ouvertes

- Choix final du runtime de production après la Phase 0, version épinglée.
- Choix final et conditions de redistribution des révisions de M1 et M2 pour le service LAN. Le candidat Qwen mesuré en E2 possède les empreintes du §0.3.
- Profil et seuils du pacer selon les FAI et les routeurs.
- Seuils des rapports d'inversion (sans en faire des garanties), politique de padding.
- Taux d'audit, coefficients de la grille de crédits, fenêtre de contestation.
- Durée de conservation des métriques et reçus ; base légale et rôle RGPD selon l'exploitation.
- Date et périmètre du support Windows, AMD et Apple.
- Hébergement des coordinateurs stables et responsable des mises à jour.

Aucune décision ouverte ne bloque le prototype LAN si elle n'est pas nécessaire à son périmètre ; elle doit être résolue avant l'activation de la fonctionnalité correspondante.

## 19. Définition du MVP et définition de terminé

### 19.1 Contenu strict du MVP

- Réseau privé de deux machines sur LAN.
- Une seule architecture Transformer decoder-only dense explicitement supportée.
- M1 (7 à 8B) pour la recette du pipeline. M2 sur S/M/L après stabilité de M1, pour la recette complète du bénéfice mémoire.
- Un moteur choisi à la fin de la Phase 0.
- Au moins deux partitions exécutables dans un pipeline.
- Agent et worker isolé ; inventaire, quotas applicables, arrêt local immédiat ; qualification avec test à réponse connue.
- Contrôle de classe numérique et intégrité des manifestes et shards.
- Protocole d'activations unique, binaire, versionné et limité en taille ; option de sortie A.
- KV par partition, annulation et reprise depuis l'historique client ; snapshots et journal non obligatoires.
- Métriques reproductibles, API locale minimale et streaming.
- Aucune DHT publique, aucun crédit, marketplace, modèle multimodal ni promesse de vitesse WAN.

Le rapport emploie trois libellés de portée explicite : « équivalence locale sur profil 0 », « pipeline M1 validé sur deux hôtes LAN » et « bénéfice mémoire M2 démontré sur [profil] ». Pour déclarer le MVP entièrement recetté, joindre les preuves correspondant aux critères 1 à 12 du §16.5.

### 19.2 Hors MVP

DHT publique, réseau mondial, marketplace ; crédits, réputation ; connectivité avancée (Phase 2) ; compression, spéculation, prefix cache, persistance de session, journal d'activations (phases 3 et 4) ; séparation Prefill / Decode, SSM et MoE universels, multi-tenant public ; preuve cryptographique, environnements de confiance ; migration à chaud du KV ; bascule sub-seconde universelle.

### 19.3 Priorités

| Priorité | Fonctionnalités | Condition |
| --- | --- | --- |
| P0 — Critique | Partitionneur, EngineAdapter, test de coupure, protocole borné, intégrité, quotas, budget mémoire, classe démontrée, identités du LAN, worker isolé, annulation et API locale minimale | Équivalence locale, puis critères M1 du §16.5. E10 sur S/M/L pour la recette complète |
| P1 — Très élevée | Réseau privé étendu, QUIC / overlay, scheduler, estimation de mise en service, pacing, qualification réseau et option D | Après le socle P0, test de chaque capacité sur le profil annoncé |
| P2 — Élevée | Cache P2P, interface complète, files d'attente, observabilité, réplicas, journal d'activations, audits, reçus, compression du Prefill, micro-batching, spéculation simple, prefix cache isolé, persistance de session | Pour une bêta privée |
| P3 — Avancée | Crédits à grande échelle, réseau public, PD-disaggregation, spéculation en arbre, MoE / SSM, TEE, preuve de calcul | Seulement après preuve et audit |

Le système de crédits et la DHT publique sont sortis du MVP. Le contrôle de classe numérique, le test de coupure, le budget mémoire et l'isolation du worker restent P0.

### 19.4 Définition de terminé

Une fonctionnalité est terminée lorsque : le contrat d'API est écrit, les erreurs sont définies, les tests automatisés existent, les métriques utiles sont exposées, la sécurité est évaluée, la compatibilité est documentée, un benchmark reproductible conforme au §16.1 est fourni si la performance est concernée, et la règle « aucun repli silencieux » est testée lorsqu'elle s'applique.

## 20. Contrats d'exploitation et règles de sécurité supplémentaires

### 20.1 Gestion des erreurs et reprise

- Toute fonction réseau ou moteur retourne un code d'erreur structuré, un caractère fatal ou récupérable et une action de reprise.
- Les retries sont limités, temporisés avec jitter et idempotents ; jamais illimités.
- Une session peut être annulée par le client ou par l'hôte : l'annulation arrête les admissions, propage CANCEL, libère KV et buffers, puis ferme proprement les reçus.
- Toute erreur de compatibilité (manifeste, tokenizer, classe numérique, dtype) est fatale pour la session ; aucun cast implicite ni repli silencieux.

### 20.2 Admission et réservation atomiques

Avant acceptation, chaque agent vérifie puis réserve atomiquement le budget local du §10.1. Une réservation identifie la tentative et son échéance. Seul un démarrage validé confirme le bail. Un refus aval, un timeout, une perte du coordinateur pendant l’admission ou une annulation déclenchent la libération des réservations partielles. Les étages encore joignables reçoivent l’annulation, les autres libèrent au plus tard à l’expiration du bail de préparation. Une opération de libération répétée ne recrédite jamais deux fois le budget.

La chaîne n’annonce READY qu’après acceptation de tous les étages. Si le dernier ACK se perd, les étages qui ont déjà confirmé leur bail doivent aussi libérer sur annulation, perte du lien ou échéance d’inactivité documentée de la session. Le test démarre deux admissions concurrentes sur le même budget, interrompt l’une avant le dernier ACK et vérifie que l’autre reçoit un verdict explicite. Après nettoyage, contrôler capacité, crédits, absence de token publié par la tentative abandonnée et réutilisation d’un lien sain.

### 20.3 Gestion des secrets

Les clés privées ne sont jamais exportées dans les logs ni stockées en clair dans le cache modèle. Le stockage utilise le magasin sécurisé de l'OS lorsqu'il existe ; l'export est protégé par une phrase secrète et initié explicitement par l'utilisateur. Les clés d'identité, de session, d'éditeur de modèle et de reçus sont distinctes.

### 20.4 Mise à jour et retour arrière

Binaires, adaptateurs et manifestes de mise à jour sont signés. Le client vérifie la signature avant installation, conserve une version de retour arrière et empêche le downgrade vers une version révoquée. Les migrations de protocole sont testées avec la version N−1.

### 20.5 Critères de refus

Le système refuse une session plutôt que de fonctionner dans un état non sûr lorsque : mémoire insuffisante, température hors limite, classe numérique incompatible ou non démontrée, identité révoquée, manifeste non vérifié, payload hors limites, confidentialité demandée impossible à tenir, option de sortie incompatible avec les paramètres demandés, ou estimation `T_ready` ou réseau hors du budget du profil.

### 20.6 Définition du mode dégradé

Chaque mode dégradé est déclaré au client avec cause, durée estimée, changement de performance, changement de confidentialité et éventuel changement de qualité. Un mode dégradé ne peut pas augmenter l'exposition des données sans consentement explicite.

## Annexe A — Exemple de manifeste signé

Le [manifeste minimal complet](../conformance/manifests/valid_minimal.json) fournit un JSON signé réutilisable en test. Sa clé d’éditeur appartient au jeu de conformité. Le [schéma JSON v1](../schemas/manifest.schema.json) décrit les champs et l’[index des vecteurs](../conformance/manifests/index.json) donne le contexte de validation et le verdict attendu.

| Champ du vecteur | Valeur | Lecture |
| --- | --- | --- |
| `model_id` | `test-publisher/tiny-dense-4l` | Modèle de conformité |
| `architecture.family` | `transformer-decoder-dense` | Décodeur dense, quatre couches |
| `partitions[0].layer_range` | `[0, 4]` | Intervalle semi-ouvert couvrant les couches 0 à 3 |
| `partitions[0].size_bytes` | 1 024 | Taille positive vérifiée avec le découpage en chunks |
| Frontière | `residual_stream` BF16 de forme `[tokens, 64]` et `position_ids` I64 de forme `[tokens]` | Calculer séparément les octets du tenseur principal et ceux des positions |

Valider à la date et avec la confiance indiquées par le jeu de tests. Contrôler aussi les rôles, la couverture des couches, les contrats d’entrée et de sortie, les empreintes et la signature avant admission (§6).

## Annexe B — Trame d'activation et handshake

La [disposition binaire](protocole.md), le [codec de référence](../src/p2pinfer/protocol.py) et les [vecteurs de trames](../conformance/frames/index.json) fixent le profil filaire v1. L’en-tête fixe compte 60 octets en little-endian. Les tailles annoncées, les champs réservés et les limites négociées se vérifient avant lecture ou allocation du corps.

| Étape | Messages v1 | Contrôle de recette |
| --- | --- | --- |
| Négociation de lien | HELLO | Version commune, empreinte du manifeste, classe et dtype de frontière compatibles, crédits et tailles bornés |
| Admission de session | SESSION_OPEN, SESSION_ACK, ERROR | Identifiant de session non nul, politique et réservation par étage, rejet explicite de l’ouverture incompatible |
| Calcul | ACTIVATION, ACK, CREDIT | Phase, tenseurs, ordre, crédits par saut. Le premier Prefill anticipé suit le §7.6 |
| Arrêt et santé | CANCEL, ERROR, HEARTBEAT | Délais, annulation et nettoyage idempotent |
| Autres types définis | JOURNAL, KV_CONTROL, RECEIPT | JOURNAL transporte des tenseurs. KV_CONTROL et RECEIPT sont réservés dans ce profil |

Les descripteurs de tenseur donnent nom numérique, dtype, compression, rang, dimensions et taille. L’état d’échantillonnage et le masque sont optionnels sur ACTIVATION. Le checksum optionnel sert au diagnostic. Tester les octets exacts et les refus attendus, dont version inconnue (`E_VERSION`) et dtype non négocié (`E_NUMERIC_CLASS`). Toute extension filaire passe par le versionnement du §2.5.

## Annexe C — Glossaire

| Terme | Définition |
| --- | --- |
| Pipeline Parallelism (PP) | Exécution de plages successives de couches sur des nœuds différents |
| Tensor Parallelism (TP) | Découpage des calculs d'une couche sur plusieurs appareils, avec communications fréquentes |
| Prefill / Decode | Traitement du prompt / génération token par token |
| KV Cache | Clés et valeurs d'attention conservées pour ne pas recalculer le contexte |
| ITL / TTFT | Intervalle entre tokens / temps jusqu'au premier token |
| Straggler | Nœud anormalement lent sans être déconnecté |
| Hedged Request | Requête dupliquée vers un réplica pour réduire la latence de queue |
| Réplica miroir | Réplica exécutant chaque token en parallèle, donc au KV cohérent |
| Journal d'activations | Copie des paquets de frontière envoyés, permettant de reconstruire le KV d'un étage |
| Working Latency | Latence mesurée sous charge réseau |
| Bufferbloat | Hausse de latence due à des files réseau excessives |
| `T_ready` | Délai de préparation d’un placement jusqu’au moteur prêt à calculer (§3.2) |
| Placement collant | Préférence pour les nœuds possédant déjà la partition en cache |
| Classe numérique | Ensemble moteur, backend, dtype, quantification et politique de batch produisant des résultats comparables |
| Test de coupure | Comparaison bit à bit entre exécution monolithique et distribuée |
| Plancher de bruit | Écart mesuré entre deux exécutions monolithiques sur des matériels différents |
| KAT | Test à réponse connue : exécution d'une partition de référence sur une entrée fixée |
| Options de sortie A à D | Lieu de la tête de sortie et de l'échantillonnage (§3.5, §9.5) |
| Travail validé (W) | Couches × tokens exécutés, admis, non contestés, valorisés en millisecondes de référence |
| Engagement de sortie | Empreinte signée des sorties d'un étage, conservée pour audit différé |
| SSM / MoE | Architecture à état récurrent / architecture à experts activés par token |

## Annexe D — Références techniques

Les références R1 à R11 identifient les documents techniques utilisés pour la conception. La [fiche E9 datée du 8 décembre 2026](e9-alternatives.md) donne les révisions d’alternatives examinées et les conditions des chiffres publiés. Avant d’adopter un composant, relever sa version et la date de consultation, puis valider le comportement sur le banc retenu.

- R1. [Quinn, TransportConfig](https://docs.rs/quinn/latest/quinn/struct.TransportConfig.html)
- R2. [RFC 9002, détection de perte et contrôle de congestion QUIC](https://www.rfc-editor.org/rfc/rfc9002.html)
- R3. [libp2p, DCUtR](https://libp2p.io/docs/dcutr/)
- R4. [NVIDIA CUDA, Interprocess Communication](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/inter-process-communication.html)
- R5. [NVIDIA, GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/)
- R6. [Hugging Face, Safetensors](https://huggingface.co/docs/safetensors/index)
- R7. [ggml-org, RPC README](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md)
- R8. [PyTorch, Pipeline Parallelism](https://docs.pytorch.org/docs/stable/distributed.pipelining.html)
- R9. [vLLM, Disaggregated Prefilling](https://docs.vllm.ai/en/stable/features/disagg_prefill/)
- R10. [HashiCorp, consensus Raft](https://developer.hashicorp.com/consul/docs/concept/consensus)
- R11. [llama.cpp, sécurité](https://github.com/ggml-org/llama.cpp/blob/master/SECURITY.md)
- E9 couvre également Petals, exo, distributed-llama, prima.cpp et Hivemind. Compléter le relevé par les mesures appariées du §16.1 avant le choix de production.

Règle de maintenance : toute affirmation dépendant d'une version de runtime, de pilote ou de bibliothèque est liée à une version épinglée et à un test CI. Une référence web ne remplace pas un test de compatibilité.

## Annexe E — Structure de dépôt et lots de travail

### E.1 Repères dans le dépôt

```text
docs/          cahiers des charges, TASKS, ADR, protocole et résultats d’étude
src/p2pinfer/  cœur Python, adaptateurs, manifeste, protocole, pipeline et API locale
tests/         tests du cœur et scénarios d’intégration
schemas/       schéma JSON du manifeste et OpenAPI du plan de contrôle
conformance/   vecteurs normatifs et entrées de test
agent/         agent hôte Rust
client/        documentation de l’API utilisateur
partitioner/   documentation du partitionneur
scripts/       lancement du pipeline local
ops/           commandes de vérification locale
bench/         scripts et résultats de mesures
```

### E.2 Lots de travail

| Lot | Contenu | Livrables | Dépend de |
| --- | --- | --- | --- |
| WP0 — Banc et mesures | Expériences E1 à E10 | Rapport de Phase 0, scripts de benchmark | — |
| WP1 — Manifeste et partitionneur | Schéma, partitionneur, vérification Merkle | Schéma, outil, vecteurs | WP0 (E2, E4) |
| WP2 — EngineAdapter et worker | Six capacités, `self_test`, `cancel` | Adaptateur de référence, tests de coupure | WP0 |
| WP3 — Protocole d'activations | Trame, handshake, crédits de flux, erreurs | Spécification, parseur fuzzé, vecteurs | WP1 |
| WP4 — Agent hôte | Inventaire, quotas, qualification, isolation | Agent Rust, tests de quotas | WP2 |
| WP5 — Orchestrateur | Admission, placement, états de session | Service, API de contrôle | WP3, WP4 |
| WP6 — Réseau privé | Certificats, invitations, NAT, relais | Autorité de certification, tests NAT | WP3 |
| WP7 — Optimisations | Chunked prefill, batch, compression, spéculation, journal | Implémentations et tests A/B | WP5 |
| WP8 — Client et API | Tauri, API locale, matrice de paramètres | Application, tests d'API | WP5 |
| WP9 — Sécurité et conformité | Menaces, rapport d'inversion, audit, RGPD et licences | Rapports | Transversal |

## Conclusion

La prochaine preuve d’intégration est une requête M1 servie de bout en bout sur deux machines LAN authentifiées, avec mesure du premier token, annulation et libération du KV. La preuve du bénéfice mémoire exigera ensuite une coupure M2 exécutée sur S, M ou L, avec les pics de chaque hôte. Le résultat bit à bit sur une RTX 5090 fournit la référence locale pour cette suite de mesures.
