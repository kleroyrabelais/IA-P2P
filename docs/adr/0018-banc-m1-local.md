# ADR-0018 · Profils locaux de mesure M1 pour T-043 et T-052

## Décision

Conserver le profil signé, les limites du worker et les résultats E1 historiques.
Utiliser deux profils expérimentaux distincts pour mesurer les changements avant
d’envisager une modification du moteur partagé.

## Reprise longue

Pour E7, le profil local non signé `e7-qwen-local-8192-v1` utilise les poids
épinglés et vérifiés de l’ADR-0014, avec une empreinte et une classe numérique
propres. La capacité de 8 192 positions permet la continuation après la position
8 000. Le Prefill reste à 4 096 pour limiter la frontière BF16 à 28 Mio par
tenseur. Le journal de 64 Mio conserve ensuite les trames unitaires de Decode.
Le secours exige l’égalité de l’identité de rejeu avant de réserver le KV.
Aucun manifeste ou paquet entrant ne peut activer ce profil dans le worker.

## Référence de débit pour le transfert KV

T-052 utilise la réservation physique du moteur Qwen et trois ensembles de
32 graphes CUDA à batch 1. Chaque graphe lit le préfixe de longueur exacte et
écrit une seule position. Tout le préfixe est visible au pas unitaire. Le masque
causal du Prefill est celui de Transformers. La capture par longueur évite de
modifier la forme des produits matriciels. Un essai avec cache étendu et
colonnes masquées a divergé à 512 positions et a été écarté.

Le moteur conserve le tirage glouton E1, la synchronisation à chaque pas et
l’ordre aléatoire reproductible des contextes. Une différence de séquence,
même en chauffe, interrompt le banc. Cette vérification par empreinte ne certifie
pas l’identité des logits. Le pool mémoire de capture est propre à chaque
contexte. Les graphes sont rejoués dans l’ordre et la sortie est consommée avant
le pas suivant. Toute extension à des sessions simultanées exige d’isoler ces
ressources.

Un premier passage avec les réglages de threads par défaut a atteint
6,6 à 7,6 % de dispersion. Le profil retenu fixe un thread intra-op PyTorch
dans le processus du banc. Le seuil E1 reste strictement inférieur à 5 %.
Ces passages successifs ne permettent pas d’attribuer causalement la différence
au nombre de threads. Le coût de capture initial et le nettoyage final sont
hors chronométrage. La capture est spécifique aux longueurs de cette expérience.
Le déploiement, la qualification inter-GPU et la référence officielle restent
inchangés.
