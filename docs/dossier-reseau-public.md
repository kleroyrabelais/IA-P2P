# T-087 · Dossier de décision avant un réseau public

État au 18 décembre 2026, révision `10a5d1a`. Le [§17.3](cahier-des-charges-v9.md) exige quatre pièces avant tout réseau public : audit de sécurité, AIPD, validation juridique et rapport d'inversion publié. Ce dossier rassemble ce qui existe et nomme ce qui manque. Ce n'est ni un audit, ni une AIPD, ni un avis juridique.

## Décision proposée

**Ne pas ouvrir de réseau public.** Aucune des quatre pièces n'existe. Le propriétaire du projet valide ou modifie cette proposition.

| Pièce exigée | État | Qui peut la produire |
| --- | --- | --- |
| Audit de sécurité indépendant | Absent | Un tiers qui n'a pas écrit le code |
| AIPD | Absente, éléments préparatoires ci-dessous | Le responsable du traitement, à désigner |
| Validation juridique | Absente, questions ci-dessous | Un juriste |
| Rapport d'inversion E8 | Absent, aucune mesure | T-084, T-352 et T-353, après choix d'un corpus autorisé |

Le pilote privé suit une décision distincte ([plan](plan-des-phases.md)). Le [MVP](recette-mvp.md) reste non évalué. Les essais entre les deux PC du propriétaire peuvent continuer avec des données synthétiques.

## Sécurité : preuves et manques

Les preuves ci-dessous viennent du projet lui-même. Les relectures ont été faites par des IA qui participent au développement : elles ne comptent pas comme audit indépendant.

| Sujet (§12) | Preuve disponible | Manque |
| --- | --- | --- |
| Trames et manifestes non fiables | Bornes avant allocation, [fuzzing du parseur](../tests/test_protocol_properties.py), refus du code distant ([ADR-0011](adr/0011-securite-modeles.md)) | Fuzzing nocturne, parseurs tiers (Safetensors, tokenizer) |
| Canal entre pairs | Noise KK et identités Ed25519 ([ADR-0017](adr/0017-route-privee.md)), refus rejoués sur deux PC ([T-094](retrait.md)) | QUIC et mTLS, relais, plusieurs NAT |
| Adhésion et révocation | Commandes locales ([ADR-0020](adr/0020-adhesion-privee.md)) | Contrat à valider (T-069). Un pair sans la nouvelle liste sert un nœud révoqué 24 h au plus |
| Plan de contrôle signé | Enveloppe non raccordée ([ADR-0019](adr/0019-controle-signe.md)) | Cinq points ouverts (T-066), dont horloges et saturation |
| Isolation du worker | Quotas CPU, RAM et VRAM ([quotas](quotas.md)) | Fichiers et réseau non confinés (T-064), matrice des permissions (T-051) |
| Mise à jour signée | Registre signé du banc T-093 seulement | Mécanisme du produit (T-085), SBOM, analyse de vulnérabilités |
| Pairs malveillants | [Simulation](simulation-credits.md) des crédits : désactivés | Audits par rejeu, canaris, défense Sybil |

Périmètre conseillé pour l'auditeur : protocole et Noise, adhésion, API HTTP locale, chargement des modèles, isolation, chaîne de construction. Lui remettre une révision figée, ce dossier et le modèle de menace du §12.1.

## Données personnelles : éléments pour l'AIPD

Constat sur le code à cette révision, sans qualification juridique.

| Donnée | Qui la voit | Conservation constatée |
| --- | --- | --- |
| Prompt et réponse | Client, API locale. Avec l'option A, le dernier étage choisit les tokens et les voit | Mémoire seulement. Aucune écriture sur disque trouvée dans `src/` |
| Activations et KV | Chaque étage. Le contenu peut en être partiellement déduit, dans une mesure non évaluée (E8) | Jusqu'à la fin de session, puis remise à zéro. Les graphes CUDA expérimentaux gardent le dernier calcul en VRAM ([T-312](t052-kv.md)) |
| Journal de reprise (activations) | Côté client | Mémoire, effacé à la fermeture |
| Adresse IP d'un pair | Les pairs connectés, les journaux du système | Non écrite par `src/`. Journaux Windows et SSH hors contrôle du projet |
| Identité, clé de transport et rôle d'un membre | L'administrateur, et les pairs par le certificat | **Sans limite** dans la base d'adhésion, pour empêcher la réadmission |
| Indicateurs | L'utilisateur local ([T-086](exploitation.md)) | Mémoire, 2 048 dernières valeurs, sans contenu |
| Longueur, nombre de tokens et cadence | Tout nœud du chemin, même chiffré | Non applicable |

Risques principaux à évaluer : reconstruction d'un prompt par un pair, pair révoqué encore servi, contenu resté en mémoire après une panne, adresses exposées aux autres membres, prompts contenant des données de tiers.

À décider par le responsable : identité et rôle de chacun, finalités, base légale, durées (en particulier pour les membres révoqués), pays des pairs, information et consentement des contributeurs, exercice des droits, notification d'une violation.

## Licences

Relevé du 18 décembre 2026. Python : métadonnées des paquets installés sur le banc, dépendances directes et indirectes des extras du projet. Rust : `agent/Cargo.lock` et le registre crates.io. Ces déclarations n'ont pas été comparées aux fichiers sources.

| Composant | Licence déclarée | Point à traiter |
| --- | --- | --- |
| **Code du projet** | **Aucune.** Dépôt public sans fichier `LICENSE` | Par défaut, personne n'a le droit explicite de le réutiliser. Choix du propriétaire |
| M1, Qwen2.5-7B-Instruct | Apache-2.0 (fichier `LICENSE` fourni avec les poids) | Joindre la licence et signaler les modifications en cas de redistribution |
| Manifeste M1 signé du banc | `LicenseRef-local-benchmark` | À re-signer avec la licence réelle avant toute distribution |
| M2 | Modèle non choisi | À vérifier lors du choix ([ADR-0008](adr/0008-modeles-m1-m2.md)) |
| Torch 2.15.0 | Apache-2.0, BSD, MIT, BSL-1.0, ISC, Zlib | La version CUDA embarque des bibliothèques NVIDIA sous leurs propres conditions : à vérifier avant de livrer un installateur |
| Transformers, tokenizers, safetensors, huggingface-hub | Apache-2.0 | Conserver les notices |
| cryptography | Apache-2.0 ou BSD-3-Clause | — |
| noiseprotocol, jsonschema | MIT | — |
| numpy | BSD | — |
| certifi, tqdm (extra `e2`), hypothesis (dev) | MPL-2.0, seule ou avec MIT | Copyleft limité aux fichiers concernés, obligations à respecter en cas de distribution |
| regex (extra `e2`) | Apache-2.0 et CNRI-Python | Conserver les deux notices |
| Autres paquets Python | MIT, BSD, Apache-2.0, PSF-2.0, Unlicense | — |
| 49 crates Rust | MIT, Apache-2.0, ISC, Unlicense ou MIT, Unicode-3.0 | — |

Aucune licence GPL, LGPL ou AGPL n'apparaît dans ces déclarations. Les paquets installés en plus sous Linux, le client desktop et un futur moteur de production ne sont pas couverts.

## Questions pour le juriste

1. Quelle licence pour le code, compte tenu de contributions produites par plusieurs IA ?
2. Qui est responsable de traitement et sous-traitant quand chaque membre héberge une partie du calcul ?
3. Quelles obligations au titre du règlement européen sur l'IA et des services numériques, en usage privé puis public ?
4. Quelles conditions d'utilisation, quel signalement des abus, quelle responsabilité d'un contributeur pour un contenu calculé chez lui ?
5. Sous quelles conditions redistribuer des partitions de M1, puis de M2, entre pairs ?

## Rapport d'inversion E8

Aucune mesure n'existe. Il faut d'abord un corpus autorisé et un protocole approuvé. D'ici là, considérer que tout pair qui calcule peut déduire une partie du contenu, et n'envoyer aucune donnée confidentielle à un pair non approuvé.

## Réserves et conditions de réouverture

Rouvrir la décision quand toutes ces conditions sont remplies :

- audit indépendant rendu, sans défaut critique ouvert ;
- AIPD signée par le responsable du traitement ;
- avis juridique écrit, licence du code publiée, licences des modèles vérifiées ;
- rapport E8 publié et limites de placement appliquées (T-084) ;
- T-051, T-064, T-066, T-069 et T-085 terminées, et MVP évalué sur ses profils.

Une pièce ne vaut que pour la révision examinée. Tout changement de protocole, de moteur, de modèle ou d'isolation impose de revoir les pièces concernées.
