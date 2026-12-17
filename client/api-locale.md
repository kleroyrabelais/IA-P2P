# API de chat locale

Installer le projet en mode éditable, définir une clé personnelle dans la variable d'environnement `P2PINFER_API_KEY`, puis lancer `py -m p2pinfer.local_api --port 8000`. La base est `http://127.0.0.1:8000/v1`. Toutes les requêtes exigent `Authorization: Bearer <clé>`.

Pour la recette de phase 1 sur une machine, lancer `py -m p2pinfer.local_api --pipeline --port 8000`. Le serveur démarre deux workers CPU sur loopback et répartit les couches du modèle de développement entre eux. Chaque requête ouvre son propre lien. Une perte de pair avant le premier token renvoie HTTP 503. Après ouverture du flux SSE, une panne produit un événement terminal `error`. Le serveur vérifie après chaque token que le lecteur est encore connecté, en JSON comme en SSE. À sa déconnexion, le client du pipeline envoie CANCEL et chaque étage libère son KV. Fermer seulement le sens d’écriture de la connexion compte aussi comme un départ : la réponse est alors abandonnée sans message.

- `GET /v1/models` liste le modèle local `p2pinfer-dev/tiny-llama-byte-v1`. Ses poids synthétiques servent à tester l’intégration. Son gabarit fixe encode chaque message en UTF-8, un octet par token, dans un contexte de 128 tokens.
- `POST /v1/chat/completions` accepte `model`, une liste non vide de `messages` texte (rôles system, user, assistant), `max_tokens` ou `max_completion_tokens` (16 par défaut), et `stream`. Le serveur renvoie une complétion JSON avec les compteurs d’usage, ou des événements SSE `chat.completion.chunk`, un motif de fin `length` puis `[DONE]`. Les octets de sortie UTF-8 invalides sont affichés sous la forme U+FFFD.
- Le moteur CPU utilise l’option A. Il applique temperature, top_p, top_k, min_p, seed, logit_bias et les pénalités de présence, fréquence et répétition. Une graine fixe reproduit les tirages pour le même prompt. Une demande de logprobs, de plusieurs choix, de stop, de grammaire, d’outil ou de paramètre inconnu reçoit une erreur explicite. Le corps JSON est limité à 64 Kio.

```json
{"model":"p2pinfer-dev/tiny-llama-byte-v1","messages":[{"role":"user","content":"Bonjour"}],"max_tokens":4,"stream":true}
```

`GET /p2pinfer/diagnostics` renvoie des compteurs, des durées et des alertes, sans contenu. Voir [exploitation](../docs/exploitation.md).

## Servir le M1 signé

Sur une machine avec une carte CUDA BF16 d’au moins 20 Gio de VRAM libre et les extras `e2` et `lan` installés :

```
py -m p2pinfer.local_api --m1-partitions models/qwen-m1-signed --trusted-keys CLES.json --tokenizer DOSSIER_TOKENIZER
```

`CLES.json` associe chaque identifiant de clé à une clé publique Ed25519 en hexadécimal. Ce fichier est obligatoire : c’est lui qui décide à quel éditeur faire confiance. `--cut` fixe la première couche du second étage, 14 par défaut. Le modèle porte l’identifiant du manifeste, `local/Qwen2.5-7B-Instruct` pour la publication T-053.

- `tokenizer.json` et `tokenizer_config.json` sont comparés à l’empreinte du manifeste signé avant usage. Le gabarit ChatML est transcrit en Python et le gabarit Jinja n’est jamais exécuté. Un marqueur comme `<|im_start|>` écrit dans un message reste du texte et n’ouvre pas de rôle.
- Le contexte total est de 4 096 tokens. La génération s’arrête sur un token de fin (`finish_reason` vaut `stop`) ou à la limite demandée (`length`). Le token de fin est compté dans `completion_tokens` sans être affiché.
- Les paramètres acceptés sont les mêmes que pour le modèle de développement. Outils, `stop`, logprobs, choix multiples et grammaires sont refusés en HTTP 400.
- Le serveur traite une requête à la fois.

Les erreurs de la chaîne avant l’ouverture du flux renvoient HTTP 503 avec leur code : pair perdu `E_PEER_LOST`, pair révoqué `E_UNTRUSTED`, capacité `E_NO_CAPACITY`, manifeste ou classe numérique incompatible. Une requête invalide renvoie HTTP 400.

## Dernier étage chez un pair

`create_server(clé, port, m1=M1Source(...), remote=RemoteStage(route, hôte, port))` ne lance que le premier étage. Le dernier appartient au pair, dont l’agent écoute avec `AgentServer(socket, lambda s: serve_agent(s, route_b, port_worker_b), allowed={ip_du_pair})`. Quatre liens simultanés au plus. La négociation est bornée à 5 secondes au total. Sans `allowed`, un hôte non authentifié du réseau peut occuper ces places en se reconnectant sans cesse. Les routes se provisionnent selon l’[ADR-0017](../docs/adr/0017-route-privee.md). La validité du pair est vérifiée avant chaque requête et à chaque envoi. La commande en ligne ne couvre pas encore ce mode, faute de provisionnement persistant des identités.

## Recette T-044

`py bench/t044_http_m1.py PARTITIONS CLES TOKENIZER --report RAPPORT` joue la recette du §14.2 sur le M1. [Résultat sur RTX 5090](../bench/results/t044_http_m1_rtx5090.json) : réussi, avec les deux étages sur une même carte et les agents Noise reliés par la boucle locale. `tests/test_http_lan.py` joue la même recette sur le modèle CPU.

Limites : le critère 11 du §16.5 demande deux machines et reste **non évalué**. Les champs `chat_template.sha256` et `kat_token_ids_sha256` du manifeste T-053 sont des valeurs de remplissage, et le serveur ne les contrôle pas. Le gabarit est comparé à une empreinte fixée dans le code, et la recette compare la tokenisation à un vecteur relevé avec Transformers 4.57.6. Le contrôle demandé au §6.3 exige une nouvelle publication signée avec les vraies valeurs.
