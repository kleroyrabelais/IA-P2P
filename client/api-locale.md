# API de chat locale

Installer le projet en mode éditable, définir une clé personnelle dans la variable d'environnement `P2PINFER_API_KEY`, puis lancer `py -m p2pinfer.local_api --port 8000`. La base est `http://127.0.0.1:8000/v1`. Toutes les requêtes exigent `Authorization: Bearer <clé>`.

Pour la recette de phase 1 sur une machine, lancer `py -m p2pinfer.local_api --pipeline --port 8000`. Le serveur démarre deux workers CPU sur loopback et répartit les couches du modèle de développement entre eux. Chaque requête ouvre son propre lien. Une perte de pair avant le premier token renvoie HTTP 503. Après ouverture du flux SSE, une panne produit un événement terminal `error`. À la déconnexion du lecteur SSE, l’échec d’écriture interrompt la génération et le client du pipeline envoie CANCEL pour libérer le KV.

- `GET /v1/models` liste le modèle local `p2pinfer-dev/tiny-llama-byte-v1`. Ses poids synthétiques servent à tester l’intégration. Son gabarit fixe encode chaque message en UTF-8, un octet par token, dans un contexte de 128 tokens.
- `POST /v1/chat/completions` accepte `model`, une liste non vide de `messages` texte (rôles system, user, assistant), `max_tokens` ou `max_completion_tokens` (16 par défaut), et `stream`. Le serveur renvoie une complétion JSON avec les compteurs d’usage, ou des événements SSE `chat.completion.chunk`, un motif de fin `length` puis `[DONE]`. Les octets de sortie UTF-8 invalides sont affichés sous la forme U+FFFD.
- Le moteur CPU utilise l’option A. Il applique temperature, top_p, top_k, min_p, seed, logit_bias et les pénalités de présence, fréquence et répétition. Une graine fixe reproduit les tirages pour le même prompt. Une demande de logprobs, de plusieurs choix, de stop, de grammaire, d’outil ou de paramètre inconnu reçoit une erreur explicite. Le corps JSON est limité à 64 Kio.

```json
{"model":"p2pinfer-dev/tiny-llama-byte-v1","messages":[{"role":"user","content":"Bonjour"}],"max_tokens":4,"stream":true}
```
