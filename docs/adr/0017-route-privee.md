# ADR-0017 — Route privée à deux agents (T-038)

Décision expérimentale du 14 décembre 2026, CDC §12.2 et §12.4. La recette sur deux machines reste ouverte.

## Transport

Le worker écoute exclusivement sur la boucle locale. Les agents Python terminent le canal de données TCP avec Noise, le transport de repli prévu au CDC. Les deux clés statiques étant prédistribuées, le protocole est `Noise_KK_25519_ChaChaPoly_SHA256` via l’extra `lan` de `p2pinfer`. Il n’existe aucun essai en clair après refus. Une paire de certificats ordonnée et le profil font partie du prologue. Aucune charge applicative ne passe pendant le handshake. Chacun signe ensuite le hachage du handshake avec sa clé d’identité Ed25519 et un marqueur de direction distinct. Le répondant exige cette preuve avant d’ouvrir le lien local vers le worker. Les trames existantes sont transportées dans des enregistrements Noise de 65 535 octets au maximum, longueur réseau sur deux octets. Le découpage est indépendant des frontières de trames.

## Provisionnement hors bande

Chaque hôte génère localement une identité Ed25519 et une clé de transport X25519 distincte. Seules les clés publiques brutes de 32 octets sont transmises à l’administrateur. La clé de l’autorité du réseau est distincte de celle des manifestes. Le format binaire de ces documents est privé à cette expérience, indépendant des vecteurs de conformité du protocole.

- L’autorité hors ligne utilise `issue(ca, network, identity, transport, role, start, end)`. Le réseau est un identifiant de 32 octets. Les dates sont des secondes Unix. Durée de 7 à 30 jours avec tolérance de 300 secondes. Le répondant doit être contributeur ou administrateur.
- Elle distribue `revoke_list(ca, network, generation, start, end, revoked)` signée pour 24 h au plus. Incrémenter la génération à chaque changement. Le rappel `revocations()` doit lire le dernier instantané local de manière atomique, sans accès réseau, et lever OSError s’il est indisponible. Le plafond de 4 096 identités est vérifié avant traitement.
- Construire une `Route` par sens avec la clé publique de l’autorité épinglée, le certificat local et celui du pair, les deux clés privées locales et le rappel. En mode TRUSTED chaque extrémité approuve explicitement la clé publique Ed25519 opposée. PRIVATE limite les participants au réseau et à la paire prévue. LOCAL et PUBLIC sont refusés. La génération la plus récente est retenue pour la durée de vie de la route. Le provisionneur doit conserver le plancher entre redémarrages et le fournir par `minimum_generation`.

## Recette

Installer le dépôt avec `py -m pip install -e ".[dev]"`, puis lancer `py -m pytest -q tests/test_lan.py`. Le test à deux workers utilise le modèle de développement, des clés éphémères et deux sockets d’écoute locales. Il compare la génération au moteur monolithique. Les tests négatifs vérifient les refus avant connexion au worker et l’absence de trame ACTIVATION en cas de rejet de session.

Pour deux hôtes, conserver les clés privées sur leurs machines respectives et déployer les deux extrémités comme dans `test_two_workers_with_agents_on_boundary`.

1. Sur B, lancer l’étage final sur loopback. L’agent accepte une connexion sur l’adresse privée dédiée puis appelle `serve_agent(conn, route_b, port_worker_b)`. La destination est fixée localement.
2. Sur A, fixer le prochain saut du premier worker au port loopback de son agent. Pour la connexion acceptée appeler `forward_agent(conn, route_a, adresse_b, port_agent_b)`. Le client local demande le même profil PRIVATE ou TRUSTED. Pour un client directement connecté à B, renseigner `PipelineConfig.route`, le profil et l’adresse de B.
3. Vérifier la concordance du manifeste et de la classe numérique dans HELLO. Le client attend SESSION_ACK de toute la chaîne avant le Prefill pour tout profil non local. Répéter avec un certificat révoqué puis un pair retiré des approbations. Vérifier l’absence de contenu transmis et la libération du KV. Ne publier que les verdicts, tailles et durées.

## Limites

L’expérience couvre un saut entre agents de confiance préconfigurés. Les deux agents voient les données en clair à leurs extrémités. Le service d’écoute, la limitation des connexions, la protection des ports locaux, la distribution persistante des révocations, l’enrôlement, le plan de contrôle mTLS et QUIC restent à intégrer. Le profil de poids M1 épinglé reste limité à la boucle locale. La recette M1 distante demande le chemin signé de T-053. Aucun résultat de performance LAN ou d’isolation n’est déduit des tests locaux.
