# AGENTS.md — Règles pour les IA qui travaillent sur ce dépôt

Plusieurs assistants travaillent en parallèle sur ce projet : Claude (Fable, Opus, Sonnet), Gemini (Neon, Carbon,
Argon, Hydrogen), GPT (Astra, Sol, Terra), un modèle local (et d'autres plus tard). Ce fichier est la règle commune. Lisez-le **avant** toute tâche.

## 1. Source de vérité

- Spécification : `docs/cahier-des-charges-v8.md` (CDC v8). Les sections citées (§x.y) renvoient à ce fichier.
- Tâches : `docs/TASKS.md`. Une tâche = un identifiant `T-xxx`, un niveau de difficulté, un assigné.
- Décisions : `docs/adr/` (fiches courtes, §1.5 « Traçabilité des décisions »).

## 2. Workflow Git (obligatoire)

1. `git fetch origin && git pull --rebase origin main` **avant** de commencer et **après chaque étape**.
2. Prendre une tâche : passer son statut à `EN COURS (nom-de-l-IA)` dans `docs/TASKS.md`, commit + push
   immédiatement (sert de verrou ; si le push est rejeté, re-fetch : quelqu'un l'a peut-être prise).
3. **Un commit par étape** terminée (petit, testé). Message : `T-xxx: <verbe> <quoi>` + ligne d'auteur IA
   (ex. `Co-Authored-By: Gemini <noreply@google.com>`).
4. **Un push vers `origin/main` quand une partie (tâche) est finie** et que `py -m pytest` passe.
5. Ne jamais réécrire l'historique publié (`push --force` interdit).
6. Ne toucher qu'aux fichiers de sa tâche. Une modification d'API partagée (`src/p2pinfer/*`) exige
   une note dans la tâche et la mise à jour des tests.

## 3. Répartition par difficulté

Ordre de priorité : la première IA disponible de la liste prend la tâche.

| Niveau | Qui (par ordre de priorité) | Exemples |
| --- | --- | --- |
| **H** (difficile) | Fable 5.2 (Anthropic) → Gemini 4 Neon → GPT 6.2 Astra → Opus 5.5 (effort élevé, **après** les tâches M) | Moteur, équivalence de coupure, protocole binaire, sécurité, KV, spéculation, architecture |
| **M** (moyen) | Opus 5.5 → GPT 6.2 Sol → Gemini 4 Argon | Nouvelles fonctions bien spécifiées, CLI, benchmarks, schémas OpenAPI, agent Rust guidé |
| **L** (simple) | GPT 6.1 Terra → Gemini 4 Hydrogen → Sonnet 5.5 → modèle IA local (effort max) | Tests supplémentaires, docs, traductions FR/EN, vecteurs de conformité, nettoyage, typos |

Délégation par fournisseur (l'IA « H » d'un fournisseur peut confier des sous-tâches à ses modèles plus légers) :

| Fournisseur | H (prioritaire) | M (effort élevé) | L (effort bas) |
| --- | --- | --- | --- |
| Anthropic | Opus 5.5 | Sonnet 5.5 | Sonnet 5.5 |
| OpenAI | GPT 6.2 Astra | GPT 6.2 Sol | GPT 6.1 Terra |
| Google | Gemini 4 Neon / Carbon | Gemini 4 Argon | Gemini 4 Hydrogen |
| Local | — | — | modèle local (effort max), **L uniquement** |

Une IA qui bloque sur une tâche M/L la repasse en `À FAIRE` avec une note plutôt que de deviner.

## 4. Règles techniques

- Python ≥ 3.11 (`py` sous Windows). Paquet : `src/p2pinfer`. Tests : `tests/`, lancer `py -m pytest -q`.
- Pas de dépendance nouvelle sans l'ajouter à `pyproject.toml` et le justifier dans la tâche.
- CDC §0.4 : aucune dégradation silencieuse. Toute entrée réseau / manifeste / tenseur est **non fiable** :
  valider avant d'allouer, refuser explicitement avec un code d'erreur (§7.6).
- Convention des plages de couches : `[start, end)` semi-ouvert (§6.2).
- Pas de `trust_remote_code`, pas d'exécution de code issu d'un modèle.
- Aucun prompt, token ou activation dans les logs/télémétrie.
- Les vecteurs de `conformance/` sont normatifs : ne pas les modifier pour faire passer un test ;
  changer un vecteur = changer de version de protocole.
