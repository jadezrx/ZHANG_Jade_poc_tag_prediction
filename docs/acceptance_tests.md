# Tests d'acceptation : OAT (exploitation) et UAT (utilisateur)

Les tests d'acceptation se lancent sur un **environnement déployé** (preprod sur Render, ou dev en local avec
docker compose), après les tests unit / integration / system de la CI. Ils décident si une version peut passer
en production.

- **OAT** (*Operational Acceptance Tests*) : l'API est-elle exploitable ? (disponible, rapide, sobre en mémoire,
  robuste, modèles assez bons). Automatiques : `tests/acceptance/oat.py`, sauf le rollback.
- **UAT** (*User Acceptance Tests*) : la personne qui utilise le site obtient-elle ce qu'elle attend ? Humains,
  sur le Streamlit de preprod. Leur validation correspond à l'approbation de la promotion en prod (`promote.yml`).

## Environnements

| Environnement | Où | Branche | API | Site |
|---|---|---|---|---|
| dev | local, `docker compose up --build` | `dev` | http://localhost:8000 | http://localhost:8501 |
| preprod | Render (gratuit) | `preprod` | https://tag-prediction-zhang-jade-preprod.onrender.com | https://tag-prediction-zhang-jade-app-preprod.onrender.com |
| prod | Render (gratuit) | `main` | https://tag-prediction-zhang-jade.onrender.com | https://tag-prediction-zhang-jade-app.onrender.com |

Les quatre services Render sont décrits dans `render.yaml` (Blueprint) et ont tous l'auto-deploy coupé : ils ne
bougent que par leur deploy hook. `.github/workflows/preprod.yml` déploie la preprod après les tests Docker, puis
lance les OAT ; `.github/workflows/promote.yml` déploie la prod après approbation humaine, puis lance les OAT
(voir `docs/ci_cd.md`). Les services de prod gardent les noms de la v1, donc les mêmes URLs.

## Tableau des tests

| ID | Description | Type | Exécution | Commande ou procédure | Critère de succès |
|---|---|---|---|---|---|
| OAT-1 | Disponibilité : `/health` répond après le cold start, bon commit et bon environnement | OAT | automatique | `python tests/acceptance/oat.py <URL> --expected-env preprod --expected-commit <SHA>` | 200 en moins de 120 s (900 s si l'on attend un commit, le temps du build) ; `status=ok` ; `commit` = SHA attendu ; `env` attendu |
| OAT-2 | Latence de prédiction : 50 requêtes sur le modèle par défaut après 5 d'échauffement | OAT | automatique | idem (`--requests`, `--max-p95-ms`) | p95 < 800 ms, aucune réponse autre que 200 |
| OAT-3 | Mémoire de l'API, mesurée après la charge d'OAT-2 | OAT | automatique | idem (`--max-memory-mb`) | `memory_mb` < 450 Mo (512 Mo sur Render gratuit) |
| OAT-4 | Robustesse : entrées invalides de chaque modèle (vide, champ inconnu, texte vide ou trop long, mauvais type, hors bornes, choix inconnu, plus de 100 entrées...) et modèle inconnu | OAT | automatique | idem | 422 pour chaque entrée invalide, 404 pour un modèle inconnu, jamais de 500 |
| OAT-5 | Porte qualité : la métrique de chaque modèle servi | OAT | automatique | idem (`--min-score` pour un modèle sans `quality_gate`) | métrique ≥ `min_value` de la `quality_gate` des métadonnées (sinon `f1_macro` ≥ 0.5) |
| OAT-6 | Rollback : revenir à la version précédente | OAT | humain | voir « Rollback » ci-dessous | `/health.commit` = commit précédent, OAT-1 à OAT-5 verts |
| UAT-1 | Le modèle réentraîné sur le **dataset du prof** est visible et prédit dans le Streamlit de preprod | UAT | humain | ouvrir le site preprod, choisir le modèle | le modèle apparaît avec sa version, ses métriques et la date d'entraînement de `trained_on` ; une prédiction s'affiche |
| UAT-2 | Formulaire compréhensible, labels lisibles | UAT | humain | parcourir chaque modèle du site preprod | libellés et descriptions des champs clairs, classes prédites lisibles, messages d'erreur compréhensibles (ex. titre vide) |
| UAT-3 | Exemples métier : checklist ci-dessous | UAT | humain | saisir chaque titre dans le site preprod (mode « plusieurs entrées » possible) | au moins 8 titres sur 10 avec le tag attendu dans le top 3 |
| UAT-4 | Validation avant la prod | UAT | humain | relire les résultats OAT et UAT, approuver le job `deploy-prod` de `promote.yml` (GitHub Environment `production`) | approbation donnée ; sinon la version reste en preprod |

`oat.py` n'utilise que `requests` et la bibliothèque standard (black box) : il ne connaît l'API que par HTTP.
Il affiche un tableau PASS/FAIL, sort avec le code 1 si un test échoue et écrit le même tableau dans
`$GITHUB_STEP_SUMMARY` s'il tourne dans GitHub Actions.

## UAT-3 : checklist d'exemples métier

Les quatre premiers titres sont les `examples` du champ `title` dans les métadonnées de `tags_tfidf` et de
`tags_minilm` (proposés aussi par le formulaire). Les suivants couvrent d'autres tags. Le tag attendu est l'un des
20 labels du modèle (`GET /models/tags_tfidf`).

| ✓ | Titre | Tag attendu (top 3) |
|---|---|---|
| ☐ | How to parse JSON in Python? | python |
| ☐ | Android RecyclerView not showing | android |
| ☐ | SELECT with JOIN in MySQL | mysql |
| ☐ | How to center a div with CSS | html |
| ☐ | NullPointerException when calling a method in Java | java |
| ☐ | LINQ group by in C# | c# |
| ☐ | Segmentation fault with pointers in C++ | c++ |
| ☐ | How to convert a string to a date in PHP | php |
| ☐ | jQuery click event not firing on dynamic element | jquery |
| ☐ | Swift optional unwrapping crash in iOS | iphone |

`useEffect runs twice in React` (4e exemple des métadonnées) n'a pas de tag attendu : `react` ne fait pas partie
des 20 tags du dataset. Le modèle répond `javascript` ou `sql-server` : c'est une limite connue (classes fermées),
pas un défaut du déploiement.

## De la preprod à la prod : UAT → validation → approbation

```
preprod.yml vert ──> UAT-1 à UAT-3 sur le site de preprod ──> Actions > Promote > Run workflow
     │                                                              │ checks : OAT + system sur la preprod
     │                                                              ▼
     │                                     ⏸ « Waiting for review » (environnement production)
     │                                        UAT-4 : relire OAT + UAT, puis Approve and deploy (ou Reject)
     │                                                              ▼
     └── la version reste en preprod si rien n'est approuvé    main = commit validé, deploy hooks prod,
                                                               /health.commit, system + OAT sur la prod
```

1. Un commit arrive en preprod (PR `dev` → `preprod` ou robot de `retrain.yml`) ; `preprod.yml` le teste, le
   déploie et lance OAT-1 à OAT-5 sur la preprod.
2. UAT-1 à UAT-3 sur https://tag-prediction-zhang-jade-app-preprod.onrender.com (checklist ci-dessous).
3. *Actions → Promote → Run workflow* (branche `main`). Le job `checks` vérifie que la preprod sert ce commit et
   relance OAT + system ; le job `deploy-prod` attend.
4. UAT-4 : *Review deployments* → `production` → commentaire résumant les UAT → *Approve and deploy*.
   L'approbation (qui, quand, quel commit) reste dans *Environments → production*.
5. La prod sert le commit validé ; OAT-1 à OAT-5 tournent sur la prod (`--expected-env prod`).

## Rollback (OAT-6)

`main` ne recule jamais (force push interdit) et l'auto-deploy de la prod est coupé. Deux méthodes, de la plus
rapide à la plus durable :

1. **Render** : tableau de bord → service (API, puis site si besoin) → *Events* → sur le déploiement précédent,
   *Rollback*. Effet immédiat (l'image précédente est relancée, sans build). Rien ne redéploie la version fautive
   avant la prochaine promotion, puisque l'auto-deploy est coupé.
2. **Git** : `git revert <commit fautif>` sur `dev`, PR vers `preprod` (ou commit direct sur `preprod`),
   `preprod.yml`, UAT, puis `promote.yml`. L'historique garde la trace de l'annulation et `main` contient la
   correction.

Vérification : `/health` renvoie `commit` = le commit attendu, puis
`python tests/acceptance/oat.py <URL> --expected-env prod --expected-commit <commit attendu>` est vert.

## Render : créer les services (une seule fois, action humaine)

1. Pousser les branches `dev` et `preprod` sur GitHub (`main` existe déjà).
2. Render lit `render.yaml` sur la **branche du Blueprint** ; chaque service déploie ensuite la branche de son champ
   `branch`. Un service ne peut appartenir qu'à un seul Blueprint.
   - Si les 2 services de la v1 ont été créés par un Blueprint lié à `main` : celui-ci appliquera les 4 services
     quand `render.yaml` arrivera sur `main` (promotion en prod, ticket 09). Pour avoir la preprod avant, créer les
     2 services preprod une fois, à la main (*New → Web Service*, Docker, branche `preprod`, mêmes réglages et
     variables que dans `render.yaml`) ; à la fusion dans `main`, le Blueprint les reprend (mêmes noms).
   - Sinon (services v1 créés à la main) : **New → Blueprint** → dépôt `jadezrx/ZHANG_Jade_poc_tag_prediction`,
     branche `preprod` (puis `main` après la fusion). Render liste les 4 services, crée ceux de preprod et met à jour
     ceux de prod, qui passent en `APP_ENV=prod` et suivent toujours `main`.
3. Vérifier l'URL attribuée à `tag-prediction-zhang-jade-preprod`. Si Render a ajouté un suffixe (nom déjà pris),
   corriger `API_URL` du site preprod dans `render.yaml` (ou dans le tableau de bord).
4. Attendre les déploiements, puis lancer OAT contre la preprod et consigner les résultats ci-dessous.
5. Consigne 3 (Render dynamique) : changer `DEFAULT_MODEL` en `tags_minilm` sur l'API preprod (*Environment* →
   *Save, rebuild and deploy*), attendre le redéploiement, cliquer « Rafraîchir » sur le site preprod : `tags_minilm`
   est présélectionné. Remettre `tags_tfidf` ensuite.

## Résultats

### dev (docker compose, 18/12/2026, commit e3f6238 + modifications non commitées des tickets 03-07)

`python tests/acceptance/oat.py http://localhost:8000 --expected-env dev --expected-commit e3f6238` : **5/5 PASS**.

| Test | Résultat | Mesure |
|---|---|---|
| OAT-1 | ✅ | 200 en 27,6 s après `docker compose up` (chargement des 3 modèles ; `tags_bert` en erreur, non bloquant, sans torch) |
| OAT-2 | ✅ | `tags_tfidf`, 50 requêtes : p50 41 ms, p95 53 ms |
| OAT-3 | ✅ | 316 Mo (limite du conteneur : 512 Mo) |
| OAT-4 | ✅ | 30/30 réponses attendues |
| OAT-5 | ✅ | tags_tfidf 0,6136 ≥ 0,5 ; churn_example 0,7980 ≥ 0,7 ; tags_minilm 0,6236 ≥ 0,5 |

### preprod (Render, 18/12/2026, commit 488b38f)

Services créés à la main (branche `preprod`, réglages de `render.yaml`), URLs sans suffixe.
`python tests/acceptance/oat.py https://tag-prediction-zhang-jade-preprod.onrender.com --expected-env preprod --expected-commit 488b38f` :
**5/5 PASS** (mesures depuis un poste en France).

| Test | Résultat | Mesure |
|---|---|---|
| OAT-1 | ✅ | 200 en 2,1 s (service déjà réveillé) ; `env=preprod`, `commit=488b38f`, 3 modèles chargés, aucun en erreur |
| OAT-2 | ✅ | `tags_tfidf`, 50 requêtes : p50 208 ms, p95 258 ms |
| OAT-3 | ✅ | 316 Mo sur 512 Mo |
| OAT-4 | ✅ | 30/30 réponses attendues |
| OAT-5 | ✅ | mêmes métriques qu'en dev (modèles identiques) |

**Constat sur la latence.** Le premier passage donnait p50 1 519 ms, p95 1 934 ms (FAIL). La mesure séparée montre
que le temps venait de la connexion et non de l'API :

| Requête | Nouvelle connexion à chaque fois | Connexion gardée ouverte |
|---|---|---|
| `GET /health` | ~2 100 ms | ~190 ms |
| `predict` tags_tfidf / tags_minilm / churn_example | — | 187 / 198 / 190 ms |

Chaque nouvelle connexion refait la poignée de main TLS à travers Cloudflare jusqu'au serveur Render (~2 s) ;
avec une connexion ouverte, il ne reste que l'aller-retour réseau (~190 ms, identique pour `/health` et pour les
modèles : le calcul est négligeable). `oat.py` et le client du site (`app/api_client.py`) utilisent donc une
session `requests` (keep-alive), comme un navigateur.

**Deuxième passage** (18/12/2026, soir, après l'incident Render ci-dessous) : **5/5 PASS**, p50 189 ms, p95 205 ms, 292 Mo.

**Cold start** (services endormis depuis plus de 15 min, premier `GET` mesuré avec `curl`) : API preprod 32 s,
site preprod 23 s, API et site de prod 22-23 s. Le site affiche « Connexion à l'API (son réveil peut prendre jusqu'à
1 min) » pendant ce temps.

**Consigne 3 (Render dynamique) : validée.** `DEFAULT_MODEL` passé de `tags_tfidf` à `tags_minilm` dans le
tableau de bord Render (API preprod, *Save, rebuild and deploy*), sans aucun commit : après le redéploiement,
`/health` renvoie `default_model: tags_minilm`, `/models` le place en tête (`is_default: true`), et le site preprod
le présélectionne après « Rafraîchir ». Valeur remise à `tags_tfidf` ensuite (celle de `render.yaml`).

**Commit attendu et `buildFilter`.** Un commit qui ne touche pas les fichiers de l'API (ici `d482a7d` : `app/`,
tests, doc) ne la reconstruit pas : elle continue de servir le commit de son dernier déploiement (`488b38f`, le
commit de la branche à la création du service), ce qui est le comportement voulu. `--expected-commit` doit donc
viser le commit du dernier déploiement de l'API, pas forcément le dernier commit de la branche : à traiter dans le
workflow CI/CD (ticket 08), par exemple en ne passant `--expected-commit` que si le push touche
`Dockerfile`, `.dockerignore`, `api/`, `src/` ou `models/`. **Résolu au ticket 08** : la preprod est déployée par deploy hook, qui
reconstruit toujours ; l'API sert donc toujours le commit testé (`docs/ci_cd.md`).

**Incident Render (18/12/2026, 17:31 UTC).** « Free services not spinning up and delayed deploys for new free
services » (status.render.com) : pendant plusieurs heures, les 4 services gratuits ont répondu 502
(`x-render-routing: no-deploy`) alors que leurs déploiements étaient verts. C'est une limite du plan gratuit (aucun
engagement de disponibilité), pas un défaut du projet : OAT-1 l'aurait détecté (FAIL après 120 s), et la promotion
en prod aurait été bloquée.

### prod (Render, 19/12/2026) : promotions et rollback (ticket 09)

**Première promotion** (v1 `a87f92c` → v2 `2a7464c`, run Promote 50545185910) : OAT 5/5 et system 6/6 sur la
preprod, pause « Waiting for review », approbation (« UAT 1 à 4 OK en preprod »), `main` avancée par
fast-forward, prod servie ~2 min après les deploy hooks, puis sur la prod : system 6/6, **OAT 5/5** (`env=prod`,
p95 177 ms, 320 Mo).

**Deuxième promotion** (`2a7464c` → `682a50e`, doc seulement, run Promote 50546723323), lancée depuis `main`
(chemin normal) : même déroulé, vert. Pendant le build (~1 min 30), l'ancienne version a continué de répondre :
aucune coupure.

**Rollback (OAT-6) : validé.** Render → API de prod → *Events* → *Rollback* sur le déploiement de `2a7464c` :
`/health.commit` = `2a7464c` dès la première vérification (pas de build, l'image précédente est relancée), puis
`python tests/acceptance/oat.py https://tag-prediction-zhang-jade.onrender.com --expected-env prod --expected-commit 2a7464c` :
**5/5 PASS** (p95 213 ms, 322 Mo). Retour ensuite à la dernière version promue par *Manual Deploy → Deploy latest
commit* (`main` = `682a50e`).
