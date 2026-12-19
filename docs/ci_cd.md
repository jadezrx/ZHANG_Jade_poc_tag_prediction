# CI/CD : GitHub Actions et Render

Quatre workflows, un par usage, dans `.github/workflows/`. Le setup Python (3.13, cache pip, `requirements-ci.txt`)
est commun : `.github/actions/setup/action.yml`.

```
dev ──PR──> preprod ──────── promote.yml (à la main) ────────> main
 │            │               1. OAT + system sur la preprod      │
 ci.yml       preprod.yml     2. ⏸ approbation (environnement     ci.yml (contrôle)
              │                  production, après l'UAT)
              │               3. fast-forward de main, deploy hooks Render prod
              │               4. attente de /health.commit, system + OAT sur la prod
              │  1. images Docker + docker compose dans le runner : tests system, OAT, site
              │  2. deploy hooks Render (API + site preprod)
              │  3. attente de /health.commit == commit testé
              │  4. tests system + OAT sur la preprod
              ▲
 retrain.yml ─┘  (dépôt d'un CSV / d'une config sur preprod, lundi, ou à la main)
   train.py -> evaluate.py --promote -> pytest -> commit sur preprod -> appel de preprod.yml
```

`main` ne reçoit jamais de commit propre : elle avance par fast-forward jusqu'à un commit de `preprod` déjà
déployé et testé en preprod. La prod sert donc exactement le code et les modèles validés en preprod.

## Les workflows

| Fichier | Déclencheurs | Étapes |
|---|---|---|
| `ci.yml` | push sur `dev` et `main` (hors `**.md`, `docs/`, `tickets/`) ; toute PR vers `dev`, `preprod`, `main` | `ruff check .` → `pytest -m unit` → `pytest -m integration` |
| `preprod.yml` | push sur `preprod` (hors doc) ; *Run workflow* sur `preprod` ; `workflow_call` depuis `retrain.yml` (input `ref`) | job `docker` : `docker compose up -d --build --wait`, `pytest -m system --base-url http://localhost:8000`, `oat.py` (mémoire limitée à 512 Mo comme sur Render), santé du site, `docker compose down` ; job `deploy` (environnement GitHub `preprod`) : vérifie que le commit testé est le dernier de `preprod`, appelle les 2 deploy hooks, attend que `/health` renvoie ce commit (15 min au plus), puis `pytest -m system` et `oat.py --expected-env preprod --expected-commit <sha>` sur la preprod |
| `retrain.yml` | push sur `preprod` touchant `data/**` ou `configs/**` ; lundi 6 h UTC ; *Run workflow* (inputs `config`, `dataset`, `collect`, `force`) | `src/retrain_plan.py` dit quoi réentraîner ; pour chaque config : `train.py --config` puis `evaluate.py --config --promote` ; CSV de `data/incoming/` : `python -m src.pipeline` ; `pytest` ; commit de `data/` et `models/` sur `preprod` ; puis `preprod.yml` |
| `promote.yml` | *Run workflow* seulement (input `sha` facultatif, défaut : tête de `preprod`) | job `checks` : le commit est sur `preprod`, `main` en est un ancêtre (fast-forward possible), la preprod le sert, `oat.py` et `pytest -m system` y sont verts ; job `deploy-prod` (environnement `production`, **reviewer requis**) : pause « Waiting for review », puis `git push <sha>:main`, deploy hooks prod, attente de `/health.commit` (15 min), `pytest -m system`, `oat.py --expected-env prod`, santé du site |

### Ce que `retrain.yml` réentraîne

`src/retrain_plan.py` compare le push au commit précédent (`git diff --name-only`) et lit toutes les configs :

| Fichier poussé | Effet |
|---|---|
| `configs/<x>.yaml` ajoutée ou modifiée | réentraînement de cette config |
| un CSV listé dans le champ `dataset` d'une config (motifs `*` compris) | réentraînement de cette config |
| `data/incoming/*.csv` (format Stack Overflow) | pipeline : validation, rangement dans `data/added/`, champion contre challenger de `tags_tfidf` |
| autre chose | rien |

Lancement à la main : `config` vide = pipeline seul (comme le lundi) ; sinon la ou les configs données, avec
`dataset` pour remplacer leurs CSV. Un modèle refusé par la porte qualité n'est pas commité, le job échoue (pour
qu'on le voie) mais les autres modèles promus du même run sont commités et déployés. Une config de type BERT
(`minilm`, `distilbert`) fait installer torch (CPU) : c'est long (de l'ordre d'une heure sur le runner, limite du
job 90 min) ; il vaut mieux l'entraîner en local et pousser `models/tags_minilm/`.

`[skip retrain]` dans le message d'un commit poussé sur `preprod` (ou de la fusion d'une PR) : rien n'est
réentraîné, `preprod.yml` tourne quand même. À utiliser quand une config change sans que le modèle doive changer
(commentaire, nouveau champ facultatif).

### Ajouter un dataset

Sans rien installer, depuis GitHub :

1. Écrire la config (copie de `configs/example_tabular.yaml` ou `configs/stackoverflow_tfidf.yaml`), avec
   `dataset: data/datasets/<fichier>.csv` ; voir le tableau des clés dans le README.
2. Branche `preprod` → *Add file → Upload files* : le CSV dans `data/datasets/` et la config dans `configs/`,
   en un seul commit.
3. Le workflow Retrain entraîne, applique la porte qualité, commite `models/<name>/` sur `preprod` et lance
   `preprod.yml` : le modèle est servi en preprod et apparaît dans le site de preprod (formulaire généré par l'API).
4. Validation humaine (UAT, `docs/acceptance_tests.md`), puis promotion en prod (`promote.yml`, section « Production »).

Variante : *Actions → Retrain → Run workflow*, branche `preprod`, `config` = `configs/<x>.yaml`.

## Pièges

- **Un push fait avec `GITHUB_TOKEN` ne déclenche aucun workflow.** Le commit de `retrain.yml` sur `preprod` ne
  lance donc ni `preprod.yml` ni `ci.yml` : `retrain.yml` appelle `preprod.yml` en job suivant (`workflow_call`,
  avec le SHA du commit en input `ref`), et a déjà lancé `pytest` sur le résultat avant de commiter.
- **`checksPass` et un workflow qui attend Render.** Avec `autoDeployTrigger: checksPass`, Render attend que tous les
  checks du commit soient verts. Or le job `deploy` de `preprod.yml` est un check de ce commit et attend Render :
  blocage. Les services preprod ont donc l'auto-deploy coupé et sont déployés par deploy hook, après les tests
  Docker. Bonus : le hook reconstruit toujours, donc `--expected-commit` vise toujours le commit testé (le problème
  du `buildFilter` noté au ticket 07 disparaît en preprod).
- **Le deploy hook déploie le dernier commit de la branche**, pas un commit choisi : le job `deploy` vérifie d'abord
  que le commit testé est bien la tête de `preprod`, et `concurrency: preprod` évite deux déploiements simultanés.
- **Check requis et `paths-ignore`.** Un check requis qui ne tourne pas (PR ne touchant que la doc) reste
  « Expected » et bloque la fusion : `ci.yml` n'a donc pas de `paths-ignore` sur les PR, seulement sur les push.
- **Workflows planifiés** : GitHub lit le cron dans le fichier de la branche par défaut (`main`) ; le nouveau
  `retrain.yml` n'est planifié qu'une fois arrivé sur `main` (première promotion). Ils sont suspendus après 60 jours
  sans activité sur le dépôt.
- **`GITHUB_TOKEN` ne peut pas pousser sur `main`** : le ruleset de `main` exige une PR et le check `lint et tests`,
  et le robot Actions ne peut pas figurer dans la liste de contournement d'un dépôt personnel. `promote.yml` pousse
  donc avec une **clé de déploiement** (secret `PROMOTE_DEPLOY_KEY`), ajoutée au contournement du ruleset
  (*Bypass list → Deploy keys*). Choisie plutôt qu'un jeton personnel (PAT) : elle ne donne accès qu'à ce dépôt,
  n'expire pas et n'agit pas au nom de la personne. Un push fait avec cette clé déclenche les workflows : `ci.yml`
  tourne sur `main` après chaque promotion (contrôle, il ne déploie rien).
- **Pourquoi un fast-forward et pas une PR `preprod` → `main`** : GitHub fusionne une PR avec un nouveau commit
  (fusion, squash ou rebase réécrit), qui n'a jamais été testé en preprod ; et `main` divergerait de `preprod`.
  Avec `git push <sha>:main` (sans `--force`), `main` pointe sur le commit même qui a été servi et testé en preprod,
  et GitHub refuse le push si ce n'est pas un fast-forward.
- **Le bouton *Run workflow* n'apparaît que pour un workflow présent sur la branche par défaut** (`main`). Pour la
  première promotion, `promote.yml` n'est encore que sur `preprod` : voir « Première promotion » ci-dessous.
- **Les secrets de la prod sont des secrets de l'environnement `production`** : un job ne les lit qu'une fois
  l'approbation donnée. Un workflow modifié sur une branche ne peut donc ni pousser sur `main` ni déployer la prod
  sans cette approbation.

## À faire à la main (une seule fois)

### Render : services preprod

Pour chacun des 2 services preprod (`tag-prediction-zhang-jade-preprod`, `tag-prediction-zhang-jade-app-preprod`),
créés à la main au ticket 07 (le Blueprint ne les gère pas encore) :

1. *Settings → Build & Deploy → Auto-Deploy* : **Off** (comme `autoDeployTrigger: "off"` dans `render.yaml`).
2. *Settings → Deploy Hook* : copier l'URL (elle contient une clé secrète : ne pas la publier).

Les services de prod : voir « Production » ci-dessous.

### GitHub : secrets et variables

*Settings → Secrets and variables → Actions* :

| Nom | Type | Valeur | Utilisé par |
|---|---|---|---|
| `RENDER_DEPLOY_HOOK_PREPROD_API` | secret | deploy hook de `tag-prediction-zhang-jade-preprod` | `preprod.yml` |
| `RENDER_DEPLOY_HOOK_PREPROD_APP` | secret | deploy hook de `tag-prediction-zhang-jade-app-preprod` | `preprod.yml` |
| `PREPROD_API_URL` | variable (facultative) | défaut : `https://tag-prediction-zhang-jade-preprod.onrender.com` | `preprod.yml` |
| `PREPROD_APP_URL` | variable (facultative) | défaut : `https://tag-prediction-zhang-jade-app-preprod.onrender.com` | `preprod.yml` |

`RELOAD_TOKEN` n'est pas utilisé par les workflows (chaque déploiement reconstruit l'image avec `models/`).
L'environnement GitHub `preprod` est créé automatiquement au premier run (il affiche l'URL du site et l'historique
des déploiements). Prod : voir « Production » ci-dessous.

*Settings → Actions → General → Workflow permissions* : laisser « Read repository contents » ; `retrain.yml`
demande lui-même `contents: write` pour commiter sur `preprod`.

### GitHub : règles de branche

*Settings → Rules → Rulesets → New branch ruleset* :

| Branche | Règles |
|---|---|
| `main` | *Restrict deletions*, *Block force pushes*, *Require a pull request before merging* (0 approbation : dépôt à une seule personne ; l'approbation humaine passe par l'environnement `production`), *Require status checks to pass* : `lint et tests` (job de `ci.yml`) ; *Bypass list* : **Deploy keys** (*Always allow*), pour `promote.yml` |
| `preprod` | *Restrict deletions*, *Block force pushes* |
| `dev` | *Block force pushes* (facultatif) |

Pourquoi pas de PR obligatoire sur `preprod` : le robot de `retrain.yml` (`GITHUB_TOKEN`) y pousse directement le
modèle réentraîné, et ne peut pas passer outre une règle « Require a pull request » sur un dépôt personnel. Exiger
une PR obligerait à fusionner chaque modèle à la main (contraire à la consigne 4) ou à ajouter une GitHub App / une
clé de déploiement autorisée à contourner la règle (plus de configuration pour un gain faible). Les changements de
code arrivent sur `preprod` par PR depuis `dev` (CI requise par convention), les modèles par le robot (après
`pytest`) ; dans les deux cas, rien n'est déployé si les tests Docker de `preprod.yml` échouent.

## Production : `promote.yml`

### Réglages (une seule fois, à la main)

**Render, Blueprint** : les 2 services de prod appartiennent au Blueprint « tag prediction api » (lié à `main`,
créé pour la v1). Son *Auto Sync* est sur **No** : sinon, à la première promotion, Render appliquerait le
`render.yaml` à 4 services et tenterait de créer les 2 services preprod, qui existent déjà hors de ce Blueprint
(doublons avec suffixe ou échec). `render.yaml` reste la description de référence des 4 services ; les réglages
sont reportés à la main dans le tableau de bord. Ne pas supprimer le Blueprint (Render proposerait de supprimer
ses services, donc la prod).

**Render**, pour chacun des 2 services de prod (`tag-prediction-zhang-jade`, `tag-prediction-zhang-jade-app`) :

1. *Settings → Build & Deploy → Auto-Deploy* : **Off** (comme `autoDeployTrigger: "off"` dans `render.yaml`) : la
   prod ne bouge plus que par `promote.yml`.
2. *Settings → Deploy Hook* : copier l'URL.
3. API seulement, *Environment* : `APP_ENV=prod`, `DEFAULT_MODEL=tags_tfidf`, `RELOAD_TOKEN` (*Generate*) ; ces
   variables n'existaient pas en v1 (sans `APP_ENV`, `/health` dirait `dev` et OAT-1 échouerait). Le site garde
   `API_URL=https://tag-prediction-zhang-jade.onrender.com`.

**Clé de déploiement** (en local, Git Bash) :

```bash
ssh-keygen -t ed25519 -N "" -C promote.yml -f promote_key   # promote_key (privée) et promote_key.pub
```

*Settings → Deploy keys → Add deploy key* : titre `promote.yml`, contenu de `promote_key.pub`, **Allow write access**.
Puis supprimer les deux fichiers une fois la clé privée copiée dans le secret ci-dessous.

**Environnement GitHub** : *Settings → Environments → New environment* `production` :

| Réglage | Valeur |
|---|---|
| *Required reviewers* | `jadezrx` ; laisser *Prevent self-review* décoché (dépôt à une seule personne : celle qui lance la promotion l'approuve) |
| *Deployment branches and tags* | *Selected branches* : `main` (le workflow lancé depuis `main` est celui qui a déjà été promu, donc relu) ; ajouter `preprod` le temps de la première promotion seulement |
| *Environment secrets* | `PROMOTE_DEPLOY_KEY` (contenu de `promote_key`), `RENDER_DEPLOY_HOOK_PROD_API`, `RENDER_DEPLOY_HOOK_PROD_APP` |
| *Environment variables* (facultatives) | `PROD_API_URL`, `PROD_APP_URL` (défauts : les URLs de la v1) |

**Ruleset de `main`** : *Bypass list → Add bypass → Deploy keys → Always allow* (tableau des règles ci-dessus).

**Streamlit Cloud** (vitrine, suit `main`) : *Settings → Secrets* :
`API_URL = "https://tag-prediction-zhang-jade.onrender.com"`, sinon le site v2 affiche « API_URL n'est pas définie ».

### Promouvoir

1. Le commit est en preprod : `preprod.yml` vert, UAT faits sur le site de preprod (`docs/acceptance_tests.md`).
2. *Actions → Promote → Run workflow*, branche `main`, `sha` vide (tête de `preprod`).
3. Le job `checks` relance OAT et tests system sur la preprod ; le job `deploy-prod` s'arrête sur
   « Waiting for review ».
4. *Review deployments* → cocher `production` → commentaire (ex. « UAT 1 à 4 OK ») → **Approve and deploy**.
   *Reject* : rien ne change, la version reste en preprod.
5. Le job avance `main`, déploie, attend `/health.commit == sha` puis lance system + OAT sur la prod.
   L'onglet *Environments → production* garde l'historique : commit, approbateur, date.

**Première promotion** : `promote.yml` n'est pas encore sur `main`, et GitHub refuse de le lancer à la main
(`gh workflow run promote.yml --ref preprod` : « HTTP 404: workflow promote.yml not found on the default branch »).
Le temps de lancer le run, `preprod` devient la branche par défaut, puis `main` le redevient :
`gh repo edit --default-branch preprod && gh workflow run promote.yml --ref preprod; gh repo edit --default-branch main`
(`preprod` est autorisée temporairement dans l'environnement). Cette promotion apporte `promote.yml` sur `main` ;
retirer ensuite `preprod` des branches autorisées de l'environnement.

### Rollback

`main` ne recule jamais (pas de force push) : deux façons de revenir en arrière, détaillées dans
`docs/acceptance_tests.md` (OAT-6).

1. **Render *Rollback*** (immédiat, sans build) : sur chaque service, *Events* → déploiement précédent → *Rollback*.
   L'auto-deploy étant coupé, rien ne redéploie la version fautive avant la prochaine promotion.
2. **`git revert`** du commit fautif sur `dev` → PR vers `preprod` → `preprod.yml` → UAT → `promote.yml`. Plus lent,
   mais durable : `main` contient alors la correction.

Vérification dans les deux cas : `/health.commit` = commit attendu, puis
`python tests/acceptance/oat.py https://tag-prediction-zhang-jade.onrender.com --expected-env prod --expected-commit <sha>`.

## Runs de référence

Premiers runs réels (19/12/2026) :

| Workflow | Déclencheur | Run | Résultat |
|---|---|---|---|
| CI | PR #1 `dev` → `preprod` | [50409413218](https://github.com/jadezrx/ZHANG_Jade_poc_tag_prediction/actions/runs/50409413218) | ✅ ruff, unit, integration (1 min 19) ; SonarCloud vert après correction (dépendances verrouillées) |
| Preprod | fusion de la PR #1 dans `preprod` (`[skip retrain]` : Retrain sauté) | [50409923077](https://github.com/jadezrx/ZHANG_Jade_poc_tag_prediction/actions/runs/50409923077) | ✅ runner : system 6/6, OAT 5/5 (p95 4 ms, 322 Mo) ; Render : commit `6a31e44` servi ~1 min 15 après les hooks ; preprod : system 6/6, OAT 5/5 (p95 77 ms, 323 Mo) |
| Retrain | *Run workflow*, `config` = `configs/example_tabular.yaml` | [50410753736](https://github.com/jadezrx/ZHANG_Jade_poc_tag_prediction/actions/runs/50410753736) | ✅ porte franchie (F1 macro 0.7980 = production, tolérance 0.02), commit robot `ee3708f` « churn_example v2 » sur `preprod`, puis preprod.yml appelé : `GET /models/churn_example` en preprod renvoie la version 2 ; 6 min 30 en tout, sans autre action |
| CI | PR #2 `dev` → `preprod` (ticket 09) | [50543688364](https://github.com/jadezrx/ZHANG_Jade_poc_tag_prediction/actions/runs/50543688364) | ✅ ruff, unit, integration ; SonarCloud vert |
| Preprod | fusion de la PR #2 dans `preprod` | [50544236659](https://github.com/jadezrx/ZHANG_Jade_poc_tag_prediction/actions/runs/50544236659) | ✅ runner puis Render : la preprod sert `2a7464c`, system + OAT verts |
| Promote | première promotion (v1 → v2), lancée depuis `preprod` (branche par défaut basculée le temps du lancement) | [50545185910](https://github.com/jadezrx/ZHANG_Jade_poc_tag_prediction/actions/runs/50545185910) | ✅ `checks` : OAT 5/5 sur la preprod (p95 100 ms, 321 Mo), system 6/6 ; pause « Waiting for review », approuvé par `jadezrx` (« UAT 1 à 4 OK en preprod ») ; `main` avancée de `a87f92c` à `2a7464c` (« Bypassed rule violations » : clé de déploiement) ; prod servie ~2 min après les hooks ; system 6/6, OAT 5/5 sur la prod (`env=prod`, p95 177 ms, 320 Mo) |
| CI | push de la promotion sur `main` (clé de déploiement) | [50545549179](https://github.com/jadezrx/ZHANG_Jade_poc_tag_prediction/actions/runs/50545549179) | ✅ contrôle sur `main` |
| Promote | deuxième promotion (`2a7464c` → `682a50e`, doc seulement), lancée depuis `main` | [50546723323](https://github.com/jadezrx/ZHANG_Jade_poc_tag_prediction/actions/runs/50546723323) | ✅ même déroulé ; l'ancienne version répond pendant le build (pas de coupure) ; system 6/6, OAT 5/5 sur la prod. Puis rollback Render testé (`docs/acceptance_tests.md`) |

Après la première promotion, `preprod` a été retirée des branches autorisées de l'environnement `production` :
les promotions suivantes se lancent depuis `main` (*Actions → Promote → Run workflow*).
