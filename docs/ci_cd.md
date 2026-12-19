# CI/CD : GitHub Actions et Render

Trois workflows, un par usage, dans `.github/workflows/`. Le setup Python (3.13, cache pip, `requirements-ci.txt`)
est commun : `.github/actions/setup/action.yml`.

```
dev ──PR──> preprod ──PR (ticket 09)──> main
 │            │                           │
 ci.yml       preprod.yml                 ci.yml -> Render prod (checksPass)
              │  1. images Docker + docker compose dans le runner : tests system, OAT, site
              │  2. deploy hooks Render (API + site preprod)
              │  3. attente de /health.commit == commit testé
              │  4. tests system + OAT sur la preprod
              ▲
 retrain.yml ─┘  (dépôt d'un CSV / d'une config sur preprod, lundi, ou à la main)
   train.py -> evaluate.py --promote -> pytest -> commit sur preprod -> appel de preprod.yml
```

## Les workflows

| Fichier | Déclencheurs | Étapes |
|---|---|---|
| `ci.yml` | push sur `dev` et `main` (hors `**.md`, `docs/`, `tickets/`) ; toute PR vers `dev`, `preprod`, `main` | `ruff check .` → `pytest -m unit` → `pytest -m integration` |
| `preprod.yml` | push sur `preprod` (hors doc) ; *Run workflow* sur `preprod` ; `workflow_call` depuis `retrain.yml` (input `ref`) | job `docker` : `docker compose up -d --build --wait`, `pytest -m system --base-url http://localhost:8000`, `oat.py` (mémoire limitée à 512 Mo comme sur Render), santé du site, `docker compose down` ; job `deploy` (environnement GitHub `preprod`) : vérifie que le commit testé est le dernier de `preprod`, appelle les 2 deploy hooks, attend que `/health` renvoie ce commit (15 min au plus), puis `pytest -m system` et `oat.py --expected-env preprod --expected-commit <sha>` sur la preprod |
| `retrain.yml` | push sur `preprod` touchant `data/**` ou `configs/**` ; lundi 6 h UTC ; *Run workflow* (inputs `config`, `dataset`, `collect`, `force`) | `src/retrain_plan.py` dit quoi réentraîner ; pour chaque config : `train.py --config` puis `evaluate.py --config --promote` ; CSV de `data/incoming/` : `python -m src.pipeline` ; `pytest` ; commit de `data/` et `models/` sur `preprod` ; puis `preprod.yml` |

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
4. Validation humaine (UAT, `docs/acceptance_tests.md`), puis promotion en prod (ticket 09).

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
  `retrain.yml` ne sera planifié qu'une fois arrivé sur `main` (ticket 09). Ils sont suspendus après 60 jours sans
  activité sur le dépôt.

## À faire à la main (une seule fois)

### Render : services preprod

Pour chacun des 2 services preprod (`tag-prediction-zhang-jade-preprod`, `tag-prediction-zhang-jade-app-preprod`),
créés à la main au ticket 07 (le Blueprint ne les gère pas encore) :

1. *Settings → Build & Deploy → Auto-Deploy* : **Off** (comme `autoDeployTrigger: "off"` dans `render.yaml`).
2. *Settings → Deploy Hook* : copier l'URL (elle contient une clé secrète : ne pas la publier).

Les services de prod ne changent pas (`checksPass` + `buildFilter`, branche `main`).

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
des déploiements). Ticket 09 : `RENDER_DEPLOY_HOOK_PROD*` et l'environnement `production` avec approbation.

*Settings → Actions → General → Workflow permissions* : laisser « Read repository contents » ; `retrain.yml`
demande lui-même `contents: write` pour commiter sur `preprod`.

### GitHub : règles de branche

*Settings → Rules → Rulesets → New branch ruleset* :

| Branche | Règles |
|---|---|
| `main` | *Restrict deletions*, *Block force pushes*, *Require a pull request before merging* (0 approbation : dépôt à une seule personne ; l'approbation humaine passera par l'environnement `production`, ticket 09), *Require status checks to pass* : `lint et tests` (job de `ci.yml`) |
| `preprod` | *Restrict deletions*, *Block force pushes* |
| `dev` | *Block force pushes* (facultatif) |

Pourquoi pas de PR obligatoire sur `preprod` : le robot de `retrain.yml` (`GITHUB_TOKEN`) y pousse directement le
modèle réentraîné, et ne peut pas passer outre une règle « Require a pull request » sur un dépôt personnel. Exiger
une PR obligerait à fusionner chaque modèle à la main (contraire à la consigne 4) ou à ajouter une GitHub App / une
clé de déploiement autorisée à contourner la règle (plus de configuration pour un gain faible). Les changements de
code arrivent sur `preprod` par PR depuis `dev` (CI requise par convention), les modèles par le robot (après
`pytest`) ; dans les deux cas, rien n'est déployé si les tests Docker de `preprod.yml` échouent.

## Runs de référence

Premiers runs réels (19/12/2026) :

| Workflow | Déclencheur | Run | Résultat |
|---|---|---|---|
| CI | PR #1 `dev` → `preprod` | [50409413218](https://github.com/jadezrx/ZHANG_Jade_poc_tag_prediction/actions/runs/50409413218) | ✅ ruff, unit, integration (1 min 19) ; SonarCloud vert après correction (dépendances verrouillées) |
| Preprod | fusion de la PR #1 dans `preprod` (`[skip retrain]` : Retrain sauté) | [50409923077](https://github.com/jadezrx/ZHANG_Jade_poc_tag_prediction/actions/runs/50409923077) | ✅ runner : system 6/6, OAT 5/5 (p95 4 ms, 322 Mo) ; Render : commit `6a31e44` servi ~1 min 15 après les hooks ; preprod : system 6/6, OAT 5/5 (p95 77 ms, 323 Mo) |
| Retrain | *Run workflow*, `config` = `configs/example_tabular.yaml` | [50410753736](https://github.com/jadezrx/ZHANG_Jade_poc_tag_prediction/actions/runs/50410753736) | ✅ porte franchie (F1 macro 0.7980 = production, tolérance 0.02), commit robot `ee3708f` « churn_example v2 » sur `preprod`, puis preprod.yml appelé : `GET /models/churn_example` en preprod renvoie la version 2 ; 6 min 30 en tout, sans autre action |
