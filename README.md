# POC : prédiction du tag principal d'un post Stack Overflow

**🚀 Application en ligne : https://zhang-jade-tag-prediction.streamlit.app**  
**🔌 API en ligne : https://tag-prediction-zhang-jade.onrender.com/docs**

POC réalisé dans le cadre du cours « From POC to Prod » (EPF). Le vocabulaire du projet est défini dans [`GLOSSARY.md`](GLOSSARY.md).

Deux modèles sont livrés :

- un modèle de **machine learning** : TF-IDF + régression logistique ;
- un modèle de **deep learning** : BERT fine-tuné.

## Structure du dépôt

```
├── data/
│   ├── stackoverflow_posts.csv        # données d'origine du POC
│   ├── incoming/                      # dépôt : un nouveau CSV posé ici déclenche le pipeline
│   ├── added/                         # CSV validés par le pipeline, utilisés à l'entraînement
│   └── rejected/                      # CSV refusés, avec un .errors.txt qui explique pourquoi
├── notebooks/
│   └── poc_tag_prediction.ipynb       # POC complet (exploration, comparaison), exécuté sur Colab (GPU T4)
├── src/
│   ├── config.py                      # chemins, noms des modèles, hyperparamètres
│   ├── data.py                        # chargement, tag principal, top 20, découpe train/val/test
│   ├── train.py                       # script d'entraînement : python -m src.train ml|bert|all
│   ├── collect.py                     # collecte de nouvelles questions (dump Stack Overflow) dans data/incoming/
│   ├── pipeline.py                    # ingestion, réentraînement, champion contre challenger, promotion
│   ├── predict.py                     # TagPredictor (ML) et BertPredictor (BERT) : prédisent le top 3
│   ├── registry.py                    # catalogue des modèles disponibles (ML, et BERT si torch est installé)
│   └── api_client.py                  # ApiPredictor : même interface, mais la prédiction est faite par l'API
├── models/
│   ├── checkpoints/                   # checkpoints de BERT : best.pt, last.pt (ignorés par git)
│   ├── ZHANG_Jade_ml_model.joblib     # modèle ML en service (pipeline scikit-learn)
│   ├── metadata.json                  # version, date, données et scores du modèle ML en service
│   ├── history.csv                    # une ligne par exécution du pipeline
│   ├── ZHANG_Jade_bert_model/         # modèle DL (BERT + tokenizer, poids via Git LFS)
│   ├── top_tags.json                  # les 20 tags, dans l'ordre des classes
│   └── test_results.csv               # métriques sur le jeu de test
├── app/
│   ├── streamlit_app.py               # application Streamlit (un titre ou plusieurs)
│   ├── Dockerfile                     # image Docker du site (Render)
│   └── requirements.txt               # dépendances légères de l'app
├── api/
│   ├── main.py                        # API FastAPI : /health, /tags, /models, /predict, /predict/batch
│   └── requirements.txt               # dépendances légères de l'API, pour l'image Docker
├── tests/
│   ├── test_data.py                   # tag principal, top 20, découpe stratifiée
│   ├── test_predict.py                # 3 tags parmi les 20, probabilités triées
│   ├── test_registry.py               # catalogue des modèles, ML et BERT prédisent
│   ├── test_api.py                    # routes de l'API
│   ├── test_api_client.py             # le client de l'API donne les mêmes résultats que le modèle local
│   └── test_app.py                    # application Streamlit
├── .github/workflows/                 # CI (tests) et réentraînement automatique
├── docs/                              # captures de la démo des checkpoints
├── Dockerfile                         # image Docker de l'API
├── .dockerignore
├── render.yaml                        # déploiement sur Render : l'API et le site
├── GLOSSARY.md
├── requirements.txt                   # tout (notebook, BERT, tests)
└── requirements-ci.txt                # sans torch : CI et pipeline sur GitHub Actions
```

## Problème

À partir du **titre** d'un post Stack Overflow, on prédit son **tag principal**. Le tag principal est le tag de plus petite position du post. Le modèle choisit parmi les **20 tags principaux les plus fréquents**. C'est une classification multi-classe.

## Données

`data/stackoverflow_posts.csv` contient une ligne par couple (post, tag) :

| Chiffre | Valeur |
|---|---|
| Lignes | 9 999 |
| Posts uniques | 4 609 |
| Tags par post | 1 à 5 |
| Tags distincts | 681 |
| Tags principaux distincts | 327, dont 132 qui n'apparaissent que sur un seul post |
| Longueur moyenne d'un titre | ≈ 8 mots |

Les tags principaux sont trop nombreux et trop rares pour être tous appris. On garde donc le **top 20**, ce qui représente environ 71 % des posts (3 271 sur 4 609). Les autres posts sont écartés.

## Démarche

1. **Découpe** : train / val / test en 70 / 15 / 15, stratifiée, seed 42. Les deux modèles utilisent la même découpe, et le jeu de test ne sert qu'une seule fois.
2. **Modèle ML (baseline)** : TF-IDF sur les mots (uni et bigrammes) et sur les caractères (n-grammes de 2 à 5), puis LogisticRegression (`C` ∈ {1, 3, 10, 30}) ou LinearSVC (`C` ∈ {0.1, 0.3, 1}) avec `class_weight="balanced"`. On garde la combinaison qui a le meilleur F1 macro en validation.
3. **Modèle deep learning** : fine-tuning de `bert-base-uncased` (sur Colab, GPU T4) avec `max_length` 32, 10 epochs au maximum et arrêt précoce (patience 4) sur le F1 macro en validation. La perte est pondérée par classe (`balanced`), comme pour le modèle ML. Les autres réglages sont lr 5e-5, batch 32 et AdamW avec warm-up linéaire.
4. **Évaluation** sur le test : F1 macro, accuracy, top-3 accuracy, F1 par tag, matrices de confusion, latence par titre.

## Critère de succès

Le POC est réussi si le **modèle deep learning obtient un F1 macro sur le test supérieur à celui du modèle ML**.

## Résultats

Résultats sur le jeu de test (491 posts), obtenus avec `notebooks/poc_tag_prediction.ipynb` sur Colab :

| Modèle | F1 macro | Accuracy | Top-3 accuracy | Latence par titre |
|---|---|---|---|---|
| ML : TF-IDF + LogReg (`C=3`) | 0.504 | **0.546** | 0.725 | 2.5 ms |
| DL : BERT base fine-tuné | **0.509** | 0.538 | 0.725 | 10.7 ms (GPU) |

**Le critère de succès est atteint de justesse** (+0.005 de F1 macro).

- **Les deux modèles sont en fait à égalité.** L'écart vaut environ un post bien classé de plus sur 491, alors que le bruit d'un seul split est d'environ ±0.03.
- **BERT est meilleur sur les tags proches** : `sql` 0.60 contre 0.44, `mysql` 0.60 contre 0.40, `sql-server` 0.53 contre 0.38, `c++` 0.68 contre 0.56, `ruby-on-rails` 0.83 contre 0.72.
- **Le ML est meilleur** sur `html`, `android` et `jquery`.
- **Aucun des deux ne reconnaît `asp.net-mvc`**, dont les titres se confondent avec ceux d'`asp.net`.
- **BERT a sur-appris après l'epoch 6** : la perte d'entraînement est tombée à 0.16 alors que le F1 sur la validation stagnait à 0.50. Il a atteint ce qu'il peut tirer de 2 289 titres d'environ 8 mots.
- **Le coût est très différent.** BERT est environ 4 fois plus lent, même sur GPU, et pèse 440 Mo, contre quelques Mo pour le modèle ML.

**Limites**

- Les résultats viennent d'un seul split, avec un seul seed.
- La baseline ML changeait selon l'environnement : `C=10` et un F1 macro de 0.512 en local, contre `C=3` et 0.504 sur Colab. La cause est une égalité : `wpf` et `sql-server` ont chacun 52 posts, et l'ordre de `value_counts()` pour ces deux tags dépend de la version de pandas. Les numéros de classe changeaient, donc la découpe stratifiée aussi. `src/data.py` départage maintenant les égalités par ordre alphabétique. `python -m src.train ml` retrouve exactement le modèle de Colab (`C=3`, F1 macro 0.504).
- Plusieurs tags se recouvrent (`c#`, `.net` et `asp.net` ; `sql`, `mysql` et `sql-server`). Le titre seul ne suffit pas à les distinguer.

**Conclusion pour la suite**

Avec ces données, BERT n'apporte pas de gain clair. Pour la mise en production, deux options :

- garder le modèle ML, plus léger et plus rapide ;
- enrichir les données (corps du post, plus d'exemples) pour que BERT fasse vraiment la différence.

## Mise à jour : plus de données, pipeline et automatisation

La conclusion du POC était d'**enrichir les données**. C'est fait, et c'est maintenant automatique.

### Plus de données

`python -m src.collect --n 30000` a ajouté **30 000 questions** (janvier à février 2010), lues dans le dump public de Stack Overflow publié sur Hugging Face (`mikex86/stackoverflow-posts`, licence CC BY-SA). Seules les colonnes utiles sont téléchargées : `Id`, `PostTypeId`, `Title` et `Tags`.

- **Même format** que le CSV d'origine (`post_id, tag_name, tag_position, title`), dans `data/incoming/`.
- **Mêmes posts** : sur les 4 599 posts communs avec le CSV d'origine, le tag principal est identique dans 99 % des cas. L'écart vient des tags modifiés depuis.
- **On prend la suite** : la collecte reprend après le plus grand `post_id` déjà connu, comme si de nouveaux posts venaient d'être publiés. Le résultat est reproductible.
- **Les mêmes 20 tags** arrivent en tête, et on obtient 20 458 posts utilisables de plus, contre 3 271 avant (×7).

L'API Stack Exchange a été écartée : elle limite les appels par IP (300 par jour sans clé), et elle était bloquée depuis cette machine.

### Le pipeline (`python -m src.pipeline`)

1. **Ingestion** : chaque CSV de `data/incoming/` est vérifié. Il faut les colonnes `post_id`, `tag_name`, `tag_position` et `title`, des entiers positifs, aucun titre ni tag vide, et un seul titre par post.
   - Un fichier **valide** est nettoyé, débarrassé des posts déjà connus, puis déplacé dans `data/added/`.
   - Un fichier **invalide** va dans `data/rejected/` avec un `.errors.txt`. Le pipeline continue, puis se termine avec le code 2.
2. **Entraînement d'un challenger** sur toutes les données. Les **20 tags sont figés** (`models/top_tags.json`) : c'est le contrat de l'API.
3. **Comparaison** : champion (modèle en service) contre challenger, en F1 macro sur le **même** jeu de test.
4. **Promotion** seulement si le challenger est meilleur (`--force` pour passer outre). `models/metadata.json` est réécrit et une ligne est ajoutée à `models/history.csv`.

**Découpe stable** : les posts d'origine gardent la découpe du POC, et les posts ajoutés sont répartis selon un hachage de leur `post_id` (70 / 15 / 15). Un post ne change jamais de jeu. Un modèle n'est donc jamais évalué sur des posts qui ont servi à entraîner le précédent.

**Les versions du modèle ML**

| Version | Comment | Posts d'entraînement | F1 macro, test complet | F1 macro, test d'origine (491) | Top-3, test d'origine |
|---|---|---|---|---|---|
| v1 | POC (notebook) | 2 289 | 0.534 (3 593 posts) | 0.504 | 0.725 |
| v2 | `src.pipeline` en local, +30 000 questions | 16 575 | 0.610 (3 593 posts) | 0.536 | 0.819 |
| **v3** | **GitHub Actions**, après l'upload d'un CSV de 2 000 questions | 17 509 | **0.614** (3 811 posts) | **0.537** | 0.805 |

Le **test complet** grandit avec les données. Chaque ligne de `models/history.csv` compare donc le champion et le challenger sur le jeu de test du moment, le même pour les deux. Le **test d'origine** (491 posts) ne change jamais : il sert de repère d'une version à l'autre. Depuis la v2, le modèle ML dépasse BERT sur ce test (0.509). BERT n'a été entraîné que sur les données d'origine.

Seul le F1 macro du test complet décide de la promotion. Les autres scores peuvent baisser légèrement d'une version à l'autre : le top-3 sur le test d'origine est passé de 0.819 à 0.805 en v3.

### Automatisation (GitHub Actions)

| Workflow | Quand | Ce qu'il fait |
|---|---|---|
| `ci.yml` | chaque push et chaque PR | `pytest` (sans torch : les tests de BERT sont sautés) |
| `retrain.yml` | un CSV poussé dans `data/incoming/` sur `main` ; chaque lundi à 6 h UTC ; à la main (*Actions → Retrain → Run workflow*) | collecte (5 000 questions le lundi), pipeline, tests, puis commit de `data/` et `models/` sur `main` |

Le commit du workflow déclenche le redéploiement de l'API et du site par Render (`autoDeploy: true`). On a donc la boucle complète : **nouveau fichier → validation → réentraînement → comparaison → mise en production**.

**Ajouter un fichier** : sur GitHub, ouvrir `data/incoming/`, puis *Add file → Upload files*, et valider sur `main`. En local, c'est la même chose avec `git add data/incoming/mon_fichier.csv`, un commit et un push. Pour tout lancer sans GitHub : `python -m src.pipeline`.

Le fichier doit avoir les colonnes `post_id`, `tag_name`, `tag_position` et `title`, avec une ligne par couple (post, tag), comme `data/stackoverflow_posts.csv`. `python -m src.collect --n 2000 --out-dir <dossier>` produit un fichier prêt à déposer.

**Exemple réel (v3)** :

1. Upload de `so_2132250_2140466.csv` (2 000 questions) dans `data/incoming/` : commit « Add files via upload ».
2. Le workflow Retrain se lance. Le fichier est accepté et déplacé dans `data/added/`, puis le challenger est entraîné (environ 4 min en tout).
3. Le challenger obtient 0.6136 de F1 macro, contre 0.6097 pour le champion v2 : il est promu en **v3**.
4. Les tests passent, puis le robot commite « Pipeline (exécution 2) : données mises à jour, modèle ML en service v3 ».
5. Render redéploie, et l'API répond `{"status": "ok", "model_version": 3}`.

**Suivre une exécution** : onglet *Actions*, workflow *Retrain*. Le résumé du job montre les dernières lignes de `models/history.csv` et, pour un fichier rejeté, la raison du rejet. Un rejet fait échouer le job : le fichier est déplacé dans `data/rejected/` avec un fichier `.errors.txt`, et les autres fichiers sont quand même traités.

**Après un passage du robot**, faire `git pull` avant de travailler en local. Le robot a ajouté un commit sur `main`, et sans ce pull, le prochain push serait refusé.

**Streamlit Cloud** ne recharge pas toujours le nouveau modèle après un commit. L'app garde le catalogue et le modèle en cache (`st.cache_resource`) tant que le processus tourne, et peut donc afficher et utiliser l'ancienne version. Pour la mettre à jour : *Reboot app* sur share.streamlit.io. Le site sur Render n'a pas ce problème : chaque déploiement repart d'un serveur neuf.

**Limites**

- BERT n'est **pas** réentraîné automatiquement : environ 1 h sur le CPU d'un runner, et 440 Mo de poids. Il se réentraîne à la main (`python -m src.train bert`, de préférence sur GPU).
- Chaque promotion ajoute environ 23 Mo de modèle à l'historique git.
- GitHub suspend les workflows planifiés d'un dépôt sans activité pendant 60 jours.
- L'entraînement prend environ 6 min en local et 4 min sur GitHub, et ce temps augmente avec les données.
- L'app sur Streamlit Cloud doit être redémarrée à la main après une nouvelle version (voir plus haut).

## Installation

```bash
git lfs install                 # nécessaire pour récupérer les poids de BERT
git clone https://github.com/jadezrx/ZHANG_Jade_poc_tag_prediction.git
cd ZHANG_Jade_poc_tag_prediction
python -m venv .venv
.venv\Scripts\activate          # Windows (source .venv/bin/activate sous Linux/macOS)
pip install -r requirements.txt
```

## Utiliser les modèles

```python
import json, joblib, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

titles = ["How to parse JSON in Python?"]

# Modèle ML : le pipeline contient la vectorisation TF-IDF
ml_model = joblib.load("models/ZHANG_Jade_ml_model.joblib")
top_tags = json.load(open("models/top_tags.json"))
print([top_tags[i] for i in ml_model.predict(titles)])

# Modèle DL
tokenizer = AutoTokenizer.from_pretrained("models/ZHANG_Jade_bert_model")
bert = AutoModelForSequenceClassification.from_pretrained("models/ZHANG_Jade_bert_model").eval()
with torch.no_grad():
    logits = bert(**tokenizer(titles, padding=True, truncation=True, max_length=32, return_tensors="pt")).logits
print([bert.config.id2label[i] for i in logits.argmax(-1).tolist()])
```

## Réentraîner les modèles (script)

Le code du notebook est repris dans le package `src/`. Le notebook reste le POC (exploration et comparaison des modèles). Les scripts sont la version reproductible :

```bash
python -m src.train ml      # modèle ML, environ 1 min
python -m src.train bert    # BERT, environ 1 h sur CPU, reprend depuis models/checkpoints/ s'il existe
python -m src.train all
```

- **Sorties** : les modèles sont enregistrés directement sous leur nom final dans `models/` (`ZHANG_Jade_ml_model.joblib`, `ZHANG_Jade_bert_model/`), avec `top_tags.json`. Les métriques sur le test sont affichées à la fin.
- **Autre dossier** : l'option `--models-dir` envoie les sorties ailleurs, pour ne pas écraser les modèles livrés.
- **Modèle ML** : seule la régression logistique est retenue (`C` ∈ {1, 3, 10, 30}), car l'API a besoin de probabilités. LinearSVC n'en fournit pas, et elle n'avait pas gagné dans le notebook.

## Checkpoints du modèle deep learning

Le fine-tuning de BERT est long : environ 6 à 7 min par epoch sur CPU. Pour ne pas tout perdre si l'entraînement est coupé (quota Colab, plantage, interruption), la boucle d'entraînement écrit des **checkpoints** dans `models/checkpoints/`. Elle le fait dans le notebook comme dans `python -m src.train bert`.

| Fichier | Écrit quand | Contenu |
|---|---|---|
| `last.pt` | à la fin de **chaque** epoch | poids du modèle, état de l'optimiseur (AdamW) et du scheduler, numéro d'epoch, meilleur F1, compteur d'arrêt précoce, historique |
| `best.pt` | quand le F1 macro en validation **s'améliore** | la même chose, pour la meilleure epoch |

- **Reprise** : si `last.pt` existe, la cellule d'entraînement recharge tout et repart à l'epoch suivante. L'optimiseur et le scheduler sont restaurés, donc le taux d'apprentissage reprend exactement là où il s'était arrêté.
- **Fin de l'entraînement** : le modèle est rechargé depuis `best.pt`, puis sauvegardé au format Hugging Face (`ZHANG_Jade_bert_model/`).
- **Repartir de zéro** : supprimer `models/checkpoints/`.
- **Git** : les checkpoints (environ 1,3 Go chacun, à cause de l'état de l'optimiseur) ne sont pas versionnés. Ils figurent dans le `.gitignore`.

**Démo** (en local, sur CPU) : on lance l'entraînement, on l'interrompt pendant l'epoch 2, puis on relance la même cellule.

Epoch 1 terminée, `best.pt` et `last.pt` écrits :

![Epoch 1 : best.pt sauvegardé](docs/checkpoint_epoch1.png)

Après l'interruption, l'entraînement reprend à l'epoch 2 au lieu de recommencer :

![Reprise à l'epoch 2](docs/checkpoint_reprise.png)

Le F1 de l'epoch 1 (0.022) est faible, et c'est normal. On est encore dans le warm-up : le taux d'apprentissage monte progressivement pendant les 10 premiers % des étapes. Les messages `UNEXPECTED` et `MISSING` de transformers sont attendus aussi. La tête de pré-entraînement de BERT est jetée, et la tête de classification (20 tags) est créée.

## API de prédiction (FastAPI)

Par défaut, l'API sert le **modèle ML en service**, celui que le pipeline a promu en dernier. Depuis la v2, il est meilleur que BERT, environ 4 fois plus rapide et beaucoup plus léger. Le modèle BERT se choisit avec le champ `"model": "bert"` (liste dans `GET /models`). Il n'y apparaît que si torch et transformers sont installés : en local, pas dans l'image Docker.

Lancer depuis la racine du projet :

```bash
uvicorn api.main:app --reload
```

Puis ouvrir **http://127.0.0.1:8000/docs** pour tester les routes dans le navigateur.

| Route | Entrée | Sortie |
|---|---|---|
| `GET /health` | — | `{"status": "ok", "model_version": 3}` |
| `GET /tags` | — | la liste des 20 tags reconnus |
| `GET /models` | — | les modèles disponibles : clé, nom, description, métriques de test, version, date d'entraînement, nombre de posts d'entraînement et de test |
| `POST /predict` (single) | `{"title": "How to parse JSON in Python?"}`, et en option `"model": "bert"` | le titre et ses 3 tags les plus probables, avec leur probabilité |
| `POST /predict/batch` | `{"titles": ["…", "…"]}` (1 à 100 titres), et en option `"model"` | `{"results": [...]}`, un résultat par titre, dans le même ordre |

Un titre vide ou un batch vide renvoie une erreur `422`, un modèle inconnu une erreur `404`.

Exemple de réponse de `/predict` :

```json
{"title": "How to parse JSON in Python?",
 "tags": [{"tag": "python", "proba": 0.969}, {"tag": "iphone", "proba": 0.004}, {"tag": "javascript", "proba": 0.004}]}
```

## Docker et déploiement sur Render

Deux services sont déployés sur Render, chacun avec son image Docker :

| Service | Image | URL |
|---|---|---|
| **API** FastAPI | `Dockerfile` | https://tag-prediction-zhang-jade.onrender.com/docs |
| **Site** Streamlit | `app/Dockerfile` | https://tag-prediction-zhang-jade-app.onrender.com |

Le site ne charge pas le modèle : il envoie les titres à l'API (variable d'environnement `API_URL`, définie dans `render.yaml`). C'est une architecture en micro-services : on peut mettre à jour le modèle (l'API) sans toucher au site, et inversement. Sans `API_URL` (en local, sur Streamlit Cloud, dans les tests), le site charge le modèle lui-même.

### API

L'API est déployée sur Render : **https://tag-prediction-zhang-jade.onrender.com/docs**

Elle est empaquetée dans une image Docker. L'image contient seulement `src/`, `api/` et le modèle ML, avec les dépendances de `api/requirements.txt` : pas de torch, pas de BERT, pas de données.

```bash
docker build -t tag-prediction-api .
docker run -p 8000:8000 tag-prediction-api
```

Puis ouvrir http://localhost:8000/docs.

### Site

```bash
docker build -f app/Dockerfile -t tag-prediction-app .
docker run -p 8501:8501 -e API_URL=https://tag-prediction-zhang-jade.onrender.com tag-prediction-app
```

Puis ouvrir http://localhost:8501. Sans `-e API_URL=...`, le site utilise le modèle ML inclus dans l'image.

### Render

*New → Blueprint*, puis choisir le dépôt. Render lit `render.yaml` et crée les deux services, sur le plan gratuit. Il vérifie qu'ils tournent grâce à `/health` (API) et `/_stcore/health` (site). Le port est fourni par Render dans la variable `PORT`.

Sur le plan gratuit, chaque service s'endort après environ 15 min sans requête. La requête suivante prend alors 30 à 60 s, le temps qu'il redémarre. Si les deux dorment, le premier chargement du site peut prendre jusqu'à 2 min.

## Application Streamlit

L'application propose les mêmes modèles que l'API, via `src/registry.py`. Elle est déployée sur Streamlit Community Cloud : **https://zhang-jade-tag-prediction.streamlit.app**

Pour la lancer en local :

```bash
streamlit run app/streamlit_app.py
```

L'application s'ouvre sur http://localhost:8501 et propose deux onglets :

- **Un titre** : les 3 tags les plus probables, avec leur probabilité ;
- **Plusieurs titres** : un titre par ligne, ou un CSV avec une colonne `title` (jusqu'à 100 titres). Le résultat s'affiche dans un tableau téléchargeable en CSV.

Le **modèle** se choisit dans la barre latérale, qui affiche sa description et ses scores sur le jeu de test. Ce sont les deux modèles du notebook :

| Modèle | Où |
|---|---|
| ML : TF-IDF mots + caractères, régression logistique | partout (par défaut) |
| BERT : `bert-base-uncased` fine-tuné | en local, si torch et transformers sont installés |

BERT n'est pas en ligne : le plan gratuit de Render n'a que 512 Mo de RAM, moins que torch et bert-base réunis, et `app/requirements.txt` reste léger pour Streamlit Cloud.

**Déploiement sur Streamlit Community Cloud** : *Create app*, choisir le dépôt et la branche `main`, puis indiquer `app/streamlit_app.py` comme fichier principal (*Main file path*). Streamlit Cloud installe `app/requirements.txt`, car ce fichier est à côté de l'app. Ce fichier est léger, sans torch ni transformers.

## Tests

```bash
python -m pytest -v
```

| Fichier | Ce qui est vérifié |
|---|---|
| `tests/test_data.py` | tag principal (plus petite position, même sans position 0) ; top 20 trié par fréquence ; découpe 70/15/15 disjointe, stratifiée et reproductible ; ordre des tags identique à celui du modèle livré |
| `tests/test_predict.py` | 3 tags distincts parmi les 20 ; probabilités entre 0 et 1, triées ; batch identique au single |
| `tests/test_registry.py` | catalogue des modèles (ML livré en premier, métriques) ; chaque modèle prédit `python` sur un titre évident |
| `tests/test_api.py` | les routes `/health`, `/tags`, `/models`, `/predict` et `/predict/batch` ; choix du modèle ; erreurs 422 et 404 |
| `tests/test_api_client.py` | le client de l'API (utilisé par le site sur Render) donne les mêmes tags que le modèle chargé en local |
| `tests/test_app.py` | l'app démarre ; prédiction d'un titre et de plusieurs titres ; choix du modèle |

## Relancer le POC

Les résultats ci-dessus viennent d'une exécution sur **Google Colab avec un GPU T4**. Sur CPU, le fine-tuning de BERT prend environ 1 h. Grâce aux checkpoints, il peut être fait en plusieurs fois.

- **En local** (configuration actuelle) : les chemins pointent vers `../data/` et `../models/`. Ouvrir le notebook avec le kernel `.venv` et exécuter les cellules.
- **Sur Colab** : décommenter la cellule `drive.mount`, déposer `stackoverflow_posts.csv` dans `MyDrive/Colab Notebooks/`, adapter `DATA_PATH` et `MODELS_DIR` en conséquence, puis choisir un runtime GPU.

Pour réentraîner les modèles, préférer `python -m src.train` (voir plus haut). Le notebook garde l'ancien départage des égalités de `value_counts()`, donc ses résultats peuvent varier selon la version de pandas.

⚠️ La cellule de sauvegarde (section 8) écrase `top_tags.json` et `test_results.csv`. Ne l'exécuter qu'après un entraînement complet.

Le notebook sauvegarde les modèles sous les noms `ml_model.joblib` et `dl_model/`. Les fichiers livrés ont été renommés avec le nom de l'autrice.

## Vers la production (prochaine étape)

- ✅ Checkpoints pour l'entraînement du modèle deep learning
- ✅ API FastAPI : `/predict` (single) et `/predict/batch`, avec des tests
- ✅ Code sorti du notebook dans le package `src/` (`data`, `train`, `predict`), réutilisé par l'API
- ✅ Script d'entraînement reproductible : `python -m src.train`
- ✅ Tests pytest : données, prédiction, API
- ✅ Application Streamlit (`app/streamlit_app.py`), qui réutilise `src/predict.py`
- ✅ Déploiement sur Streamlit Community Cloud : https://zhang-jade-tag-prediction.streamlit.app
- ✅ API déployée sur Render (Docker) : https://tag-prediction-zhang-jade.onrender.com/docs
- ✅ Choix du modèle dans l'app et l'API (ML partout, BERT en local)
- ✅ Site déployé sur Render (Docker), qui appelle l'API : https://tag-prediction-zhang-jade-app.onrender.com
- ✅ Plus de données : +30 000 questions (`src/collect.py`), modèle ML v2
- ✅ Pipeline : dépôt d'un fichier, validation, réentraînement, champion contre challenger (`src/pipeline.py`)
- ✅ Version du modèle exposée par l'API (`/health`, `/models`) et affichée dans le site
- ✅ GitHub Actions : tests à chaque push, réentraînement automatique et redéploiement
- ✅ Boucle complète testée sur GitHub : upload d'un CSV, puis modèle v3 en ligne sur Render
