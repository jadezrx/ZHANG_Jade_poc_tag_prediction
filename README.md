# POC : prédiction du tag principal d'un post Stack Overflow

POC réalisé dans le cadre du cours « From POC to Prod » (EPF). Le vocabulaire du projet est défini dans [`GLOSSARY.md`](GLOSSARY.md).

Deux modèles sont livrés :

- un modèle de **machine learning** : TF-IDF + régression logistique ;
- un modèle de **deep learning** : BERT fine-tuné.

## Structure du dépôt

```
├── data/
│   └── stackoverflow_posts.csv        # données brutes
├── notebooks/
│   └── poc_tag_prediction.ipynb       # POC complet, exécuté sur Colab (GPU T4)
├── models/
│   ├── ZHANG_Jade_ml_model.joblib     # modèle ML (pipeline scikit-learn)
│   ├── ZHANG_Jade_bert_model/         # modèle DL (BERT + tokenizer, poids via Git LFS)
│   ├── top_tags.json                  # les 20 tags, dans l'ordre des classes
│   └── test_results.csv               # métriques sur le jeu de test
├── GLOSSARY.md
└── requirements.txt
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
- La baseline ML change un peu selon l'environnement : `C=10` et un F1 macro de 0.512 en local, `C=3` et 0.504 sur Colab. L'écart vient probablement des versions de scikit-learn ou de numpy. Le modèle livré est celui de Colab, entraîné avec scikit-learn 1.6.1, la version fixée dans `requirements.txt`.
- Plusieurs tags se recouvrent (`c#`, `.net` et `asp.net` ; `sql`, `mysql` et `sql-server`). Le titre seul ne suffit pas à les distinguer.

**Conclusion pour la suite**

Avec ces données, BERT n'apporte pas de gain clair. Pour la mise en production, deux options :

- garder le modèle ML, plus léger et plus rapide ;
- enrichir les données (corps du post, plus d'exemples) pour que BERT fasse vraiment la différence.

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

## Relancer le POC

Le notebook a été exécuté sur **Google Colab avec un GPU T4**. Sur CPU, le fine-tuning de BERT prend environ 1 h.

- **Sur Colab** : déposer `stackoverflow_posts.csv` dans `MyDrive/Colab Notebooks/`, choisir un runtime GPU, puis tout exécuter. La première cellule monte le Drive.
- **En local** : ignorer la cellule `drive.mount`, puis remplacer dans la configuration :
  - `DATA_PATH` par `Path("../data/stackoverflow_posts.csv")` ;
  - `MODELS_DIR` par `Path("../models")`.

Le notebook sauvegarde les modèles sous les noms `ml_model.joblib` et `dl_model/`. Les fichiers livrés ont été renommés avec le nom de l'autrice.

## Vers la production (prochaine étape)

- Découper le notebook en package (`data`, `features`, `train`, `predict`) et écrire des tests
- Faire un script d'entraînement reproductible
- Exposer le modèle en micro-service : une API `/predict` qui renvoie le top 3 des tags
