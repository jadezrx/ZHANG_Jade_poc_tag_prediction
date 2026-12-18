# White box : comportement du modèle texte livré (models/tags_tfidf), chargé par son prédicteur.
"""Tests de comportement du modèle : invariances, cas évidents, budget (taille, probabilités).

Ils ne mesurent pas la qualité globale (c'est le rôle des métriques de metadata.json), mais détectent une régression
grossière : un modèle réentraîné qui casserait des cas évidents, ou deviendrait trop lourd pour Render.
"""
from pathlib import Path

import numpy as np
import pytest

from src.config import MODELS_DIR
from src.metadata import read_metadata
from src.predictors import create_predictor

MODEL_DIR: Path = MODELS_DIR / "tags_tfidf"
MAX_SIZE_MB = 100                   # budget : l'image tourne sur 512 Mo de RAM


@pytest.fixture(scope="module")
def predictor():
    meta = read_metadata(MODEL_DIR)
    predictor = create_predictor(MODEL_DIR, meta)
    predictor.load()
    return predictor


def top1(predictor, titles: list[str]) -> list[str]:
    return [top[0][0] for top in predictor.predict([{"title": t} for t in titles], top_k=1)]


# ---------------------------------------------------------------- invariances

TITLES = [
    "How to parse JSON in Python",
    "Android RecyclerView not showing items",
    "SELECT with JOIN in MySQL",
    "How do I center a div with CSS and HTML",
    "Convert string to int in C#",
]


@pytest.mark.parametrize("variant", [str.lower, str.upper, lambda t: t + "?", lambda t: t + " ?"],
                         ids=["minuscules", "majuscules", "point d'interrogation", "espace + ?"])
def test_case_and_final_punctuation_do_not_change_top1(predictor, variant):
    assert top1(predictor, [variant(t) for t in TITLES]) == top1(predictor, TITLES)


# ---------------------------------------------------------------- fonctionnalité minimale

@pytest.mark.parametrize("title, expected", [
    ("How to parse JSON in Python?", {"python"}),
    ("SELECT with JOIN in MySQL", {"sql", "mysql"}),
    ("Android RecyclerView not showing", {"android"}),
    ("jQuery click event not firing", {"jquery", "javascript"}),
    ("std::vector iterator invalidated after push_back", {"c++"}),
    ("Rails migration add column", {"ruby-on-rails"}),
])
def test_obvious_titles_have_expected_tag_in_top3(predictor, title, expected):
    top3 = {label for label, _ in predictor.predict([{"title": title}], top_k=3)[0]}
    assert top3 & expected, f"{title!r} -> {top3}"


# ---------------------------------------------------------------- budget

def test_model_file_fits_budget():
    size_mb = (MODEL_DIR / read_metadata(MODEL_DIR).model_file).stat().st_size / 1e6
    assert size_mb < MAX_SIZE_MB


def test_probabilities_sum_to_one(predictor):
    probas = predictor.predict_proba([{"title": t} for t in TITLES])
    assert probas.shape == (len(TITLES), len(predictor.meta.labels))
    assert np.allclose(probas.sum(axis=1), 1, atol=1e-6)
    assert (probas >= 0).all()
