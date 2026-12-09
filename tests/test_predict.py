import pytest

from src.config import TOP_K
from src.predict import TagPredictor


@pytest.fixture(scope="module")
def predictor():
    return TagPredictor()


def test_tags_list(predictor):
    assert len(predictor.tags) == TOP_K


def test_predict_returns_3_known_tags(predictor):
    [tags] = predictor.predict(["How to parse JSON in Python?"])
    assert len(tags) == 3
    assert all(tag in predictor.tags for tag, _ in tags)
    assert len({tag for tag, _ in tags}) == 3          # pas de doublon


def test_predict_sorted_probabilities(predictor):
    [tags] = predictor.predict(["SELECT with JOIN in MySQL"])
    probas = [p for _, p in tags]
    assert probas == sorted(probas, reverse=True)
    assert all(0 <= p <= 1 for p in probas)


def test_predict_obvious_title(predictor):
    [tags] = predictor.predict(["How to parse JSON in Python?"])
    assert tags[0][0] == "python"


def test_predict_batch(predictor):
    titles = ["How to parse JSON in Python?", "Android RecyclerView not showing", "CSS flexbox center div"]
    results = predictor.predict(titles)
    assert len(results) == len(titles)
    assert results[0] == predictor.predict([titles[0]])[0]


def test_predict_n(predictor):
    [tags] = predictor.predict(["How to parse JSON in Python?"], n=5)
    assert len(tags) == 5
