"""Le catalogue des modèles : les deux modèles du notebook (ML et BERT)."""
import pytest

from src.registry import available_models, bert_available, describe, load_predictor

TITLE = "How to parse JSON in Python?"


def test_without_bert_only_ml():
    assert [m.key for m in available_models(with_bert=False)] == ["ml"]


def test_metrics_present():
    for m in available_models(with_bert=False):
        assert {"f1_macro", "accuracy", "top3_accuracy"} <= set(m.metrics), m.key


def test_describe_hides_path():
    d = describe(available_models(with_bert=False)[0])
    assert set(d) == {"key", "name", "family", "description", "metrics"}


def test_ml_predicts():
    [tags] = load_predictor(available_models(with_bert=False)[0]).predict([TITLE])
    assert len(tags) == 3
    assert tags[0][0] == "python"


@pytest.mark.skipif(not bert_available(), reason="torch / transformers absents")
def test_bert_listed_and_predicts():
    models = available_models(with_bert=True)
    assert [m.key for m in models] == ["ml", "bert"]
    [tags] = load_predictor(models[1]).predict([TITLE])
    assert len(tags) == 3
    assert tags[0][0] == "python"
