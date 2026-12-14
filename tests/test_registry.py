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
    assert set(d) == {"key", "name", "family", "description", "metrics", "version", "trained_at", "n_train", "n_test"}


def test_ml_details_come_from_metadata():
    import json
    from src.config import METADATA_FILE, MODELS_DIR
    meta = json.loads((MODELS_DIR / METADATA_FILE).read_text(encoding="utf-8"))
    d = describe(available_models(with_bert=False)[0])
    assert d["version"] == meta["version"] and d["n_train"] == meta["n_train"]
    assert d["metrics"] == meta["metrics"]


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
