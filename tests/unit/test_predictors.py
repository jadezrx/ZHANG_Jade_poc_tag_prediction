# White box : factory des prédicteurs, ordre des probabilités, prédicteur scikit-learn et registre des modèles.
"""Prédicteurs : choix par (task, framework), top-k, alignement des classes sur metadata.labels, registre."""
import json

import numpy as np
import pytest

from src.config import ML_MODEL_DIR
from src.metadata import ModelMetadata, read_metadata
from src.predictors import (PREDICTORS, SklearnPredictor, UnsupportedModel, create_predictor, text_of,
                            top_labels)
from src.registry import ModelRegistry
from tests.conftest import TABULAR_LABELS, write_tabular_model


def make_meta(**changes) -> ModelMetadata:
    data = {"name": "m", "version": 1, "task": "text_classification", "framework": "sklearn",
            "model_file": "model.joblib", "labels": ["a", "b", "c"], "trained_on": {"dataset": "d"},
            "input_schema": {"fields": [{"name": "title", "type": "text"}, {"name": "body", "type": "text"}]}}
    return ModelMetadata.model_validate({**data, **changes})


def test_top_labels_sorted_and_cut():
    probas = np.array([[0.1, 0.7, 0.2], [0.5, 0.2, 0.3]])
    assert top_labels(probas, ["a", "b", "c"], 2) == [[("b", 0.7), ("c", 0.2)], [("a", 0.5), ("c", 0.3)]]


def test_text_of_joins_text_fields():
    assert text_of({"title": "Hello", "body": "world"}, make_meta()) == "Hello world"


@pytest.mark.parametrize("task", ["text_classification", "tabular"])
def test_factory_picks_sklearn(tmp_path, task):
    assert isinstance(create_predictor(tmp_path, make_meta(task=task)), SklearnPredictor)


def test_factory_unknown_framework(tmp_path):
    with pytest.raises(UnsupportedModel, match="aucun prédicteur"):
        create_predictor(tmp_path, make_meta(framework="tensorflow"))


def test_every_registered_predictor_is_a_base_predictor():
    from src.predictors import BasePredictor
    assert all(issubclass(cls, BasePredictor) for cls in PREDICTORS.values())


def test_tabular_predictor_reorders_string_classes(tmp_path):
    # le modèle a les classes ["grand", "petit"] (ordre alphabétique) ; metadata.labels = ["petit", "grand"]
    model_dir = write_tabular_model(tmp_path)
    predictor = create_predictor(model_dir, read_metadata(model_dir))
    predictor.load()
    probas = predictor.predict_proba([{"taille": 5.0, "couleur": "rouge"}, {"taille": 95.0, "couleur": "bleu"}])
    assert probas.shape == (2, len(TABULAR_LABELS))
    assert probas[0].argmax() == TABULAR_LABELS.index("petit")
    assert probas[1].argmax() == TABULAR_LABELS.index("grand")
    assert np.allclose(probas.sum(axis=1), 1)


def test_classes_mismatch_detected(tmp_path):
    model_dir = write_tabular_model(tmp_path)
    data = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    data["labels"] = ["petit", "moyen"]
    predictor = SklearnPredictor(model_dir, ModelMetadata.model_validate(data))
    with pytest.raises(ValueError, match="ne correspondent pas"):
        predictor.load()


def test_delivered_text_model_predicts():
    predictor = create_predictor(ML_MODEL_DIR, read_metadata(ML_MODEL_DIR))
    predictor.load()
    [top] = predictor.predict([{"title": "How to parse JSON in Python?"}])
    assert len(top) == predictor.meta.top_k
    assert top[0][0] == "python"
    assert [p for _, p in top] == sorted((p for _, p in top), reverse=True)


# ---------------------------------------------------------------- registre

def test_registry_isolates_broken_models(tmp_path):
    models_dir = tmp_path / "models"
    write_tabular_model(models_dir, "good")
    write_tabular_model(models_dir, "bad_json")
    (models_dir / "bad_json" / "metadata.json").write_text("{ pas du json", encoding="utf-8")
    write_tabular_model(models_dir, "no_file")
    (models_dir / "no_file" / "model.joblib").unlink()
    (models_dir / "not_a_model").mkdir()                # dossier sans metadata.json : ignoré

    registry = ModelRegistry(models_dir).load()
    assert registry.names() == ["good"]
    assert set(registry.errors) == {"bad_json", "no_file"}


def test_registry_reload_sees_new_model(tmp_path):
    models_dir = tmp_path / "models"
    write_tabular_model(models_dir, "first")
    registry = ModelRegistry(models_dir).load()
    write_tabular_model(models_dir, "second")
    assert registry.names() == ["first"]
    assert registry.load().names() == ["first", "second"]


def test_registry_missing_folder(tmp_path):
    registry = ModelRegistry(tmp_path / "absent").load()
    assert registry.models == {} and registry.errors == {}
