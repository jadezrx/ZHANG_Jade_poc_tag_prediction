# White box : règles de la porte qualité, métriques, comparabilité, lecture du jeu de test.
"""Porte qualité : seuil absolu, perte tolérée face à la production, production non comparable."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import check_gate, classification_metrics, coerce, comparable
from src.metadata import InputSchema, ModelMetadata
from src.train_config import QualityGate

GATE = QualityGate(metric="f1_macro", min_value=0.50, tolerance=0.01)


@pytest.mark.parametrize("candidate, production, passed", [
    (0.62, 0.60, True),             # meilleur
    (0.60, 0.60, True),             # égal
    (0.595, 0.60, True),            # moins bon, dans la tolérance
    (0.59, 0.60, True),             # exactement à la limite
    (0.58, 0.60, False),            # moins bon, hors tolérance
    (0.45, None, False),            # sous le seuil absolu, sans production
    (0.55, None, True),             # pas de production comparable : seul le seuil compte
])
def test_gate_rules(candidate, production, passed):
    assert check_gate(GATE, candidate, production).passed is passed


def test_gate_gives_every_reason():
    result = check_gate(GATE, 0.40, 0.60)
    assert not result.passed and len(result.reasons) == 2
    assert "seuil absolu" in result.reasons[0] and "production 0.6000" in result.reasons[1]


def test_metrics_top3_only_beyond_three_classes():
    probas = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.6, 0.3, 0.1]])
    metrics = classification_metrics([0, 1, 2, 1], probas)
    assert set(metrics) == {"f1_macro", "accuracy"} and metrics["accuracy"] == 0.75
    four = np.eye(4)[[0, 1, 2, 3]]
    assert classification_metrics([0, 1, 2, 3], four)["top3_accuracy"] == 1.0


def meta(labels, fields=("title",)) -> ModelMetadata:
    return ModelMetadata.model_validate({
        "name": "m", "version": 1, "task": "text_classification", "framework": "sklearn",
        "model_file": "model.joblib", "labels": labels, "trained_on": {"dataset": "d"},
        "input_schema": {"fields": [{"name": f, "type": "text"} for f in fields]}})


def test_comparable_needs_same_labels_and_fields():
    assert comparable(meta(["a", "b"]), meta(["b", "a"]))             # l'ordre des labels ne compte pas
    assert not comparable(meta(["a", "b"]), meta(["a", "c"]))
    assert not comparable(meta(["a", "b"]), meta(["a", "b"], fields=("body",)))


def test_test_set_is_converted_to_schema_types():
    schema = InputSchema.model_validate({"fields": [
        {"name": "n", "type": "integer"}, {"name": "x", "type": "number"},
        {"name": "b", "type": "boolean"}, {"name": "c", "type": "category", "choices": ["1", "2"]}]})
    frame = pd.DataFrame({"n": ["3"], "x": ["1.5"], "b": ["True"], "c": ["1"]})
    assert coerce(frame, schema) == [{"n": 3, "x": 1.5, "b": True, "c": "1"}]
    with pytest.raises(ValueError, match="colonnes absentes"):
        coerce(frame.drop(columns="c"), schema)
