# White box : lecture et validation de metadata.json, et validation des entrées construite à partir de input_schema.
"""metadata.json : format, erreurs détectées, et modèle Pydantic des entrées généré depuis input_schema."""
import json

import pytest
from pydantic import ValidationError

from src.config import MODELS_DIR
from src.metadata import InputSchema, ModelMetadata, instance_model, read_metadata, write_metadata
from src.registry import model_dirs

VALID = {
    "name": "m", "version": 1, "task": "text_classification", "framework": "sklearn", "model_file": "model.joblib",
    "input_schema": {"fields": [{"name": "title", "type": "text", "min_length": 1, "max_length": 10}]},
    "labels": ["a", "b", "c"], "trained_on": {"dataset": "d"},
}


def meta(**changes) -> dict:
    return {**VALID, **changes}


@pytest.mark.parametrize("model_dir", model_dirs(MODELS_DIR), ids=lambda d: d.name)
def test_delivered_metadata_is_valid(model_dir):
    # chaque modèle livré dans models/ a un metadata.json valide, dont le nom est celui du dossier
    m = read_metadata(model_dir)
    assert (model_dir / m.model_file).exists()
    assert m.metrics, "un modèle livré doit avoir des métriques"


def test_minimal_metadata():
    m = ModelMetadata.model_validate(VALID)
    assert m.top_k == 3 and m.metrics == {} and m.extra == {}


def test_top_k_capped_at_number_of_labels():
    assert ModelMetadata.model_validate(meta(top_k=10)).top_k == 3


@pytest.mark.parametrize("bad", [
    {"task": "regression"},                         # tâche inconnue
    {"version": 0},
    {"labels": ["a"]},                              # au moins deux classes
    {"labels": ["a", "a"]},                         # labels en double
    {"name": "with space"},                         # le nom sert dans les URL
    {"input_schema": {"fields": []}},
    {"input_schema": {"fields": [{"name": "x", "type": "category"}]}},           # category sans choices
    {"input_schema": {"fields": [{"name": "x", "type": "text"}, {"name": "x", "type": "text"}]}},
    {"unknown_key": 1},                             # faute de frappe dans une clé
])
def test_invalid_metadata_rejected(bad):
    with pytest.raises(ValidationError):
        ModelMetadata.model_validate(meta(**bad))


def test_missing_required_key_rejected():
    data = dict(VALID)
    del data["labels"]
    with pytest.raises(ValidationError):
        ModelMetadata.model_validate(data)


def test_name_must_match_folder(tmp_path):
    folder = tmp_path / "other"
    folder.mkdir()
    (folder / "metadata.json").write_text(json.dumps(VALID), encoding="utf-8")
    with pytest.raises(ValueError, match="dossier"):
        read_metadata(folder)


def test_write_then_read_roundtrip(tmp_path):
    folder = tmp_path / "m"
    folder.mkdir()
    original = ModelMetadata.model_validate(meta(metrics={"f1_macro": 0.5}))
    write_metadata(folder, original)
    assert read_metadata(folder) == original


# ---------------------------------------------------------------- validation des entrées

SCHEMA = InputSchema.model_validate({"fields": [
    {"name": "title", "type": "text", "min_length": 1, "max_length": 10},
    {"name": "age", "type": "integer", "minimum": 0, "maximum": 120},
    {"name": "score", "type": "number"},
    {"name": "color", "type": "category", "choices": ["red", "blue"]},
    {"name": "active", "type": "boolean", "required": False, "default": False},
]})
Instance = instance_model(SCHEMA)
GOOD = {"title": "hello", "age": 30, "score": 1.5, "color": "red"}


def test_valid_instance_with_default():
    assert Instance.model_validate(GOOD).model_dump() == {**GOOD, "active": False}


def test_text_is_stripped():
    assert Instance.model_validate({**GOOD, "title": "  hi  "}).title == "hi"


def test_integer_accepted_for_number():
    assert Instance.model_validate({**GOOD, "score": 2}).score == 2.0


@pytest.mark.parametrize("bad", [
    {"title": ""}, {"title": "   "}, {"title": "x" * 11},      # longueur (après suppression des espaces)
    {"age": -1}, {"age": 121}, {"age": "old"},                 # bornes et type
    {"color": "green"},                                        # hors des choix
    {"unknown": 1},                                            # champ inconnu
])
def test_invalid_instance_rejected(bad):
    with pytest.raises(ValidationError):
        Instance.model_validate({**GOOD, **bad})


def test_missing_required_field_rejected():
    with pytest.raises(ValidationError):
        Instance.model_validate({k: v for k, v in GOOD.items() if k != "age"})
