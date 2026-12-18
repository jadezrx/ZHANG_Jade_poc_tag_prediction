"""Outils communs aux tests : une entrée valide pour n'importe quel modèle, et un petit modèle tabulaire jetable."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.metadata import InputSchema

# Tests qui entraînent un vrai modèle : marqués « slow » en plus de leur niveau
SLOW_FILES = {"test_pipeline.py", "test_train_evaluate.py"}


def pytest_addoption(parser: pytest.Parser) -> None:
    """Options des tests system (tests/system). Déclarées ici : pytest ne lit les options que du conftest racine."""
    group = parser.getgroup("system", "tests system (black box, sur une API lancée)")
    group.addoption("--base-url", default=None,
                    help="adresse de l'API (sinon API_BASE_URL, sinon http://localhost:8000)")
    group.addoption("--expected-env", default=None, help="valeur attendue de env dans /health (dev, preprod, prod)")
    group.addoption("--expected-commit", default=None, help="commit attendu dans /health (préfixe accepté)")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Pose le marker de niveau d'après le dossier du test (tests/unit, tests/integration, tests/system)."""
    for item in items:
        level = item.path.parent.name
        if level in ("unit", "integration", "system"):
            item.add_marker(getattr(pytest.mark, level))
        if item.path.name in SLOW_FILES:
            item.add_marker(pytest.mark.slow)


def example_instance(schema: InputSchema) -> dict:
    """Une entrée valide construite à partir de `input_schema` : le premier exemple, sinon une valeur synthétique."""
    instance = {}
    for f in schema.fields:
        if f.examples:
            instance[f.name] = f.examples[0]
        elif f.type == "text":
            instance[f.name] = "x" * max(f.min_length or 1, 1)
        elif f.type in ("number", "integer"):
            low = f.minimum if f.minimum is not None else 0
            high = f.maximum if f.maximum is not None else low + 1
            value = (low + high) / 2
            instance[f.name] = int(value) if f.type == "integer" else value
        elif f.type == "category":
            instance[f.name] = f.choices[0]
        elif f.type == "boolean":
            instance[f.name] = True
        else:
            pytest.skip(f"pas d'entrée synthétique pour le type {f.type}")
    return instance


TABULAR_LABELS = ["petit", "grand"]


def write_tabular_model(models_dir: Path, name: str = "toy_tabular", version: int = 1) -> Path:
    """Écrit models_dir/<name>/ : un vrai modèle scikit-learn (taille + couleur -> petit/grand) et son metadata.json.

    Les classes du modèle sont des chaînes, dans un autre ordre que `labels` : le prédicteur doit réordonner.
    """
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"taille": rng.uniform(0, 100, 200), "couleur": rng.choice(["rouge", "bleu"], 200)})
    target = np.where(frame.taille > 50, "grand", "petit")
    model = Pipeline([
        ("prep", ColumnTransformer([("cat", OneHotEncoder(), ["couleur"])], remainder="passthrough")),
        ("clf", LogisticRegression(max_iter=1000)),
    ]).fit(frame, target)

    model_dir = models_dir / name
    model_dir.mkdir(parents=True)
    joblib.dump(model, model_dir / "model.joblib")
    meta = {
        "name": name, "display_name": "Jouet tabulaire", "version": version,
        "task": "tabular", "framework": "sklearn", "model_file": "model.joblib",
        "input_schema": {"fields": [
            {"name": "taille", "type": "number", "minimum": 0, "maximum": 100},
            {"name": "couleur", "type": "category", "choices": ["rouge", "bleu"]},
        ]},
        "labels": TABULAR_LABELS, "top_k": 2,
        "metrics": {"accuracy": 0.99},
        "trained_on": {"dataset": "jouet", "date": "2026-01-01"},
    }
    (model_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return model_dir


@pytest.fixture
def tabular_model_dir(tmp_path) -> Path:
    return write_tabular_model(tmp_path / "models")
