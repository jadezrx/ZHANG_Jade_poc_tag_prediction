# Grey box : train.py puis evaluate.py de bout en bout, sur le CSV tabulaire d'exemple et un échantillon
# Stack Overflow, puis le modèle obtenu servi par l'API (TestClient) et traduit en formulaire Streamlit.
"""Entraîner, évaluer, promouvoir et servir un modèle sans code spécifique au dataset."""
import json

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from api.main import Settings, create_app
from app.form import widgets_for
from src import evaluation, trainer
from src.config import CONFIGS_DIR, DATA_PATH, MODELS_DIR, ROOT
from src.metadata import read_metadata
from tests.conftest import example_instance

CHURN_CSV = ROOT / "data" / "examples" / "churn.csv"
TABULAR_CONFIG = CONFIGS_DIR / "example_tabular.yaml"
SO_CONFIG = CONFIGS_DIR / "stackoverflow_tfidf.yaml"


def derived_config(tmp_path, source, name="config.yaml", **changes):
    """Une copie d'une config livrée, avec quelques clés changées (pour aller vite ou dégrader le modèle)."""
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    for key, value in changes.items():
        data[key] = {**data[key], **value} if isinstance(value, dict) and key in data else value
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def run_train(tmp_path, config_path, dataset, models_dir):
    out = tmp_path / "candidates" / yaml.safe_load(config_path.read_text(encoding="utf-8"))["name"]
    code = trainer.main(["--dataset", *map(str, dataset), "--config", str(config_path),
                         "--output", str(out), "--models-dir", str(models_dir)])
    assert code == 0
    return out


def run_evaluate(tmp_path, candidate, models_dir, *extra):
    report = tmp_path / "evaluation.json"
    code = evaluation.main(["--candidate", str(candidate), "--production", str(models_dir / candidate.name),
                            "--report", str(report), *extra])
    return code, json.loads(report.read_text(encoding="utf-8")) if report.exists() else None


# ---------------------------------------------------------------- tabulaire

@pytest.fixture(scope="module")
def tabular(tmp_path_factory):
    """Le modèle tabulaire d'exemple, entraîné une fois (grille réduite pour aller vite)."""
    tmp = tmp_path_factory.mktemp("tabular")
    models_dir = tmp / "models"
    models_dir.mkdir()
    cfg = derived_config(tmp, TABULAR_CONFIG, model={"base": "hist_gradient_boosting",
                                                     "params": {"max_iter": 50}})
    return tmp, cfg, models_dir, run_train(tmp, cfg, [CHURN_CSV], models_dir)


def test_tabular_candidate_is_a_valid_model_folder(tabular):
    _, _, _, candidate = tabular
    meta = read_metadata(candidate)
    assert meta.version == 1 and meta.labels == ["non", "oui"]
    assert [f.type for f in meta.input_schema.fields] == ["integer", "category", "number", "integer", "boolean"]
    assert meta.input_schema.fields[1].choices == ["essentiel", "premium", "standard"]
    assert {"f1_macro", "accuracy", "latency_ms", "latency_p95_ms"} == set(meta.metrics)    # pas de top-3 (2 classes)
    assert meta.trained_on.files == ["churn.csv"] and meta.trained_on.n_test == 120
    test = pd.read_csv(candidate / evaluation.TEST_FILE)
    assert len(test) == 120 and evaluation.TARGET_COLUMN in test


def test_tabular_promoted_then_served_by_api_and_form(tabular, tmp_path):
    tmp, cfg, models_dir, candidate = tabular
    code, report = run_evaluate(tmp_path, candidate, models_dir, "--config", str(cfg), "--promote")
    assert code == evaluation.EXIT_OK and report["passed"]
    assert "pas de modèle en production" in report["notes"][0]
    served = models_dir / candidate.name
    assert not (served / evaluation.TEST_FILE).exists()             # le jeu de test reste hors production

    client = TestClient(create_app(Settings(models_dir=models_dir, default_model=candidate.name)))
    details = client.get(f"/models/{candidate.name}").json()
    response = client.post(f"/models/{candidate.name}/predict",
                           json={"inputs": example_instance(read_metadata(served).input_schema)})
    assert response.status_code == 200, response.text
    assert {t["label"] for t in response.json()["predictions"][0]["top"]} == {"non", "oui"}
    widgets = [s.widget for s in widgets_for(details["input_schema"])]
    assert widgets == ["number_input", "selectbox", "number_input", "number_input", "checkbox"]

    # même config, même données : le nouveau candidat égale la production comparable, il passe ; version 2
    again = run_train(tmp_path, cfg, [CHURN_CSV], models_dir)
    code, report = run_evaluate(tmp_path, again, models_dir, "--config", str(cfg))
    assert code == evaluation.EXIT_OK
    assert report["candidate"]["version"] == 2 and report["production"]["metrics"]["f1_macro"] > 0
    assert report["gate"]["production"] == report["gate"]["candidate"]


def test_unknown_candidate_is_input_error(tmp_path):
    code, _ = run_evaluate(tmp_path, tmp_path / "absent", tmp_path)
    assert code == evaluation.EXIT_INPUT_ERROR


def test_missing_column_is_explained(tmp_path, capsys):
    csv = tmp_path / "sans_cible.csv"
    pd.read_csv(CHURN_CSV).drop(columns="resilie").to_csv(csv, index=False)
    code = trainer.main(["--dataset", str(csv), "--config", str(TABULAR_CONFIG), "--output", str(tmp_path / "o")])
    assert code == 2 and "colonnes manquantes ['resilie']" in capsys.readouterr().err


def test_dataset_defaults_to_the_config(tmp_path, capsys):
    """Sans --dataset, train.py prend le champ dataset de la config (ce que fait le workflow Retrain)."""
    out = tmp_path / "churn_example"            # le dossier porte le nom du modèle
    assert trainer.main(["--config", str(TABULAR_CONFIG), "--output", str(out), "--models-dir", str(tmp_path)]) == 0
    assert read_metadata(out).trained_on.files == [CHURN_CSV.name]

    no_dataset = derived_config(tmp_path, TABULAR_CONFIG, dataset=[])
    assert trainer.main(["--config", str(no_dataset), "--output", str(out)]) == 2
    assert "aucun CSV" in capsys.readouterr().err


# ---------------------------------------------------------------- Stack Overflow (échantillon)

@pytest.fixture(scope="module")
def so_sample(tmp_path_factory):
    """Les 4 000 premières lignes du CSV d'origine (environ 1 000 posts), 5 tags, une seule valeur de C."""
    tmp = tmp_path_factory.mktemp("so")
    sample = tmp / "sample.csv"
    pd.read_csv(DATA_PATH, keep_default_na=False).head(4000).to_csv(sample, index=False)
    return tmp, sample


def so_config(tmp_path, C: float):
    return derived_config(tmp_path, SO_CONFIG, name=f"so_C{C}.yaml", preprocessing={"top_k_classes": 5},
                          model={"params": {"C_grid": [C]}})


@pytest.fixture(scope="module")
def so_promoted(so_sample):
    """Un bon modèle (C=3) entraîné sur l'échantillon et promu dans un dossier models/ de test."""
    tmp, sample = so_sample
    models_dir = tmp / "models"
    candidate = run_train(tmp, so_config(tmp, 3), [sample], models_dir)
    code, report = run_evaluate(tmp, candidate, models_dir, "--config", str(so_config(tmp, 3)), "--promote")
    assert code == evaluation.EXIT_OK, report
    return candidate, models_dir


def test_stackoverflow_sample_gives_a_valid_model(so_promoted):
    candidate, models_dir = so_promoted
    meta = read_metadata(models_dir / candidate.name)
    assert meta.version == 1 and len(meta.labels) == 5
    assert meta.input_schema.fields[0].max_length == 300 and meta.extra["params"] == {"C": 3}
    assert {"f1_macro", "accuracy", "top3_accuracy", "latency_ms", "latency_p95_ms"} == set(meta.metrics)


def test_bad_candidate_is_refused(tmp_path):
    # Critère d'acceptation : toutes les données d'origine, mais C minuscule. Le candidat (F1 ~0.45) tombe sous le
    # seuil absolu et perd plus que la tolérance face au vrai modèle en service (lu seulement, jamais promu ici).
    cfg = derived_config(tmp_path, SO_CONFIG, model={"params": {"C_grid": [0.0001]}})
    candidate = run_train(tmp_path, cfg, [DATA_PATH], MODELS_DIR)
    code, report = run_evaluate(tmp_path, candidate, MODELS_DIR, "--config", str(cfg))
    assert code == evaluation.EXIT_REFUSED
    assert "seuil absolu" in report["reasons"][0] and "tolérance" in report["reasons"][1]
    assert report["production"]["metrics"]["f1_macro"] > report["candidate"]["metrics"]["f1_macro"]


def test_different_labels_are_not_compared_with_production(so_promoted, tmp_path):
    # la vraie production (models/tags_tfidf) a 20 tags, le candidat 5 : seul le seuil absolu compte, et c'est dit
    candidate, _ = so_promoted
    report_path = tmp_path / "r.json"
    code = evaluation.main(["--candidate", str(candidate), "--report", str(report_path)])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code == evaluation.EXIT_OK
    assert report["production"]["version"] >= 1 and "metrics" not in report["production"]
    assert "pas comparable" in report["notes"][0]
