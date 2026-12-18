# Grey box : le client de l'app (app/api_client.py) contre la vraie API, via le TestClient FastAPI (sans réseau).
"""Le client renvoie le JSON de l'API et rend ses erreurs lisibles."""
import shutil

import pytest
from fastapi.testclient import TestClient

from api.main import MAX_INSTANCES, Settings, create_app
from app.api_client import ApiClient, ApiError
from src.config import ML_MODEL_DIR
from tests.conftest import TABULAR_LABELS, write_tabular_model

TEXT = ML_MODEL_DIR.name


@pytest.fixture
def api(tmp_path):
    models = tmp_path / "models"
    shutil.copytree(ML_MODEL_DIR, models / TEXT)
    write_tabular_model(models, "toy_tabular")
    app = create_app(Settings(models_dir=models, default_model=TEXT, app_env="test"))
    return ApiClient("http://testserver/", client=TestClient(app))     # la barre finale est retirée


def test_health(api):
    body = api.health()
    assert body["env"] == "test"
    assert body["models"] == [TEXT, "toy_tabular"]
    assert body["max_instances"] == MAX_INSTANCES


def test_models_and_details(api):
    assert [m["name"] for m in api.models()] == [TEXT, "toy_tabular"]
    details = api.model("toy_tabular")
    assert [f["name"] for f in details["input_schema"]["fields"]] == ["taille", "couleur"]


def test_predict(api):
    predictions = api.predict("toy_tabular", [{"taille": 90, "couleur": "rouge"}, {"taille": 5, "couleur": "bleu"}])
    assert [p["label"] for p in predictions] == ["grand", "petit"]
    assert {t["label"] for t in predictions[0]["top"]} == set(TABULAR_LABELS)


def test_unknown_model_is_api_error(api):
    with pytest.raises(ApiError) as exc:
        api.model("absent")
    assert exc.value.status == 404
    assert "Modèle inconnu" in str(exc.value)


def test_422_is_readable(api):
    with pytest.raises(ApiError) as exc:
        api.predict("toy_tabular", [{"taille": 50, "couleur": "rouge"}, {"taille": 500, "couleur": "rouge"}])
    assert exc.value.status == 422
    message = str(exc.value)
    assert message.startswith("entrée 2, taille : ")       # l'entrée fautive (numérotée à partir de 1) et le champ
    assert "{" not in message                               # pas de JSON brut
