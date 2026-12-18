# Integration : le script d'acceptation tests/acceptance/oat.py face à l'API réelle (TestClient), sans serveur lancé.
"""Le script OAT construit des entrées invalides et applique la porte qualité correctement."""
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import Settings, create_app
from src.config import MODELS_DIR

_spec = importlib.util.spec_from_file_location("oat", Path(__file__).parents[1] / "acceptance" / "oat.py")
oat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oat)


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(Settings(models_dir=MODELS_DIR, default_model="tags_tfidf")))


def test_invalid_bodies_are_all_422(client):
    """Toutes les entrées invalides générées par oat.py sont bien refusées par l'API (422)."""
    for model in client.get("/models").json():
        fields = client.get(f"/models/{model['name']}").json()["input_schema"]["fields"]
        valid = oat.example_instance(fields)
        assert client.post(f"/models/{model['name']}/predict", json={"inputs": valid}).status_code == 200
        for reason, body in oat.invalid_bodies(fields, valid, max_instances=100).items():
            status = client.post(f"/models/{model['name']}/predict", json=body).status_code
            assert status == 422, f"{model['name']} / {reason} -> {status}"


def test_quality_gate_uses_metadata_then_default():
    gate = {"metric": "f1_macro", "min_value": 0.7}
    models = [
        {"name": "a", "metrics": {"f1_macro": 0.6}, "extra": {"quality_gate": gate}},
        {"name": "b", "metrics": {"f1_macro": 0.6}},                 # pas de gate : seuil par défaut
        {"name": "c", "metrics": {}},                                # métrique absente
    ]
    assert not oat.oat5_quality(models[:1], min_score=0.5).passed
    assert oat.oat5_quality(models[1:2], min_score=0.5).passed
    assert not oat.oat5_quality(models[1:2], min_score=0.65).passed
    assert not oat.oat5_quality(models[2:], min_score=0.5).passed


def test_report_is_markdown_table():
    text = oat.report([oat.Result("OAT-1", "Disponibilité", True, "ok"),
                       oat.Result("OAT-2", "Latence", False, "lent")], "http://x")
    assert "| OAT-1 | Disponibilité | ✅ PASS | ok |" in text
    assert "❌ FAIL" in text
