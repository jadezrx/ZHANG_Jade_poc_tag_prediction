import pytest

# TODO étape 2 : le Streamlit est réécrit (formulaire généré depuis input_schema, sans mode local).
pytest.skip("Streamlit en cours de réécriture pour la nouvelle API (étape 2)", allow_module_level=True)

import re

import pytest
from streamlit.testing.v1 import AppTest

from src.registry import bert_available

APP = "../app/streamlit_app.py"   # relatif à ce fichier de test


def card_tags(at) -> list[str]:
    """Les tags affichés dans les cartes de résultat, dans l'ordre."""
    html = "".join(m.value for m in at.markdown if 'class="cards"' in m.value)
    return re.findall(r'<span class="tag">([^<]+)</span>', html)


def predict_single(at, title: str, timeout: int = 30):
    at.text_input(key="title").input(title)
    at.button[0].click().run(timeout=timeout)     # le bouton « Prédire » du formulaire
    return at


def test_app_loads():
    at = AppTest.from_file(APP).run(timeout=30)
    assert not at.exception
    assert len(at.tabs) == 2


def test_single_prediction():
    at = AppTest.from_file(APP).run(timeout=30)
    predict_single(at, "How to parse JSON in Python?")
    assert not at.exception
    tags = card_tags(at)
    assert len(tags) == 3
    assert tags[0] == "python"


def test_example_chip_predicts():
    # une pastille d'exemple remplit le champ et lance la prédiction
    at = AppTest.from_file(APP).run(timeout=30)
    at.button(key="example_0").click().run(timeout=30)
    assert not at.exception
    assert at.text_input(key="title").value == "How to parse JSON in Python?"
    assert card_tags(at)[0] == "python"


def test_batch_prediction():
    at = AppTest.from_file(APP).run(timeout=30)
    at.text_area[0].input("SELECT with JOIN in MySQL\nAndroid RecyclerView not showing").run(timeout=30)
    at.button(key="predict_all").click().run(timeout=30)
    assert not at.exception
    [table] = [m.value for m in at.markdown if 'class="table-wrap"' in m.value]
    assert re.findall(r"<th>([^<]+)</th>", table) == ["titre", "tag 1", "tag 2", "tag 3"]
    titles = re.findall(r"<tr><td>([^<]+)</td>", table)
    assert titles == ["SELECT with JOIN in MySQL", "Android RecyclerView not showing"]


def test_api_down_shows_error(monkeypatch):
    # une API injoignable doit donner un message clair, pas une erreur Python
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    at = AppTest.from_file(APP).run(timeout=60)
    assert not at.exception
    assert "ne répond pas" in at.error[0].value


def test_model_selector_default_ml():
    at = AppTest.from_file(APP).run(timeout=30)
    assert at.selectbox[0].value == "ml"


@pytest.mark.skipif(not bert_available(), reason="torch / transformers absents")
def test_bert_selectable():
    at = AppTest.from_file(APP).run(timeout=30)
    at.selectbox[0].select("bert").run(timeout=120)
    predict_single(at, "How to parse JSON in Python?", timeout=120)
    assert not at.exception
    assert card_tags(at)[0] == "python"


def test_api_mode_shows_nothing_above_title(monkeypatch):
    # en mode API (Render), aucune donnée brute ne doit s'afficher dans la page (ex. la liste des tags en JSON)
    import requests
    from fastapi.testclient import TestClient

    from api.main import app

    client = TestClient(app)
    monkeypatch.setattr(requests, "get", lambda url, timeout=None: client.get(url))
    monkeypatch.setattr(requests, "post", lambda url, json=None, timeout=None: client.post(url, json=json))
    monkeypatch.setenv("API_URL", "http://testserver")
    at = AppTest.from_file(APP).run(timeout=30)
    assert not at.exception
    assert not at.main.get("json")
    predict_single(at, "How to parse JSON in Python?")
    assert card_tags(at)[0] == "python"


def test_sidebar_shows_model_version():
    import json

    from src.config import METADATA_FILE, MODELS_DIR
    meta = json.loads((MODELS_DIR / METADATA_FILE).read_text(encoding="utf-8"))
    at = AppTest.from_file(APP).run(timeout=30)
    captions = " ".join(c.value for c in at.sidebar.caption)
    assert f"Version {meta['version']}" in captions
