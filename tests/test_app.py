import pytest
from streamlit.testing.v1 import AppTest

from src.registry import bert_available

APP = "../app/streamlit_app.py"   # relatif à ce fichier de test


def test_app_loads():
    at = AppTest.from_file(APP).run(timeout=30)
    assert not at.exception
    assert len(at.tabs) == 2


def test_single_prediction():
    at = AppTest.from_file(APP).run(timeout=30)
    at.text_input[0].input("How to parse JSON in Python?")
    at.button[0].click().run(timeout=30)
    assert not at.exception
    texts = [p.proto.text for p in at.get("progress")]
    assert len(texts) == 3
    assert "`python`" in texts[0]


def test_batch_prediction():
    at = AppTest.from_file(APP).run(timeout=30)
    at.text_area[0].input("SELECT with JOIN in MySQL\nAndroid RecyclerView not showing").run(timeout=30)
    at.button[1].click().run(timeout=30)
    assert not at.exception
    table = at.dataframe[0].value
    assert table["titre"].tolist() == ["SELECT with JOIN in MySQL", "Android RecyclerView not showing"]
    assert list(table.columns) == ["titre", "tag 1", "tag 2", "tag 3"]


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
    at.text_input[0].input("How to parse JSON in Python?")
    at.button[0].click().run(timeout=120)
    assert not at.exception
    assert "`python`" in at.get("progress")[0].proto.text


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
    at.text_input[0].input("How to parse JSON in Python?")
    at.button[0].click().run(timeout=30)
    assert "`python`" in at.get("progress")[0].proto.text
