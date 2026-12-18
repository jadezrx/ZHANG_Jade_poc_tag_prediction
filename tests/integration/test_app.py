# Grey box : l'app Streamlit lancée par AppTest, branchée sur la vraie API (TestClient FastAPI, sans réseau).
# On sait que l'app passe par une session `requests` : on redirige Session.get/post vers le TestClient.
"""L'app est générique : tout ce qu'elle affiche sur les modèles vient de l'API."""
import re
import shutil
from pathlib import Path

import pytest
import requests
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import Settings, create_app
from src.config import ML_MODEL_DIR
from src.metadata import read_metadata
from tests.conftest import TABULAR_LABELS, write_tabular_model

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")
TEXT = ML_MODEL_DIR.name
TOKEN = "secret-de-test"
TIMEOUT = 30


@pytest.fixture(autouse=True)
def clear_cache():
    # le cache de st.cache_data survit d'un AppTest à l'autre (même processus)
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def serve(monkeypatch, models_dir: Path, **settings) -> TestClient:
    """Branche l'app sur une API qui sert `models_dir` : API_URL + requests redirigé vers le TestClient."""
    client = TestClient(create_app(Settings(models_dir=models_dir, reload_token=TOKEN, **settings)))
    monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: client.get(url))
    monkeypatch.setattr(requests.Session, "post", lambda self, url, json=None, **kw: client.post(url, json=json))
    monkeypatch.setenv("API_URL", "http://testserver")
    return client


@pytest.fixture
def both(tmp_path, monkeypatch) -> TestClient:
    """API avec le modèle texte livré (par défaut) et le modèle tabulaire jouet."""
    models = tmp_path / "models"
    shutil.copytree(ML_MODEL_DIR, models / TEXT)
    write_tabular_model(models, "toy_tabular")
    return serve(monkeypatch, models, default_model=TEXT, app_env="preprod")


def run() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    return at


def card_labels(at) -> list[str]:
    """Les classes affichées dans les cartes de résultat, dans l'ordre."""
    html = "".join(m.value for m in at.markdown if 'class="cards"' in m.value)
    return re.findall(r'<span class="tag">([^<]+)</span>', html)


def visible_text(at) -> str:
    """Tout le texte affiché (HTML retiré) : markdown, légendes, libellés et options des widgets, onglets..."""
    parts = [re.sub(r"<[^>]+>", " ", m.value) for m in at.markdown if "<style" not in m.value]
    parts += [e.value for kind in ("caption", "error", "warning") for e in at.get(kind)]
    parts += [w.label for kind in ("selectbox", "number_input", "text_input", "text_area", "button", "checkbox")
              for w in at.get(kind)]
    parts += [str(o) for s in at.selectbox for o in s.options]
    parts += [e.label for e in at.expander] + [t.label for t in at.tabs]
    return "\n".join(parts)


# ---------------------------------------------------------------- démarrage

def test_env_badge_and_default_model(both, monkeypatch):
    monkeypatch.setenv("GIT_COMMIT", "abcdef1234567")
    at = run()
    badge = next(m.value for m in at.sidebar.markdown if 'class="env' in m.value)
    assert "preprod" in badge and "abcdef1" in badge and "abcdef12" not in badge
    assert at.selectbox(key="model").value == TEXT                  # le modèle is_default
    assert at.selectbox(key="model").options[0] == read_metadata(ML_MODEL_DIR).display_name


def test_sidebar_shows_every_metric(both):
    at = run()
    meta = read_metadata(ML_MODEL_DIR)
    tiles = next(m.value for m in at.sidebar.markdown if 'class="tiles"' in m.value)
    assert re.findall(r"<span>([^<]+)</span>", tiles) == list(meta.metrics)
    captions = " ".join(c.value for c in at.sidebar.caption)
    assert f"Version {meta.version}" in captions
    assert meta.trained_on.dataset in captions


def test_no_api_url_is_clear_error(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    at = run()
    assert "API_URL" in at.error[0].value


def test_api_down_shows_error(monkeypatch):
    def refuse(self, url, **kw):
        raise requests.ConnectionError("connexion refusée")
    monkeypatch.setattr(requests.Session, "get", refuse)
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    at = run()
    assert "ne répond pas" in at.error[0].value


def test_no_model_is_a_warning(tmp_path, monkeypatch):
    serve(monkeypatch, tmp_path)
    at = run()
    assert at.warning and not at.number_input and not at.text_input


# ---------------------------------------------------------------- modèle texte : barre de recherche, exemples, lot

def test_example_chip_predicts(both):
    at = run()
    meta = read_metadata(ML_MODEL_DIR)
    field = meta.input_schema.fields[0]
    at.button(key="example_0").click().run()
    assert not at.exception
    assert at.text_input(key=f"form_{TEXT}__{field.name}").value == field.examples[0]
    labels = card_labels(at)
    assert len(labels) == meta.top_k
    assert set(labels) <= set(meta.labels)


def test_batch_prediction(both):
    at = run()
    field = read_metadata(ML_MODEL_DIR).input_schema.fields[0]
    at.text_area[0].input("first line\nsecond line").run()
    at.button(key="predict_all").click().run()
    assert not at.exception
    [table] = [m.value for m in at.markdown if 'class="table-wrap"' in m.value]
    assert re.findall(r"<th>([^<]+)</th>", table)[0] == field.name
    assert re.findall(r"<tr><td>([^<]+)</td>", table) == ["first line", "second line"]


# ---------------------------------------------------------------- modèle tabulaire : formulaire généré

def select_tabular(at) -> AppTest:
    at.selectbox(key="model").select("toy_tabular").run()
    assert not at.exception
    return at


def test_tabular_form_is_generated(both):
    at = select_tabular(run())
    assert [w.label for w in at.main.number_input] == ["taille"]
    assert [(w.label, w.options) for w in at.main.selectbox] == [("couleur", ["rouge", "bleu"])]
    assert not at.tabs                                  # pas de mode « plusieurs entrées » : plusieurs champs


def test_tabular_prediction(both):
    at = select_tabular(run())
    at.number_input[0].set_value(90.0)
    at.main.selectbox[0].select("bleu")
    at.button(key="form_toy_tabular__go").click().run()
    assert not at.exception
    assert card_labels(at) == ["grand", "petit"]


def test_everything_shown_comes_from_the_api(tmp_path, monkeypatch):
    # une API qui ne sert que le modèle jouet : rien du modèle texte livré ne doit apparaître dans l'app
    write_tabular_model(tmp_path, "toy_tabular")
    serve(monkeypatch, tmp_path)
    at = run()
    at.number_input[0].set_value(90.0)
    at.button(key="form_toy_tabular__go").click().run()
    assert not at.exception
    text = visible_text(at)
    # ce qui décrit le modèle vient de son metadata.json
    for expected in ["Jouet tabulaire", "taille", "couleur", "accuracy", "jouet", *TABULAR_LABELS]:
        assert expected in text
    # et rien de l'ancien Streamlit codé en dur pour Stack Overflow
    meta = read_metadata(ML_MODEL_DIR)
    for leftover in ["Stack Overflow", "tags_tfidf", "top3", "titre", meta.display_name,
                     *meta.input_schema.fields[0].examples, *(set(meta.labels) - {"c"})]:
        assert leftover not in text, leftover


def test_reload_shows_new_model(both, tmp_path):
    # consigne 2 : un modèle déposé + POST /reload apparaît dans l'app sans modifier son code
    at = run()
    assert "toy_new" not in at.selectbox(key="model").options
    write_tabular_model(tmp_path / "models", "toy_new")
    response = both.post("/reload", headers={"Authorization": f"Bearer {TOKEN}"})
    assert "toy_new" in response.json()["models"]
    at.button(key="refresh").click().run()
    assert not at.exception
    assert len(at.selectbox(key="model").options) == 3
    at.selectbox(key="model").select("toy_new").run()
    assert not at.exception
    assert [w.label for w in at.main.number_input] == ["taille"]
