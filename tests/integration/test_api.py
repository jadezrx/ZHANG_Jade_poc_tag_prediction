# Grey box : l'API via le TestClient FastAPI, avec de vrais modèles (le modèle texte livré et un petit modèle
# tabulaire). On connaît la structure interne (dossier models/, metadata.json) mais on teste par les routes HTTP.
"""Routes de l'API : /health, /models, /models/{name}, /models/{name}/predict, erreurs 422, /reload."""
import shutil

import pytest
from fastapi.testclient import TestClient

from api.main import MAX_INSTANCES, Settings, create_app
from src.config import ML_MODEL_DIR, MODELS_DIR
from src.metadata import read_metadata
from src.registry import model_dirs
from tests.conftest import example_instance, write_tabular_model

TEXT = ML_MODEL_DIR.name          # le modèle texte livré
TOKEN = "secret-de-test"


@pytest.fixture
def models_dir(tmp_path):
    """Un dossier models/ de test : copie du modèle texte livré + un modèle tabulaire."""
    out = tmp_path / "models"
    shutil.copytree(ML_MODEL_DIR, out / TEXT)
    write_tabular_model(out, "toy_tabular")
    return out


@pytest.fixture
def client(models_dir):
    settings = Settings(models_dir=models_dir, default_model=TEXT, app_env="test", reload_token=TOKEN)
    return TestClient(create_app(settings))


def predict(client, name, **body):
    return client.post(f"/models/{name}/predict", json=body)


# ---------------------------------------------------------------- lecture

def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["env"] == "test"
    assert body["default_model"] == TEXT
    assert body["models"] == ["tags_tfidf", "toy_tabular"]
    assert body["errors"] == {}
    assert body["max_instances"] == MAX_INSTANCES


def test_models_default_first(client):
    models = client.get("/models").json()
    assert [m["name"] for m in models] == [TEXT, "toy_tabular"]
    assert [m["is_default"] for m in models] == [True, False]
    assert models[0]["metrics"] == read_metadata(ML_MODEL_DIR).metrics
    assert "input_schema" not in models[0]          # le détail est dans /models/{name}


def test_model_details_are_metadata(client):
    body = client.get(f"/models/{TEXT}").json()
    meta = read_metadata(ML_MODEL_DIR)
    assert body["labels"] == meta.labels
    assert body["input_schema"]["fields"][0]["name"] == "title"
    assert body["trained_on"]["n_train"] == meta.trained_on.n_train


def test_unknown_model_404(client):
    assert client.get("/models/nope").status_code == 404
    assert predict(client, "nope", inputs={"title": "x"}).status_code == 404


def test_default_model_falls_back_when_absent(models_dir):
    app = create_app(Settings(models_dir=models_dir, default_model="absent"))
    assert TestClient(app).get("/health").json()["default_model"] == "tags_tfidf"   # premier par ordre alphabétique


def test_no_model_is_degraded_not_crash(tmp_path):
    body = TestClient(create_app(Settings(models_dir=tmp_path))).get("/health").json()
    assert body["status"] == "degraded" and body["models"] == []


# ---------------------------------------------------------------- prédiction

def test_predict_text(client):
    r = predict(client, TEXT, inputs={"title": "How to parse JSON in Python?"})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == TEXT and body["version"] == read_metadata(ML_MODEL_DIR).version
    [pred] = body["predictions"]
    assert pred["label"] == "python" and pred["label"] == pred["top"][0]["label"]
    probas = [t["proba"] for t in pred["top"]]
    assert len(probas) == 3 and probas == sorted(probas, reverse=True)


def test_batch_matches_single(client):
    titles = ["SELECT with JOIN in MySQL", "Android RecyclerView not showing"]
    batch = predict(client, TEXT, instances=[{"title": t} for t in titles]).json()["predictions"]
    singles = [predict(client, TEXT, inputs={"title": t}).json()["predictions"][0] for t in titles]
    assert batch == singles


def test_predict_tabular(client):
    r = predict(client, "toy_tabular", instances=[{"taille": 3, "couleur": "bleu"},
                                                  {"taille": 97.5, "couleur": "rouge"}])
    assert r.status_code == 200
    assert [p["label"] for p in r.json()["predictions"]] == ["petit", "grand"]


# ---------------------------------------------------------------- entrées invalides : 422, jamais 500

@pytest.mark.parametrize("name, body", [
    (TEXT, {"inputs": {"title": ""}}),
    (TEXT, {"inputs": {"title": "   "}}),
    (TEXT, {"inputs": {"title": "x" * 301}}),
    (TEXT, {"inputs": {"titre": "faute de frappe"}}),
    (TEXT, {"inputs": {"title": 42}}),
    (TEXT, {}),                                                         # ni inputs ni instances
    (TEXT, {"inputs": {"title": "a"}, "instances": [{"title": "b"}]}),  # les deux
    (TEXT, {"instances": []}),
    (TEXT, {"instances": [{"title": "ok"}] * (MAX_INSTANCES + 1)}),
    ("toy_tabular", {"inputs": {"taille": 50, "couleur": "vert"}}),
    ("toy_tabular", {"inputs": {"taille": 500, "couleur": "bleu"}}),
    ("toy_tabular", {"inputs": {"taille": "grand", "couleur": "bleu"}}),
])
def test_invalid_input_is_422(client, name, body):
    r = predict(client, name, **body)
    assert r.status_code == 422, r.text
    assert r.json()["detail"]


def test_422_points_to_the_bad_instance(client):
    r = predict(client, TEXT, instances=[{"title": "ok"}, {"title": ""}])
    assert r.json()["detail"][0]["loc"] == ["body", "instances", 1, "title"]


# ---------------------------------------------------------------- /reload

def test_reload_requires_token(client):
    assert client.post("/reload").status_code == 401
    assert client.post("/reload", headers={"Authorization": "Bearer faux"}).status_code == 401


def test_reload_disabled_without_token(models_dir):
    assert TestClient(create_app(Settings(models_dir=models_dir))).post("/reload").status_code == 503


def test_reload_picks_up_new_and_broken_models(client, models_dir):
    # déposer un dossier de modèle puis /reload : il est servi sans redémarrer ni toucher au code
    write_tabular_model(models_dir, "new_model")
    write_tabular_model(models_dir, "broken")
    (models_dir / "broken" / "model.joblib").write_bytes(b"pas un modele")
    assert "new_model" not in [m["name"] for m in client.get("/models").json()]

    r = client.post("/reload", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200
    assert "new_model" in r.json()["models"] and "broken" in r.json()["errors"]
    assert "new_model" in [m["name"] for m in client.get("/models").json()]
    assert predict(client, "new_model", inputs={"taille": 10, "couleur": "rouge"}).status_code == 200
    assert "broken" in client.get("/health").json()["errors"]


# ---------------------------------------------------------------- tous les modèles livrés

def _requires(model_dir):
    """Un modèle est sauté si la bibliothèque de son framework manque : torch pour « transformers » (absent de la
    CI et de l'image Docker), onnxruntime pour « onnx »."""
    import importlib.util
    needed = {"transformers": "torch", "onnx": "onnxruntime"}.get(read_metadata(model_dir).framework)
    if needed and importlib.util.find_spec(needed) is None:
        return pytest.mark.skip(reason=f"{needed} absent")
    return []


@pytest.mark.parametrize("model_dir", [pytest.param(d, marks=_requires(d), id=d.name) for d in model_dirs(MODELS_DIR)])
def test_every_delivered_model_serves_a_prediction(model_dir, tmp_path):
    # un modèle ajouté dans models/ est testé ici sans écrire de nouveau test
    shutil.copytree(model_dir, tmp_path / model_dir.name)
    client = TestClient(create_app(Settings(models_dir=tmp_path)))
    assert client.get("/health").json()["errors"] == {}
    meta = read_metadata(model_dir)
    r = predict(client, meta.name, inputs=example_instance(meta.input_schema))
    assert r.status_code == 200, r.text
    [pred] = r.json()["predictions"]
    assert len(pred["top"]) == meta.top_k
    assert all(t["label"] in meta.labels and 0 <= t["proba"] <= 1 for t in pred["top"])
