# Black box : requêtes HTTP sur l'API lancée (docker compose en local, Render en preprod). Rien du projet n'est importé.
"""Smoke tests : l'API répond, sert ses modèles, et refuse proprement les mauvaises requêtes.

    docker compose up -d --build
    python -m pytest -m system tests/system --base-url http://localhost:8000
"""


def example_instance(fields: list[dict]) -> dict | None:
    """Une entrée valide depuis input_schema (premier exemple, sinon valeur synthétique) ; None si impossible."""
    instance = {}
    for f in fields:
        if f.get("examples"):
            instance[f["name"]] = f["examples"][0]
        elif f["type"] == "text":
            instance[f["name"]] = "x" * max(f.get("min_length") or 1, 1)
        elif f["type"] in ("number", "integer"):
            low = f["minimum"] if f.get("minimum") is not None else 0
            high = f["maximum"] if f.get("maximum") is not None else low + 1
            value = (low + high) / 2
            instance[f["name"]] = int(value) if f["type"] == "integer" else value
        elif f["type"] == "category":
            instance[f["name"]] = f["choices"][0]
        elif f["type"] == "boolean":
            instance[f["name"]] = True
        else:                               # image : pas d'entrée synthétique
            return None
    return instance


def test_health(api, request):
    response = api.get("/health")
    assert response.status_code == 200
    health = response.json()
    assert health["status"] == "ok"
    assert health["models"], "aucun modèle chargé"
    if expected_env := request.config.getoption("--expected-env"):
        assert health["env"] == expected_env
    if expected_commit := request.config.getoption("--expected-commit"):
        commit = health.get("commit") or ""
        assert commit and (commit.startswith(expected_commit) or expected_commit.startswith(commit)), \
            f"commit servi {commit!r}, attendu {expected_commit!r}"


def test_models_listed(api):
    response = api.get("/models")
    assert response.status_code == 200
    assert response.json(), "GET /models est vide"


def test_every_model_predicts(api, models):
    """Chaque modèle servi répond à une entrée construite depuis son input_schema."""
    for meta in models:
        instance = example_instance(meta["input_schema"]["fields"])
        if instance is None:
            continue
        response = api.post(f"/models/{meta['name']}/predict", json={"inputs": instance})
        assert response.status_code == 200, f"{meta['name']} : {response.text}"
        prediction = response.json()["predictions"][0]
        assert prediction["label"] in meta["labels"]
        assert 0 <= prediction["proba"] <= 1


def test_invalid_input_is_422(api, models):
    """Une entrée sans ses champs obligatoires est refusée (422), jamais une erreur serveur."""
    response = api.post(f"/models/{models[0]['name']}/predict", json={"inputs": {}})
    assert response.status_code == 422


def test_unknown_model_is_404(api):
    assert api.get("/models/modele_inexistant").status_code == 404
    assert api.post("/models/modele_inexistant/predict", json={"inputs": {}}).status_code == 404


def test_reload_requires_token(api):
    """Sans jeton : 401 si RELOAD_TOKEN est défini, 503 si /reload est désactivé."""
    assert api.post("/reload").status_code in (401, 503)
