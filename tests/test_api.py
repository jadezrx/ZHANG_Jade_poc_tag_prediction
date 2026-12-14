from fastapi.testclient import TestClient

from api.main import app, top_tags

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert isinstance(body["model_version"], int)


def test_predict_single():
    r = client.post("/predict", json={"title": "How to parse JSON in Python?"})
    assert r.status_code == 200
    tags = r.json()["tags"]
    assert len(tags) == 3
    assert all(t["tag"] in top_tags for t in tags)
    assert tags[0]["proba"] >= tags[1]["proba"] >= tags[2]["proba"]


def test_predict_batch():
    titles = ["SELECT with JOIN in MySQL", "Android RecyclerView not showing"]
    r = client.post("/predict/batch", json={"titles": titles})
    assert r.status_code == 200
    results = r.json()["results"]
    assert [res["title"] for res in results] == titles
    assert all(len(res["tags"]) == 3 for res in results)


def test_batch_matches_single():
    title = "How to parse JSON in Python?"
    single = client.post("/predict", json={"title": title}).json()
    batch = client.post("/predict/batch", json={"titles": [title]}).json()["results"][0]
    assert single == batch


def test_empty_title_rejected():
    assert client.post("/predict", json={"title": ""}).status_code == 422


def test_empty_batch_rejected():
    assert client.post("/predict/batch", json={"titles": []}).status_code == 422


def test_tags():
    r = client.get("/tags")
    assert r.status_code == 200
    assert r.json() == top_tags


def test_models():
    r = client.get("/models")
    assert r.status_code == 200
    keys = [m["key"] for m in r.json()]
    assert keys[0] == "ml"
    ml = r.json()[0]
    assert ml["version"] >= 1 and ml["n_train"] > 0 and ml["trained_at"]
    assert set(keys) <= {"ml", "bert"}


def test_explicit_default_model():
    title = "How to parse JSON in Python?"
    default = client.post("/predict", json={"title": title}).json()
    explicit = client.post("/predict", json={"title": title, "model": "ml"}).json()
    assert default == explicit


def test_unknown_model():
    r = client.post("/predict", json={"title": "How to parse JSON in Python?", "model": "nope"})
    assert r.status_code == 404
