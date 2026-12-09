from fastapi.testclient import TestClient

from api.main import app, top_tags

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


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
