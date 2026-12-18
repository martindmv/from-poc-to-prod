import numpy as np
import pytest
from fastapi.testclient import TestClient

from tagsuggest.api import MAX_BATCH_TITLES, ModelName, create_app
from tagsuggest.suggesters import TagSuggester


class KeywordSuggester(TagSuggester):
    """Fake model: a Tag is likely when its name appears in the Title."""

    def __init__(self):
        super().__init__(["c#", "javascript", "python"], threshold=0.5)

    def predict_proba(self, titles):
        return np.array([[0.9 if tag in t.lower() else 0.1 for tag in self.tag_vocabulary] for t in titles])


@pytest.fixture
def client():
    app = create_app({ModelName.data_science: KeywordSuggester()}, default_model=ModelName.data_science)
    with TestClient(app) as c:
        yield c


def csv_file(text: str):
    return {"file": ("titles.csv", text.encode("utf-8"), "text/csv")}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "models": ["data_science"], "default_model": "data_science",
                                            "thresholds": {"data_science": 0.5}}


def test_suggest_single_title(client):
    r = client.post("/suggest", json={"title": "  Python vs JavaScript  "})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "data_science"
    assert body["title"] == "Python vs JavaScript"
    assert [t["tag"] for t in body["tags"]] == ["javascript", "python"]
    assert all(t["probability"] == pytest.approx(0.9) for t in body["tags"])


def test_suggest_uses_the_model_threshold_by_default(client):
    assert client.post("/suggest", json={"title": "Python"}).json()["threshold"] == 0.5


def test_suggest_with_threshold(client):
    r = client.post("/suggest?threshold=0.05", json={"title": "Python list"})
    assert r.status_code == 200
    assert r.json()["threshold"] == 0.05
    assert [t["tag"] for t in r.json()["tags"]] == ["python", "c#", "javascript"]  # 0.1 >= 0.05: every Tag


def test_high_threshold_still_suggests_one_tag(client):
    assert [t["tag"] for t in client.post("/suggest?threshold=1", json={"title": "Python"}).json()["tags"]] == ["python"]


@pytest.mark.parametrize("threshold", ["-0.1", "1.5", "abc"])
def test_suggest_rejects_invalid_threshold(client, threshold):
    assert client.post(f"/suggest?threshold={threshold}", json={"title": "Python"}).status_code == 422


def test_suggest_always_returns_at_least_one_tag(client):
    assert len(client.post("/suggest", json={"title": "Nothing relevant here"}).json()["tags"]) == 1


@pytest.mark.parametrize("payload", [{"title": ""}, {"title": "   "}, {"title": "x" * 301}, {}, {"title": 3}])
def test_suggest_rejects_invalid_title(client, payload):
    assert client.post("/suggest", json=payload).status_code == 422


def test_unknown_model_is_rejected(client):
    assert client.post("/suggest?model=gpt", json={"title": "Python"}).status_code == 422


def test_model_not_loaded_is_404(client):
    r = client.post("/suggest?model=bert", json={"title": "Python"})
    assert r.status_code == 404
    assert "bert" in r.json()["detail"]


def test_batch(client):
    r = client.post("/suggest/batch", files=csv_file('id,title\n1,Python list\n2,"C#, generics"\n'))
    assert r.status_code == 200
    results = r.json()["results"]
    assert [res["title"] for res in results] == ["Python list", "C#, generics"]
    assert [res["tags"][0]["tag"] for res in results] == ["python", "c#"]


def test_batch_with_threshold(client):
    r = client.post("/suggest/batch?threshold=0.05", files=csv_file("title\nPython\n"))
    assert r.json()["threshold"] == 0.05
    assert len(r.json()["results"][0]["tags"]) == 3


def test_batch_accepts_bom_and_header_case(client):
    r = client.post("/suggest/batch", files={"file": ("t.csv", "\ufeffTitle\nPython\n".encode("utf-8"), "text/csv")})
    assert r.status_code == 200
    assert r.json()["results"][0]["tags"][0]["tag"] == "python"


@pytest.mark.parametrize("text, status, detail", [
    ("name\nPython\n", 422, "'title' column"),
    ("title\n", 422, "no rows"),
    ("title\nPython\n\"\"\n", 422, "line(s) [3]"),
    ("", 422, "'title' column"),
])
def test_batch_rejects_malformed_csv(client, text, status, detail):
    r = client.post("/suggest/batch", files=csv_file(text))
    assert r.status_code == status
    assert detail in r.json()["detail"]


def test_batch_rejects_non_utf8(client):
    r = client.post("/suggest/batch", files={"file": ("t.csv", "title\ncafé\n".encode("latin-1"), "text/csv")})
    assert r.status_code == 400


def test_batch_rejects_too_many_titles(client):
    r = client.post("/suggest/batch", files=csv_file("title\n" + "Python\n" * (MAX_BATCH_TITLES + 1)))
    assert r.status_code == 413


def test_batch_requires_a_file(client):
    assert client.post("/suggest/batch").status_code == 422


def test_startup_fails_without_default_model():
    app = create_app({ModelName.bert: KeywordSuggester()}, default_model=ModelName.data_science)
    with pytest.raises(RuntimeError, match="data_science"):
        with TestClient(app):
            pass


def test_real_models_end_to_end():
    """Startup loading of the models saved by the Lab 1 notebooks (skipped if they were not trained here)."""
    from tagsuggest.api import DEFAULT_MODELS_DIR

    if not (DEFAULT_MODELS_DIR / "data_science").is_dir():
        pytest.skip("models not trained")
    with TestClient(create_app()) as c:
        for model in c.get("/health").json()["models"]:
            tags = c.post(f"/suggest?model={model}", json={"title": "How do I parse JSON in Python?"}).json()["tags"]
            assert tags[0]["tag"] == "python"
