import pytest
from fastapi.testclient import TestClient

from tagsuggest.api import ModelName, create_app
from tagsuggest.client import ApiError, TagSuggestClient, results_to_csv
from tests.test_api import KeywordSuggester


@pytest.fixture
def client():
    app = create_app({ModelName.data_science: KeywordSuggester()}, default_model=ModelName.data_science)
    with TestClient(app) as http:
        yield TagSuggestClient("http://testserver", http=http)


def test_health(client):
    assert client.health()["models"] == ["data_science"]


def test_suggest(client):
    assert client.suggest("Python list", model="data_science")["tags"][0]["tag"] == "python"


def test_suggest_with_threshold(client):
    body = client.suggest("Python list", threshold=0.05)
    assert body["threshold"] == 0.05 and len(body["tags"]) == 3


def test_suggest_batch_with_threshold(client):
    assert client.suggest_batch(b"title\nPython\n", threshold=0.05)["threshold"] == 0.05


def test_suggest_batch(client):
    results = client.suggest_batch(b"title\nPython\nC# generics\n")["results"]
    assert [r["tags"][0]["tag"] for r in results] == ["python", "c#"]


def test_validation_error_is_readable(client):
    with pytest.raises(ApiError, match=r"Erreur 422 : title : String should have at least 1 character"):
        client.suggest("")


def test_plain_error_detail(client):
    with pytest.raises(ApiError, match="Erreur 404 : Model 'bert' is not available"):
        client.suggest("Python", model="bert")


def test_batch_error_detail(client):
    with pytest.raises(ApiError, match="'title' column"):
        client.suggest_batch(b"name\nPython\n")


def test_unreachable_api():
    with pytest.raises(ApiError, match="Impossible de joindre l'API"):
        TagSuggestClient("http://127.0.0.1:9", timeout=2).health()


def test_results_to_csv():
    results = [{"title": "Python, JSON", "tags": [{"tag": "python", "probability": 0.9}, {"tag": "json", "probability": 0.4}]}]
    assert results_to_csv(results).decode() == 'title,suggested_tags\n"Python, JSON",python json\n'
