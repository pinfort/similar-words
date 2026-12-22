import pytest
from fastapi.testclient import TestClient
from test_engine import LABELS, PIECES, VECTORS, FakeTokenizer

from similar_words.api import create_app
from similar_words.engine import SearchEngine


@pytest.fixture
def client(tmp_path):
    engine = SearchEngine(VECTORS, LABELS, FakeTokenizer(PIECES))
    with TestClient(create_app(engine, tmp_path / "none")) as client:
        yield client


def test_similar(client):
    body = client.get("/api/similar", params={"q": " 犬 ", "limit": 2}).json()
    assert body["query"] == "犬"
    assert body["tokens"] == [{"id": 1, "text": "犬", "used": True}]
    assert [r["rank"] for r in body["results"]] == [1, 2]
    assert set(body["results"][0]) == {
        "rank", "word", "token", "token_id", "score", "direction"
    }


@pytest.mark.parametrize("params", [{}, {"q": "  "}, {"q": "犬", "limit": 0}, {"q": "あ" * 101}])
def test_bad_request(client, params):
    assert client.get("/api/similar", params=params).status_code == 422
