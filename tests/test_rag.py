from fastapi.testclient import TestClient

from app.main import app
from app.rag_engine import chunk_text, cosine_similarity, retrieve_top_k

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "cloudrag-ops"


def test_chunk_text_with_overlap():
    pages = [(1, "A" * 1000)]
    chunks = chunk_text(pages, chunk_size=400, overlap=100)
    assert len(chunks) == 3
    assert chunks[0]["page"] == 1
    assert chunks[0]["chunk_index"] == 0
    assert len(chunks[0]["text"]) == 400


def test_cosine_similarity():
    assert abs(cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-5
    assert abs(cosine_similarity([1.0, 0.0], [0.0, 1.0]) - 0.0) < 1e-5
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_retrieve_top_k_ordering():
    candidates = [
        {"doc_id": "d1", "text": "irrelevant", "embedding": [0.0, 1.0]},
        {"doc_id": "d2", "text": "best match", "embedding": [1.0, 0.0]},
        {"doc_id": "d3", "text": "partial match", "embedding": [0.8, 0.2]},
    ]
    top = retrieve_top_k([1.0, 0.0], candidates, top_k=2)
    assert len(top) == 2
    assert top[0]["doc_id"] == "d2"
    assert top[1]["doc_id"] == "d3"
    assert top[0]["score"] > top[1]["score"]