from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["project"] == "SMS Spam Detection and Classification"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert "model_loaded" in response.json()


def test_predict_requires_message():
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_rejects_blank_message():
    response = client.post("/predict", json={"message": "   "})
    # The request schema accepts whitespace, then endpoint rejects it.
    assert response.status_code in (422, 503)
