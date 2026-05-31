import pytest
from sklearn.datasets import load_iris

from app.main import create_app


@pytest.fixture()
def client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "ok"


def test_predict_returns_known_label(client):
    sample = load_iris().data[0].tolist()
    resp = client.post("/predict", json={"features": sample})
    body = resp.get_json()
    assert resp.status_code == 200
    assert body["label"] in ("setosa", "versicolor", "virginica")
    assert body["prediction"] == 0
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_rejects_non_json(client):
    resp = client.post("/predict", data="not json", content_type="text/plain")
    assert resp.status_code == 415


def test_predict_missing_features_field(client):
    resp = client.post("/predict", json={"foo": 1})
    assert resp.status_code == 400
    assert "features" in resp.get_json()["error"]


def test_predict_wrong_feature_count(client):
    resp = client.post("/predict", json={"features": [1.0, 2.0]})
    assert resp.status_code == 400


def test_predict_rejects_non_numeric(client):
    resp = client.post("/predict", json={"features": ["a", "b", "c", "d"]})
    assert resp.status_code == 400


def test_predict_empty_body(client):
    resp = client.post("/predict", json={})
    assert resp.status_code == 400
