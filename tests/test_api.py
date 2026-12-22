"""Schema tests for the FastAPI service."""
from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)


def test_health_ok():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_valid_passenger_returns_probability():
    valid = {"pclass": 1, "sex": "female", "age": 38.0,
             "sibsp": 1, "parch": 0, "fare": 71.3, "embarked": "C"}
    r = client.post("/predict", json=valid)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert isinstance(body["survived"], bool)


def test_invalid_passenger_is_rejected():
    # pclass=5 is not in {1,2,3} and sex is wrong type -> 422 from Pydantic
    invalid = {"pclass": 5, "sex": 123, "fare": -10}
    r = client.post("/predict", json=invalid)
    assert r.status_code == 422
