"""Tests of the API: routes, responses, errors, documentation and startup.

The models are replaced by fake ones (see test_models.py for the real ones).
"""

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import api as api_module
from app.api import CONTRACT_EXAMPLE, app
from claim_amount import predict as claim_module
from frequence import predict as frequency_module

client = TestClient(app)
test_model_error_becomes_422
PREDICTION_ROUTES = ["/predict_frequency", "/predict_amount", "/predict"]


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "route, expected",
    [
        ("/predict_frequency", {"frequency": 0.1}),
        ("/predict_amount", {"amount": 2000.0}),
        ("/predict", {"frequency": 0.1, "amount": 2000.0, "premium": 200.0}),
    ],
)
def test_prediction_response(route, expected, contract, fake_models):
    response = client.post(route, json=contract)

    assert response.status_code == 200
    assert response.json() == pytest.approx(expected)


@pytest.mark.parametrize("route", PREDICTION_ROUTES)
def test_model_error_becomes_422(route, contract, monkeypatch):
    def failing_prediction(data):
        raise ValueError("Unusable value")

    monkeypatch.setattr(api_module, "predict_frequency", failing_prediction)
    monkeypatch.setattr(api_module, "predict_claim_amount", failing_prediction)

    assert client.post(route, json=contract).status_code == 422


@pytest.mark.parametrize("route", PREDICTION_ROUTES)
def test_missing_model_gives_503(route, contract, tmp_path, monkeypatch):
    for module in (frequency_module, claim_module):
        monkeypatch.setattr(module, "MODEL_PATH", tmp_path / "absent.joblib")
        module.load_model.cache_clear()  # forget a model already in memory

    response = client.post(route, json=contract)

    assert response.status_code == 503
    assert response.json() == {"detail": "Model unavailable."}


# test for documentation 

def test_openapi_lists_the_routes():
    paths = client.get("/openapi.json").json()["paths"]

    assert set(PREDICTION_ROUTES + ["/health"]) <= set(paths)


def test_swagger_page_is_available():
    assert client.get("/docs").status_code == 200


def test_documentation_example_is_complete():
    schema = client.get("/openapi.json").json()["components"]["schemas"]["Contrat"]

    # A missing field would make "Try it out" fail in /docs.
    assert schema["examples"] == [CONTRACT_EXAMPLE]

# Test If API works with both good databse and false database

@pytest.mark.parametrize("database_fails", [False, True])
def test_tables_are_prepared_at_startup(database_fails, monkeypatch):
    calls = []

    def fake_setup():
        calls.append(True)
        if database_fails:
            raise psycopg.OperationalError("unreachable")

    monkeypatch.setattr(api_module, "setup_database", fake_setup)
    monkeypatch.setenv("DATABASE_URL", "postgresql://not-used")

    # "with" starts the application, like a real server.
    with TestClient(app) as started_client:
        assert started_client.get("/health").status_code == 200

    assert calls == [True]
