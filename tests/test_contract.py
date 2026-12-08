"""Tests of the API contract: what any client of the API can rely on."""

import json

import pytest
from fastapi.testclient import TestClient

from app.api import CONTRACT_EXAMPLE, app
from claim_amount import predict as claim_module
from frequence import predict as frequency_module
from frequence.preprocessing import prepare_contract

client = TestClient(app)

PREDICTION_ROUTES = [
    "/predict_frequency",
    "/predict_claim_amount",
    "/predict_premium",
]

needs_models = pytest.mark.skipif(
    not (frequency_module.MODEL_PATH.is_file() and claim_module.MODEL_PATH.is_file()),
    reason="Trained models missing",
)


def post_raw(route, body):
    """Send a text body as it is, to test content that is not valid JSON."""
    return client.post(route, content=body, headers={"content-type": "application/json"})


# ------------------------------------------------------------
# Unit test: data preparation, without the API
# ------------------------------------------------------------

def test_frequency_preparation_builds_46_variables(contract):
    assert prepare_contract(contract).shape == (1, 46)


# ------------------------------------------------------------
# Documentation
# ------------------------------------------------------------

def test_openapi_lists_the_routes():
    paths = client.get("/openapi.json").json()["paths"]

    assert set(PREDICTION_ROUTES + ["/health"]) <= set(paths)


def test_swagger_page_is_available():
    assert client.get("/docs").status_code == 200


def test_documentation_example_is_complete():
    schema = client.get("/openapi.json").json()["components"]["schemas"]["Contrat"]

    # A missing field would make "Try it out" fail in /docs.
    assert schema["examples"] == [CONTRACT_EXAMPLE]


# ------------------------------------------------------------
# Invalid inputs: always a 422, never a 500
# ------------------------------------------------------------

@pytest.mark.parametrize("route", PREDICTION_ROUTES)
@pytest.mark.parametrize("body", ["", "{}", "[]", "{not json"])
def test_unusable_body_is_rejected(route, body):
    assert post_raw(route, body).status_code == 422


@pytest.mark.parametrize("route", PREDICTION_ROUTES)
@pytest.mark.parametrize(
    "field, value",
    [
        ("bonus", "0.5"),  # text instead of a number
        ("bonus", True),  # boolean instead of a number
        ("code_postal", 36233),  # number instead of text
        ("age_conducteur1", -5),  # below the minimum
        ("age_conducteur1", 500),  # above the maximum
        ("bonus", None),  # null on a field that does not accept it
    ],
)
def test_invalid_value_is_rejected(route, contract, field, value):
    contract[field] = value

    response = client.post(route, json=contract)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


@pytest.mark.parametrize("route", PREDICTION_ROUTES)
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nan_and_infinity_are_rejected(route, contract, value):
    contract["bonus"] = value

    # json.dumps writes NaN and Infinity, which the test client refuses to send.
    assert post_raw(route, json.dumps(contract)).status_code == 422


@pytest.mark.parametrize("route", PREDICTION_ROUTES)
def test_missing_field_is_rejected(route, contract):
    del contract["bonus"]

    assert client.post(route, json=contract).status_code == 422


# ------------------------------------------------------------
# Missing model: the service is unavailable
# ------------------------------------------------------------

@pytest.mark.parametrize("route", PREDICTION_ROUTES)
def test_missing_model_gives_503(route, contract, tmp_path, monkeypatch):
    for module in (frequency_module, claim_module):
        monkeypatch.setattr(module, "MODEL_PATH", tmp_path / "absent.joblib")
        module.load_model.cache_clear()  # forget a model already in memory

    response = client.post(route, json=contract)

    assert response.status_code == 503
    assert response.json() == {"detail": "Model unavailable."}


# ------------------------------------------------------------
# Integration: the API with the real models
# ------------------------------------------------------------

@needs_models
@pytest.mark.parametrize("nullable", [False, True])
def test_premium_with_real_models(contract, nullable):
    if nullable:
        contract["sex_conducteur2"] = None
        contract["anciennete_vehicule"] = None

    response = client.post("/predict_premium", json=contract)
    result = response.json()

    assert response.status_code == 200
    assert set(result) == {"frequency", "claim_amount", "premium"}
    assert all(isinstance(value, float) for value in result.values())
    assert 0 <= result["frequency"] <= 1
    assert result["claim_amount"] >= 0
    assert result["premium"] == pytest.approx(
        result["frequency"] * result["claim_amount"]
    )


@needs_models
def test_the_three_routes_agree(contract):
    frequency = client.post("/predict_frequency", json=contract).json()
    amount = client.post("/predict_claim_amount", json=contract).json()
    premium = client.post("/predict_premium", json=contract).json()

    assert premium["frequency"] == frequency["frequency"]
    assert premium["claim_amount"] == amount["claim_amount"]


@needs_models
@pytest.mark.parametrize("route", PREDICTION_ROUTES)
def test_same_input_gives_same_prediction(route, contract):
    first = client.post(route, json=contract).json()
    second = client.post(route, json=contract).json()

    assert first == second


@needs_models
def test_premium_without_optional_values(contract):
    for field in ("id_client", "id_vehicule", "id_contrat"):
        del contract[field]
    for field in (
        "freq_paiement",
        "sex_conducteur2",
        "anciennete_vehicule",
        "age_conducteur2",
        "anciennete_permis2",
    ):
        contract[field] = None

    response = client.post("/predict_premium", json=contract)

    assert response.status_code == 200
    assert response.json()["premium"] >= 0
