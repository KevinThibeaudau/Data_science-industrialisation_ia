"""Tests of the input contract: which data the API accepts or rejects.

Every rule is checked on the three prediction routes. The models are fake ones.
"""

import json

import pytest
from fastapi.testclient import TestClient

from app.api import CONTRACT_EXAMPLE, app

client = TestClient(app)

PREDICTION_ROUTES = ["/predict_frequency", "/predict_amount", "/predict"]

# The 22 mandatory fields. Written out on purpose: making one of them
# optional by mistake must break the tests.
REQUIRED_FIELDS = [
    "bonus",
    "type_contrat",
    "duree_contrat",
    "anciennete_info",
    "paiement",
    "utilisation",
    "code_postal",
    "conducteur2",
    "age_conducteur1",
    "sex_conducteur1",
    "anciennete_permis1",
    "cylindre_vehicule",
    "din_vehicule",
    "essence_vehicule",
    "marque_vehicule",
    "modele_vehicule",
    "debut_vente_vehicule",
    "fin_vente_vehicule",
    "vitesse_vehicule",
    "type_vehicule",
    "prix_vehicule",
    "poids_vehicule",
]

# May be omitted or null: no model uses them.
IDENTIFIERS = ["id_client", "id_vehicule", "id_contrat"]

# May be null, but must be present.
NULLABLE_FIELDS = [
    "freq_paiement",
    "sex_conducteur2",
    "anciennete_vehicule",
    "age_conducteur2",
    "anciennete_permis2",
]


def post_raw(route, body):
    """Send a text body as it is, to test content that is not valid JSON."""
    return client.post(route, content=body, headers={"content-type": "application/json"})


def without(contract, field):
    return {name: value for name, value in contract.items() if name != field}


def assert_rejected(response, field):
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


def test_every_field_is_classified():
    fields = REQUIRED_FIELDS + IDENTIFIERS + NULLABLE_FIELDS

    # A new field must be added to one of the three lists.
    assert sorted(fields) == sorted(CONTRACT_EXAMPLE)


@pytest.mark.parametrize("route", PREDICTION_ROUTES)
@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_required_field_cannot_be_missing_or_null(route, field, contract):
    assert_rejected(client.post(route, json=without(contract, field)), field)
    assert_rejected(client.post(route, json={**contract, field: None}), field)


@pytest.mark.parametrize("route", PREDICTION_ROUTES)
@pytest.mark.parametrize("field", IDENTIFIERS)
def test_identifier_is_optional(route, field, contract, fake_models):
    assert client.post(route, json=without(contract, field)).status_code == 200
    assert client.post(route, json={**contract, field: None}).status_code == 200


@pytest.mark.parametrize("route", PREDICTION_ROUTES)
@pytest.mark.parametrize("field", NULLABLE_FIELDS)
def test_nullable_field(route, field, contract, fake_models):
    assert client.post(route, json={**contract, field: None}).status_code == 200
    assert_rejected(client.post(route, json=without(contract, field)), field)


@pytest.mark.parametrize("route", PREDICTION_ROUTES)
@pytest.mark.parametrize(
    "field, value",
    [
        ("bonus", "0.5"),  # text instead of a number
        ("bonus", True),  # boolean instead of a number
        ("code_postal", 36233),  # number instead of text
        ("age_conducteur1", -5),  # below the minimum
        ("age_conducteur1", 500),  # above the maximum
    ],
)
def test_invalid_value_is_rejected(route, contract, field, value):
    assert_rejected(client.post(route, json={**contract, field: value}), field)


@pytest.mark.parametrize("route", PREDICTION_ROUTES)
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nan_and_infinity_are_rejected(route, contract, value):
    contract["bonus"] = value

    # json.dumps writes NaN and Infinity, which the test client refuses to send.
    assert post_raw(route, json.dumps(contract)).status_code == 422


@pytest.mark.parametrize("route", PREDICTION_ROUTES)
@pytest.mark.parametrize("body", ["", "{}", "[]", "{not json"])
def test_unusable_body_is_rejected(route, body):
    assert post_raw(route, body).status_code == 422
