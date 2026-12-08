"""Tests of the two models: data preparation, training and predictions."""

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api import app
from claim_amount import predict as claim_module
from claim_amount import train as train_module
from claim_amount.preprocessing import clean
from claim_amount.selection import select_variables
from frequence import predict as frequency_module
from frequence.preprocessing import prepare_contract

client = TestClient(app)

needs_models = pytest.mark.skipif(
    not (frequency_module.MODEL_PATH.is_file() and claim_module.MODEL_PATH.is_file()),
    reason="Trained models missing",
)

# Changes applied to the example contract, to cover different clients.
PROFILES = {
    "one_driver": {},
    "two_drivers": {
        "conducteur2": "Yes",
        "age_conducteur2": 45,
        "sex_conducteur2": "F",
        "anciennete_permis2": 20,
    },
    "young_driver": {"age_conducteur1": 18, "anciennete_permis1": 0},
    "unknown_brand": {"type_vehicule": "Commercial", "marque_vehicule": "OTHER"},
    "optional_values_empty": {
        "id_client": None,
        "id_vehicule": None,
        "id_contrat": None,
        "freq_paiement": None,
        "sex_conducteur2": None,
        "anciennete_vehicule": None,
        "age_conducteur2": None,
        "anciennete_permis2": None,
    },
}


# ------------------------------------------------------------
# Frequency model: data preparation
# ------------------------------------------------------------

def test_frequency_preparation_builds_46_variables(contract):
    assert prepare_contract(contract).shape == (1, 46)


def test_frequency_preparation_without_second_driver(contract):
    variables = prepare_contract(contract).iloc[0]

    assert variables["conducteur2_present"] == 0
    assert variables["sex_conducteur2"] == "Aucun"
    assert pd.isna(variables["ecart_age_conducteurs"])


def test_frequency_preparation_with_second_driver(contract):
    contract.update(PROFILES["two_drivers"])

    variables = prepare_contract(contract).iloc[0]

    assert variables["conducteur2_present"] == 1
    assert variables["ecart_age_conducteurs"] == 40  # 85 - 45
    assert variables["age_min_conducteurs"] == 45


# ------------------------------------------------------------
# Claim amount model: cleaning and training on synthetic data
# ------------------------------------------------------------

def make_contracts(n, seed=0):
    """Synthetic contracts. The amount depends on the bonus and the vehicle type."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "id_client": [f"A{i:08d}" for i in range(n)],
            "id_vehicule": "V01",
            "id_contrat": [f"A{i:08d}-V01" for i in range(n)],
            "bonus": rng.uniform(0.5, 1.5, n),
            "type_contrat": rng.choice(["Maxi", "Mini"], n),
            "duree_contrat": rng.integers(1, 40, n),
            "anciennete_info": rng.integers(0, 20, n),
            "freq_paiement": rng.choice(["Monthly", "Biannual"], n),
            "paiement": rng.choice(["Yes", "No"], n),
            "utilisation": rng.choice(["Retired", "WorkPrivate"], n),
            "code_postal": rng.choice(["36233", "01001", "75001"], n),
            "conducteur2": rng.choice(["Yes", "No"], n),
            "age_conducteur1": rng.integers(20, 90, n),
            "age_conducteur2": rng.integers(20, 90, n),
            "sex_conducteur1": rng.choice(["M", "F"], n),
            "sex_conducteur2": rng.choice(["M", "F"], n),
            "anciennete_permis1": rng.integers(0, 60, n),
            "anciennete_permis2": rng.integers(0, 60, n),
            "anciennete_vehicule": rng.integers(0, 20, n),
            "cylindre_vehicule": rng.integers(900, 3000, n),
            "din_vehicule": rng.integers(50, 300, n),
            "essence_vehicule": rng.choice(["Gasoline", "Diesel"], n),
            "marque_vehicule": rng.choice(["PEUGEOT", "RENAULT"], n),
            "modele_vehicule": rng.choice(["306", "CLIO"], n),
            "debut_vente_vehicule": rng.integers(0, 20, n),
            "fin_vente_vehicule": rng.integers(0, 20, n),
            "vitesse_vehicule": rng.integers(120, 250, n),
            "type_vehicule": rng.choice(["Tourism", "Utility"], n),
            "prix_vehicule": rng.integers(8000, 60000, n),
            "poids_vehicule": rng.integers(800, 2000, n),
        }
    )
    log_amount = (
        6
        + 0.8 * (df["bonus"] - 1)
        + 0.5 * (df["type_vehicule"] == "Utility")
        + rng.normal(0, 0.3, n)
    )
    claims = rng.random(n) < 0.5
    df["montant_sinistre"] = np.where(claims, np.exp(log_amount), 0.0)
    return df


@pytest.fixture(scope="module")
def raw_train():
    return make_contracts(600)


@pytest.fixture
def trained_model(raw_train, tmp_path, monkeypatch):
    """Train on synthetic data and point the prediction code to the saved file."""
    artifact = train_module.train(raw_train)
    path = tmp_path / "claim_amount_model.joblib"
    joblib.dump(artifact, path)

    monkeypatch.setattr(claim_module, "MODEL_PATH", path)
    claim_module.load_model.cache_clear()
    yield artifact
    claim_module.load_model.cache_clear()


def test_clean_handles_missing_values(contract):
    contract.update(code_postal=None, anciennete_vehicule=None)

    cleaned = clean(pd.DataFrame([contract]))

    assert np.isnan(cleaned.loc[0, "anciennete_vehicule"])
    assert pd.isna(cleaned.loc[0, "departement"])
    assert "sex_conducteur1" not in cleaned.columns


def test_clean_second_driver_absent(contract):
    cleaned = clean(pd.DataFrame([contract]))

    assert np.isnan(cleaned.loc[0, "age_conducteur2"])
    assert np.isnan(cleaned.loc[0, "anciennete_permis2"])
    assert cleaned.loc[0, "departement"] == "36"


def test_clean_impossible_values(contract):
    contract.update(anciennete_permis1=111, poids_vehicule=0)

    cleaned = clean(pd.DataFrame([contract]))

    assert np.isnan(cleaned.loc[0, "anciennete_permis1"])
    assert np.isnan(cleaned.loc[0, "poids_vehicule"])


def test_clean_missing_field(contract):
    del contract["bonus"]

    with pytest.raises(ValueError, match="bonus"):
        clean(pd.DataFrame([contract]))


def test_select_variables_threshold(raw_train):
    claims = clean(raw_train)
    claims = claims[claims["montant_sinistre"] > 0]

    loose = select_variables(claims, 0.20)
    strict = select_variables(claims, 0.001)

    assert "bonus" in strict
    assert "type_vehicule" in strict
    assert set(strict) <= set(loose)


def test_train_then_predict(contract, trained_model):
    assert trained_model["variables"]
    assert trained_model["correction"] > 0
    assert "sex_conducteur1" not in trained_model["variables"]

    amount = claim_module.predict_claim_amount(contract)

    assert isinstance(amount, float)
    assert 0 < amount < 100_000


def test_trained_model_accepts_unseen_and_missing_values(contract, trained_model):
    contract.update(marque_vehicule="UNKNOWN BRAND", code_postal=None)

    assert np.isfinite(claim_module.predict_claim_amount(contract))


# ------------------------------------------------------------
# The two served models, through the API
# ------------------------------------------------------------

@needs_models
@pytest.mark.parametrize("profile", PROFILES)
def test_served_models(profile, contract):
    contract.update(PROFILES[profile])

    frequency = client.post("/predict_frequency", json=contract)
    amount = client.post("/predict_amount", json=contract)
    premium = client.post("/predict", json=contract)

    assert [r.status_code for r in (frequency, amount, premium)] == [200] * 3
    result = premium.json()
    assert 0 <= result["frequency"] <= 1
    assert result["amount"] >= 0
    assert result["premium"] == pytest.approx(result["frequency"] * result["amount"])
    # The three routes agree.
    assert result["frequency"] == frequency.json()["frequency"]
    assert result["amount"] == amount.json()["amount"]


@needs_models
def test_same_input_gives_same_prediction(contract):
    first = client.post("/predict", json=contract).json()
    second = client.post("/predict", json=contract).json()

    assert first == second
