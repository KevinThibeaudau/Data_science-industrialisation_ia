

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import api as api_module
from app.api import app

client = TestClient(app)

CONTRAT_VALIDE = {
        "id_client": "A00000001",
        "id_vehicule": "V01",
        "id_contrat": "A00000001-V01",
        "bonus": 0.5,
        "type_contrat": "Maxi",
        "duree_contrat": 29,
        "anciennete_info": 9,
        "freq_paiement": "Biannual",
        "paiement": "No",
        "utilisation": "Retired",
        "code_postal": "36233",
        "conducteur2": "No",
        "age_conducteur1": 85,
        "age_conducteur2": 0,
        "sex_conducteur1": "M",
        "sex_conducteur2": None,
        "anciennete_permis1": 62,
        "anciennete_permis2": 0,
        "anciennete_vehicule": 10,
        "cylindre_vehicule": 1587,
        "din_vehicule": 98,
        "essence_vehicule": "Gasoline",
        "marque_vehicule": "PEUGEOT",
        "modele_vehicule": "306",
        "debut_vente_vehicule": 10,
        "fin_vente_vehicule": 9,
        "vitesse_vehicule": 182,
        "type_vehicule": "Tourism",
        "prix_vehicule": 20700,
        "poids_vehicule": 1210
    }

MODELE_FREQUENCE = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "modele_frequence.joblib"
)

def test_health():
    reponse = client.get("/health")

    assert reponse.status_code == 200
    assert reponse.json() == {"status": "ok"}


def test_contrat_incomplet():
    contrat = {
        "id_client": "A00000001"
    }

    reponse = client.post("/predict_frequency", json=contrat)

    assert reponse.status_code == 422

    erreurs = reponse.json()["detail"]

    assert any(
        erreur["loc"] == ["body", "bonus"]
        for erreur in erreurs
    )

@pytest.mark.skipif(
    not MODELE_FREQUENCE.exists(),
    reason="XGBoost model missing"
)
def test_prediction_frequence():


    reponse = client.post("/predict_frequency", json=CONTRAT_VALIDE)

    assert reponse.status_code == 200

    resultat = reponse.json()

    assert "frequency" in resultat
    assert isinstance(resultat["frequency"], float)
    assert 0 <= resultat["frequency"] <= 1


def test_prediction_frequence_mock(monkeypatch):

    # Function that temporarily replaces XGBoost
    def fausse_prediction(contrat):
        assert contrat["bonus"] == 0.5
        return 0.25

    # Replace the function called by our API
    monkeypatch.setattr(
        api_module,
        "predict_frequency",
        fausse_prediction
    )

    # Send a valid contract to FastAPI
    reponse = client.post(
        "/predict_frequency",
        json=CONTRAT_VALIDE
    )

    # Check the response
    assert reponse.status_code == 200
    assert reponse.json() == {"frequency": 0.25}


def test_age_conducteur_invalide():
    # Start from our valid test contract
    contrat = CONTRAT_VALIDE.copy()

    # Replace a numeric age with text
    contrat["age_conducteur1"] = "unknown"

    # Send the contract to our API
    reponse = client.post(
        "/predict_frequency",
        json=contrat
    )

    # Check that FastAPI rejects the value
    assert reponse.status_code == 422

    # Check that the error concerns the right field
    erreurs = reponse.json()["detail"]

    assert any(
        erreur["loc"] == ["body", "age_conducteur1"]
        for erreur in erreurs
    )


def test_champs_optionnels_null(monkeypatch):
    # Start from a valid contract
    contrat = CONTRAT_VALIDE.copy()

    # Test the two fields that accept null
    contrat["sex_conducteur2"] = None
    contrat["anciennete_vehicule"] = None

    # Mock the prediction to test the API only
    def fausse_prediction(donnees):
        assert donnees["sex_conducteur2"] is None
        assert donnees["anciennete_vehicule"] is None
        return 0.25

    monkeypatch.setattr(
        api_module,
        "predict_frequency",
        fausse_prediction
    )

    reponse = client.post(
        "/predict_frequency",
        json=contrat
    )

    assert reponse.status_code == 200
    assert reponse.json() == {"frequency": 0.25}
