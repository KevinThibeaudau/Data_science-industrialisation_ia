"""Tests of the Gradio interface functions."""

import gradio as gr
import psycopg
import pytest
from fastapi.testclient import TestClient

from app import api as api_module
from app import interface as interface_module
from app.interface import calculer_prime, predire_contrat


def test_invalid_contract_gives_a_readable_message(contract):
    contract["bonus"] = -24
    del contract["type_contrat"]

    with pytest.raises(gr.Error) as error:
        predire_contrat(contract)

    message = error.value.message
    assert "- bonus: must be greater than or equal to 0 (received -24)" in message
    assert "- type_contrat: Field required" in message
    assert "pydantic.dev" not in message


def test_received_text_is_escaped(contract):
    contract["bonus"] = "<b>x</b>"

    with pytest.raises(gr.Error) as error:
        predire_contrat(contract)

    assert "<b>" not in error.value.message


@pytest.mark.parametrize(
    "action",
    [
        lambda: interface_module.afficher_historique(),
        lambda: interface_module.enregistrer_resultat(1, 0, 0),
        lambda: interface_module.afficher_performances(),
        lambda: interface_module.reinitialiser_performances(True),
    ],
)
def test_missing_database_gives_a_clear_message(action):
    # conftest.py removes DATABASE_URL: there is no database here.
    with pytest.raises(gr.Error) as error:
        action()

    assert "DATABASE_URL" not in error.value.message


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
    with TestClient(api_module.app) as client:
        assert client.get("/health").status_code == 200

    assert calls == [True]

def test_retraining_without_confirmation():

    with pytest.raises(gr.Error, match="Please confirm"):
        interface_module.reentrainer_modele(
            "frequence", True, False
        )


def test_retraining_without_token_configured(monkeypatch):

    monkeypatch.delenv("RETRAIN_ADMIN_TOKEN", raising=False)

    with pytest.raises(gr.Error, match="Unauthorized"):
        interface_module.reentrainer_modele(
            "frequence", True, True
        )


def test_retraining_invalid_token(monkeypatch):

    monkeypatch.setenv("RETRAIN_ADMIN_TOKEN", "test-token")

    with pytest.raises(gr.Error, match="Unauthorized"):
        interface_module.reentrainer_modele(
            "frequence", True, True, "wrong-token"
        )


def test_retraining_valid_token(monkeypatch):

    monkeypatch.setenv("RETRAIN_ADMIN_TOKEN", "test-token")

    def fake_train(modele, demo=False):
        assert modele == "frequence"
        assert demo is True
        return {"statut": "Candidate created"}

    monkeypatch.setattr(
        interface_module,
        "train_candidate",
        fake_train,
    )

    result = interface_module.reentrainer_modele(
        "frequence", True, True, "test-token"
    )

    assert "Candidate created" in result

def test_empty_required_field_in_the_form(contract):
    values = {**interface_module.EXEMPLE, "code_postal": ""}

    with pytest.raises(gr.Error) as error:
        calculer_prime(*values.values())

    assert "- code_postal:" in error.value.message
