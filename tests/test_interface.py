"""Tests of the Gradio interface functions."""

import json
from typing import get_args

import gradio as gr
import pytest

from app import interface as interface_module
from app.api import Contrat
from app.interface import (
    CHOICES,
    EXEMPLE,
    calculer_prime,
    calculer_prime_json,
    field_label,
    predire_contrat,
)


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
    values = {**EXEMPLE, "code_postal": ""}

    with pytest.raises(gr.Error) as error:
        calculer_prime(*values.values())

    assert "- code_postal:" in error.value.message


def test_form_marks_exactly_the_required_fields():
    marked = {name for name in EXEMPLE if field_label(name).endswith("*")}
    fields = Contrat.model_fields

    assert marked == {
        name for name in EXEMPLE if type(None) not in get_args(fields[name].annotation)
    }
    assert len(marked) == 22


def test_demo_values_are_in_the_drop_down_lists():
    for name, choices in CHOICES.items():
        assert EXEMPLE[name] is None or EXEMPLE[name] in choices


def test_form_shows_the_three_results(fake_models):
    # The frequency is displayed as a percentage.
    assert calculer_prime(*EXEMPLE.values()) == (10.0, 2000.0, 200.0)


def test_json_import(contract, tmp_path, fake_models):
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(contract), encoding="utf-8")

    assert calculer_prime_json(str(path)) == (10.0, 2000.0, 200.0)


@pytest.mark.parametrize("content", ["{not json", "[]"])
def test_unusable_json_file(content, tmp_path):
    path = tmp_path / "contract.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(gr.Error):
        calculer_prime_json(str(path))


def test_json_import_without_file():
    with pytest.raises(gr.Error):
        calculer_prime_json(None)
