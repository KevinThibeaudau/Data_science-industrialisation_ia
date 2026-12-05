"""Tests of the Gradio interface functions."""

import gradio as gr
import pytest

from app.interface import predire_contrat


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
