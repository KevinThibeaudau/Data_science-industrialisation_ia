"""Tests of the prediction storage, with a fake connection."""

from unittest.mock import MagicMock

from app import database as database_module


def test_missing_contract_identifier_is_generated(monkeypatch):
    connection = MagicMock()
    monkeypatch.setattr(database_module, "get_connection", lambda: connection)

    database_module.save_prediction({"id_contrat": None}, 0.1, 100, 10, 1, "v1")

    execute = connection.__enter__.return_value.execute
    assert execute.call_args.args[1][0].startswith("AUTO-")
