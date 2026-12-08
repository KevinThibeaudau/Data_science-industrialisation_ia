"""Setup shared by all tests. pytest loads this file automatically."""

import pytest

from app import api as api_module
from app.api import CONTRACT_EXAMPLE
from frequence import monitoring


@pytest.fixture(autouse=True)
def isolate_tests(tmp_path, monkeypatch):
    """Keep the tests away from the real data. Applied to every test."""

    # Predictions are logged in a temporary folder, deleted later by pytest.
    monkeypatch.setattr(monitoring, "LOG_FILE", tmp_path / "predictions.jsonl")

    # Without this variable, nothing is saved in a PostgreSQL database.
    monkeypatch.delenv("DATABASE_URL", raising=False)


@pytest.fixture
def contract():
    """A valid contract (the example of the assignment), copied for each test."""
    return dict(CONTRACT_EXAMPLE)


@pytest.fixture
def fake_models(monkeypatch):
    """Replace both models, to test the code around them with known values."""
    monkeypatch.setattr(api_module, "predict_frequency", lambda contract: 0.1)
    monkeypatch.setattr(api_module, "predict_claim_amount", lambda contract: 2000.0)
