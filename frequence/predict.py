
"""Prediction with the already trained XGBoost model."""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .preprocessing import prepare_contract
from .monitoring import sauvegarder_prediction


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "artifacts" / "modele_frequence.joblib"


@lru_cache(maxsize=1)
def load_model():
    """Load the trained XGBoost pipeline only once."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    # Only load a trusted joblib file.
    artifact = joblib.load(MODEL_PATH)

    if artifact.get("features") != "etendu":
        raise ValueError("The model does not use the 'etendu' group.")

    if artifact.get("baseline"):
        raise ValueError("The model uses a constant baseline.")

    if artifact.get("calibration") != "aucune":
        raise ValueError("This version expects a model without calibration.")

    if artifact.get("pipeline") is None:
        raise ValueError("No XGBoost pipeline found.")

    return artifact["pipeline"]


def predict_frequency(contract):
    """Return the probability of at least one claim."""

    model = load_model()

    # Prepare the 46 variables of the contract.
    x = prepare_contract(contract)

    # Match the columns learned during training.
    expected = list(model.feature_names_in_)

    missing = sorted(set(expected) - set(x.columns))
    extra = sorted(set(x.columns) - set(expected))

    if missing or extra:
        raise ValueError(
            f"Inconsistent columns: missing={missing}, extra={extra}"
        )

    x = x[expected]

    # Column 1 corresponds to P(claim).
    probability = float(model.predict_proba(x)[0, 1])

    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Invalid probability.")

    sauvegarder_prediction(contract, probability)

    return probability


if __name__ == "__main__":

    # Test with the first contract of test.csv.
    test_path = PROJECT_DIR / "data" / "test.csv"

    test = pd.read_csv(
        test_path,
        dtype={"code_postal": "string"},
        low_memory=False,
    )

    contract = test.iloc[0].to_dict()

    probability = predict_frequency(contract)

    print(f"Claim probability: {probability:.6f} ({probability:.2%})")
