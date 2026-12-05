
"""Logging of the contracts sent for prediction."""

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
LOG_FILE = PROJECT_DIR / "monitoring_data" / "predictions.jsonl"

WRITE_LOCK = Lock()


def convertir_valeur(value):
    """Convert a Pandas or NumPy value into a JSON value."""

    if value is None or pd.isna(value):
        return None

    if isinstance(value, np.generic):
        return value.item()

    return value


def sauvegarder_prediction(contract, probability):
    """Append the contract and its prediction to the history file."""

    # Keep all the data received in the contract.
    donnees = {
        key: convertir_valeur(value)
        for key, value in contract.items()
    }

    enregistrement = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "modele": "xgboost_frequence_v2_etendu",
        "contrat": donnees,
        "probabilite_sinistre": float(probability),
    }

    # Create the monitoring folder if needed.
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Append a line without overwriting the previous ones.
    with WRITE_LOCK:
        with LOG_FILE.open("a", encoding="utf-8") as fichier:
            fichier.write(
                json.dumps(enregistrement, ensure_ascii=False)
                + "\n"
            )
