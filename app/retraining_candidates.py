"""Train candidate models without modifying the active models."""

import argparse
import hashlib
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from claim_amount.config import MODEL_PATH as CLAIM_MODEL_PATH
from claim_amount.train import train as train_claim_amount
from frequence.predict import MODEL_PATH as FREQUENCY_MODEL_PATH
from frequence.preprocessing import NUMERIC, REQUIRED, make_features, x_for

PROJECT_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_DIR / "data" / "train.csv"
CANDIDATES_DIR = PROJECT_DIR / "artifacts" / "candidates"


def load_training_data(demo=False):
    """Load the historical data and, outside demo mode, the approved real feedback."""
    historique = pd.read_csv(
        TRAIN_PATH,
        dtype={
            "code_postal": str,
            "modele_vehicule": str,
            "id_client": str,
            "id_contrat": str,
        },
        low_memory=False,
    )
    colonnes = set(REQUIRED) | {"nombre_sinistres", "montant_sinistre"}
    manquantes = colonnes - set(historique.columns)
    if manquantes:
        raise ValueError(f"Missing historical columns: {sorted(manquantes)}")

    if demo:
        return historique, pd.DataFrame()

    # Local import: demo mode does not need PostgreSQL.
    from app.retraining import get_training_feedback

    nouvelles = pd.DataFrame(get_training_feedback())
    if nouvelles.empty:
        raise ValueError("No real result approved for retraining.")

    identifiants = {"id_client", "id_contrat"}
    manquantes = (colonnes | identifiants) - set(nouvelles.columns)
    if manquantes:
        raise ValueError(f"Missing feedback columns: {sorted(manquantes)}")
    if not identifiants.issubset(historique.columns):
        raise ValueError("Identifiers missing from train: duplicates cannot be checked.")

    for col in identifiants:
        nouvelles[col] = nouvelles[col].astype("string").str.strip()
        if nouvelles[col].isna().any() or nouvelles[col].eq("").any():
            raise ValueError(f"Missing identifier: {col}")

    if nouvelles["id_contrat"].duplicated().any():
        raise ValueError("Duplicate contracts in the new observations.")
    connus = set(historique["id_contrat"].dropna().astype(str).str.strip())
    if nouvelles["id_contrat"].isin(connus).any():
        raise ValueError("A feedback contract is already in train.csv.")

    y = pd.to_numeric(nouvelles["nombre_sinistres"], errors="raise")
    montants = pd.to_numeric(nouvelles["montant_sinistre"], errors="raise")
    if not y.isin([0, 1]).all() or not np.isfinite(montants).all():
        raise ValueError("Invalid targets in the new observations.")
    if not ((y.eq(0) & montants.eq(0)) | (y.eq(1) & montants.gt(0))).all():
        raise ValueError("Inconsistency between claim indicator and real amount.")
    nouvelles["nombre_sinistres"] = y.astype(int)
    nouvelles["montant_sinistre"] = montants

    total = pd.concat([historique, nouvelles], ignore_index=True)
    return total, nouvelles


def build_frequency_candidate(raw, ancien):
    """Refit the full pipeline with its current hyperparameters."""
    if (ancien.get("features") != "etendu"
            or ancien.get("baseline")
            or ancien.get("calibration") != "aucune"):
        raise ValueError("Incompatible frequency artifact.")
    pipeline = clone(ancien["pipeline"])
    x_raw = raw[REQUIRED].copy()
    for col in NUMERIC:
        x_raw[col] = pd.to_numeric(x_raw[col], errors="raise").astype(float)
    x = x_for(make_features(x_raw))
    attendues = list(ancien["pipeline"].feature_names_in_)
    if set(x.columns) != set(attendues):
        raise ValueError("Incompatible frequency variable schema.")
    x = x[attendues]
    y = pd.to_numeric(raw["nombre_sinistres"], errors="raise")
    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError("The frequency target must contain 0 and 1.")
    pipeline.fit(x, y.astype(int))
    return {**ancien, "pipeline": pipeline}


def train_candidate(modele, demo=False):
    """Train and save a candidate separate from the active model."""
    if modele not in {"frequence", "gravite"}:
        raise ValueError("Unknown model.")

    raw, nouvelles = load_training_data(demo=demo)
    active_path = FREQUENCY_MODEL_PATH if modele == "frequence" else CLAIM_MODEL_PATH
    # The active artifacts are trusted local files.
    empreinte = hashlib.sha256(active_path.read_bytes()).hexdigest()
    ancien = joblib.load(active_path)

    if modele == "frequence":
        candidat = build_frequency_candidate(raw, ancien)
    else:
        if not demo and not nouvelles["montant_sinistre"].gt(0).any():
            raise ValueError("No new valid claim for the claim amount model.")
        # Reuse the existing variable selection and Duan correction.
        candidat = train_claim_amount(
            raw, threshold=ancien["threshold"], params=ancien["params"]
        )

    now = datetime.now(UTC)
    version = now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    infos = {
        "candidate_version": version,
        "trained_at": now.isoformat(),
        "demo": demo,
        "validated": False,
        "parent_sha256": empreinte,
        "n_training_rows": len(raw),
        "n_new_feedback": len(nouvelles),
        "feedback_client_ids": nouvelles["id_client"].astype(str).unique().tolist()
        if not nouvelles.empty else [],
    }
    candidat["retraining"] = infos
    dossier = CANDIDATES_DIR / ("demo" if demo else "real") / version
    dossier.mkdir(parents=True, exist_ok=False)
    chemin = dossier / active_path.name
    joblib.dump(candidat, chemin)

    return {
        "modele": modele,
        "version": version,
        "mode_demo": demo,
        "contrats_entrainement": len(raw),
        "nouveaux_contrats": len(nouvelles),
        "candidat": str(chemin),
        "statut": "Candidate not validated and not activated",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modele", choices=["frequence", "gravite"])
    parser.add_argument(
        "--demo", action="store_true", help="Train on train.csv only"
    )
    args = parser.parse_args()
    for cle, valeur in train_candidate(args.modele, demo=args.demo).items():
        print(f"{cle}: {valeur}")
