"""Inventaire des artefacts locaux et comparaison sur un CSV independant."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error

from claim_amount.config import MODEL_PATH as CLAIM_PATH
from claim_amount.preprocessing import clean
from frequence.predict import MODEL_PATH as FREQ_PATH
from frequence.preprocessing import NUMERIC, REQUIRED, make_features, x_for

ROOT = Path(__file__).resolve().parents[1]
PATHS = {"frequence": FREQ_PATH, "gravite": CLAIM_PATH}
CANDIDATES = ROOT / "artifacts" / "candidates"


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def list_models():
    """Inventorie les fichiers sans charger ni modifier les modeles."""
    rows = []
    for model, active in PATHS.items():
        if active.is_file():
            rows.append({"modele": model, "version": fingerprint(active)[:12],
                         "statut": "actif", "fichier": str(active)})
        for path in sorted(CANDIDATES.glob(f"*/*/{active.name}")):
            if path.is_file() and path.resolve().is_relative_to(CANDIDATES.resolve()):
                rows.append({"modele": model, "version": path.parent.name,
                             "statut": "candidat demo" if path.parent.parent.name == "demo" else "candidat",
                             "fichier": str(path)})
    return rows


def read_validation(path, candidate):
    """Verifie le schema et les recoupements d'identifiants disponibles."""
    path = Path(path).resolve()
    train = ROOT / "data" / "train.csv"
    if path == train.resolve() or (train.exists() and fingerprint(path) == fingerprint(train)):
        raise ValueError("train.csv ne peut pas servir de validation independante.")
    dtype = {"code_postal": str, "modele_vehicule": str, "id_client": str, "id_contrat": str}
    data = pd.read_csv(path, dtype=dtype, low_memory=False)
    required = set(REQUIRED) | {"nombre_sinistres", "montant_sinistre"}
    if required - set(data.columns):
        raise ValueError(f"Colonnes manquantes : {sorted(required - set(data.columns))}")
    if data.empty:
        raise ValueError("Fichier de validation vide.")
    warnings = []
    if train.exists():
        train_data = pd.read_csv(train, dtype=dtype, low_memory=False)
        for col in ("id_contrat", "id_client"):
            if col not in train_data or col not in data or data[col].isna().any():
                warnings.append(f"Recoupement {col} non verifiable integralement.")
                continue
            known = set(train_data[col].dropna().str.strip())
            if data[col].str.strip().isin(known).any():
                raise ValueError(f"Recoupement avec train.csv : {col}")
    else:
        warnings.append("train.csv absent : recoupements non verifiables.")
    if "id_contrat" in data and data["id_contrat"].dropna().str.strip().duplicated().any():
        raise ValueError("Contrats dupliques dans la validation.")
    feedback_clients = candidate.get("retraining", {}).get("feedback_client_ids", [])
    if feedback_clients:
        if "id_client" not in data or data["id_client"].isna().any():
            raise ValueError("id_client requis pour verifier les nouvelles observations apprises.")
        if data["id_client"].str.strip().isin(feedback_clients).any():
            raise ValueError("Recoupement avec les feedbacks appris par le candidat.")
    y = pd.to_numeric(data["nombre_sinistres"], errors="raise")
    amounts = pd.to_numeric(data["montant_sinistre"], errors="raise")
    if not y.isin([0, 1]).all() or not np.isfinite(amounts).all():
        raise ValueError("Cibles invalides.")
    if not ((y.eq(0) & amounts.eq(0)) | (y.eq(1) & amounts.gt(0))).all():
        raise ValueError("Cibles incoherentes : sinistre et montant.")
    return data, y, amounts, warnings


def evaluate(model, artifact, data, y, amounts):
    if model == "frequence":
        if y.nunique() != 2:
            raise ValueError("La validation doit contenir les deux classes.")
        raw = data[REQUIRED].copy()
        for col in NUMERIC:
            raw[col] = pd.to_numeric(raw[col], errors="raise").astype(float)
        pipeline = artifact["pipeline"]
        x = x_for(make_features(raw))[list(pipeline.feature_names_in_)]
        p = pipeline.predict_proba(x)[:, list(pipeline.classes_).index(1)]
        return {"log_loss": float(log_loss(y, p, labels=[0, 1])),
                "brier_score": float(brier_score_loss(y, p))}
    mask = y.eq(1)
    if not mask.any():
        raise ValueError("Aucun sinistre dans la validation.")
    x = clean(data.loc[mask])[artifact["variables"]]
    p = np.exp(artifact["pipeline"].predict(x)) * artifact["correction"]
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Montants predits invalides.")
    return {"mae": float(mean_absolute_error(amounts[mask], p)),
            "biais": float(np.mean(p - amounts[mask].to_numpy()))}


def compare(model, version, validation_path):
    """Comparaison en lecture seule. Ne valide et n'active aucun artefact."""
    matches = [r for r in list_models() if r["modele"] == model
               and r["version"] == version and r["statut"].startswith("candidat")]
    if len(matches) != 1:
        raise ValueError("Version candidate introuvable ou ambigue.")
    active_path = PATHS[model]
    candidate_path = Path(matches[0]["fichier"])
    # Charger uniquement les artefacts internes et de confiance.
    active, candidate = joblib.load(active_path), joblib.load(candidate_path)
    data, y, amounts, warnings = read_validation(validation_path, candidate)
    return {"modele": model, "version_candidate": version,
            "mode_demo": candidate.get("retraining", {}).get("demo"),
            "actif_sha256": fingerprint(active_path),
            "candidat_sha256": fingerprint(candidate_path),
            "validation_sha256": fingerprint(Path(validation_path)),
            "contrats": len(data), "sinistres": int(y.sum()),
            "actif": evaluate(model, active, data, y, amounts),
            "candidat": evaluate(model, candidate, data, y, amounts),
            "avertissements": warnings,
            "statut": "Comparaison descriptive uniquement; aucune activation"}


def get_active_model_versions():
    """Retourne les identifiants des deux modeles actifs."""
    return (
        f"frequence:{fingerprint(PATHS['frequence'])[:12]}"
        f" | gravite:{fingerprint(PATHS['gravite'])[:12]}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list")
    evaluation = commands.add_parser("compare")
    evaluation.add_argument("modele", choices=PATHS)
    evaluation.add_argument("version")
    evaluation.add_argument("validation")
    evaluation.add_argument("--independent", action="store_true", required=True,
                            help="Confirme la provenance independante et les cibles reelles.")
    args = parser.parse_args()
    result = list_models() if args.action == "list" else compare(args.modele, args.version, args.validation)
    print(json.dumps(result, indent=2, ensure_ascii=False))
