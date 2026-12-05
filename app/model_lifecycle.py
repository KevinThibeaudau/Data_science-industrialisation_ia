"""Offline model maintenance: archiving, activation and rollback.

Stop all servers and training processes before any change.
Only load trusted local artifacts.
"""

import argparse
import json
import math
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from app.model_registry import PATHS, ROOT, compare, fingerprint, list_models

ARCHIVES = ROOT / "artifacts" / "archives"
REPORTS = ROOT / "artifacts" / "evaluations"


def atomic_copy(source, destination, expected_hash):
    """Verified copy followed by an atomic replacement on the same volume."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copyfile(source, temporary)
        if fingerprint(temporary) != expected_hash:
            raise ValueError("Incorrect fingerprint for the copy.")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def archive_active(model):
    """Archive the active model without modifying it (idempotent operation)."""
    source = PATHS[model]
    sha = fingerprint(source)
    destination = ARCHIVES / model / sha / source.name
    if destination.exists():
        if fingerprint(destination) != sha:
            raise ValueError("Existing archive is corrupted.")
    else:
        atomic_copy(source, destination, sha)
    return {"modele": model, "version": sha[:12], "sha256": sha,
            "fichier": str(destination)}


def list_archives():
    rows = []
    for model, active in PATHS.items():
        active_sha = fingerprint(active) if active.is_file() else None
        for path in sorted((ARCHIVES / model).glob(f"*/{active.name}")):
            sha = fingerprint(path)
            if sha != path.parent.name:
                raise ValueError(f"Corrupted archive: {path}")
            rows.append({"modele": model, "version": sha[:12],
                         "sha256": sha, "statut": "actif sauvegarde" if sha == active_sha else "archive",
                         "fichier": str(path)})
    return rows


def activate(model, version, validation, *, independent=False, offline=False):
    """Manual activation after re-evaluation on an independent dataset."""
    if not offline or not independent:
        raise ValueError("Confirm that the server is stopped and the data is independent.")
    matches = [r for r in list_models() if r["modele"] == model
               and r["version"] == version and r["statut"] == "candidat"]
    if len(matches) != 1:
        raise ValueError("Real candidate not found. Demo candidates cannot be activated.")
    source = Path(matches[0]["fichier"])
    destination = PATHS[model]
    result = compare(model, version, validation)
    if result["mode_demo"] is not False:
        raise ValueError("Real origin of the candidate is not confirmed.")
    if result["avertissements"]:
        raise ValueError("Independence cannot be verified: " + "; ".join(result["avertissements"]))
    metric = "log_loss" if model == "frequence" else "mae"
    old, new = result["actif"][metric], result["candidat"][metric]
    if not (math.isfinite(old) and math.isfinite(new) and new < old):
        raise ValueError(f"The candidate does not improve {metric}: {old} -> {new}.")
    if model == "frequence" and result["candidat"]["brier_score"] > result["actif"]["brier_score"]:
        raise ValueError("The Brier score gets worse.")
    # Check the files before backup and replacement.
    if fingerprint(destination) != result["actif_sha256"]:
        raise ValueError("The active model has changed since the comparison.")
    if fingerprint(source) != result["candidat_sha256"]:
        raise ValueError("The candidate has changed since the comparison.")
    if fingerprint(Path(validation)) != result["validation_sha256"]:
        raise ValueError("The validation data has changed.")
    backup = archive_active(model)
    REPORTS.mkdir(parents=True, exist_ok=True)
    report = REPORTS / f"{model}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.json"
    result["archive_avant_activation"] = backup
    result["statut"] = "Evaluation and manual approval before replacement"
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    atomic_copy(source, destination, result["candidat_sha256"])
    return {"modele": model, "version_active": fingerprint(destination)[:12],
            "archive": backup, "rapport": str(report),
            "statut": "Activated on disk. Restart the server before any prediction."}


def rollback(model, version, *, offline=False):
    """Restore a trusted archive after backing up the current active model."""
    if not offline:
        raise ValueError("Stop the server before the rollback.")
    matches = [r for r in list_archives() if r["modele"] == model
               and version in (r["version"], r["sha256"])]
    if len(matches) != 1:
        raise ValueError("Archive not found or ambiguous version.")
    target = matches[0]
    backup = archive_active(model)
    atomic_copy(Path(target["fichier"]), PATHS[model], target["sha256"])
    return {"modele": model, "version_active": fingerprint(PATHS[model])[:12],
            "archive_avant_rollback": backup,
            "statut": "Restored on disk. Restart the server before any prediction."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("snapshot")
    commands.add_parser("list")
    promotion = commands.add_parser("activate")
    promotion.add_argument("modele", choices=PATHS)
    promotion.add_argument("version")
    promotion.add_argument("validation")
    promotion.add_argument("--independent", action="store_true", required=True,
                           help="Confirm a real, independent, large enough and reviewed dataset.")
    promotion.add_argument("--offline", action="store_true", required=True,
                           help="Confirm that all application processes are stopped.")
    restore = commands.add_parser("rollback")
    restore.add_argument("modele", choices=PATHS)
    restore.add_argument("version")
    restore.add_argument("--offline", action="store_true", required=True)
    args = parser.parse_args()
    if args.action == "snapshot":
        result = [archive_active(model) for model in PATHS]
    elif args.action == "list":
        result = list_archives()
    elif args.action == "activate":
        result = activate(args.modele, args.version, args.validation,
                          independent=args.independent, offline=args.offline)
    else:
        result = rollback(args.modele, args.version, offline=args.offline)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
