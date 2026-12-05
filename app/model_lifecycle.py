"""Maintenance hors ligne des modeles : archivage, activation et rollback.

Arreter tous les serveurs et processus d'entrainement avant toute modification.
Ne charger que des artefacts locaux de confiance.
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
    """Copie verifiee puis remplacement atomique sur le meme volume."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copyfile(source, temporary)
        if fingerprint(temporary) != expected_hash:
            raise ValueError("Empreinte de la copie incorrecte.")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def archive_active(model):
    """Archive le modele actif sans le modifier (operation idempotente)."""
    source = PATHS[model]
    sha = fingerprint(source)
    destination = ARCHIVES / model / sha / source.name
    if destination.exists():
        if fingerprint(destination) != sha:
            raise ValueError("Archive existante corrompue.")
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
                raise ValueError(f"Archive corrompue : {path}")
            rows.append({"modele": model, "version": sha[:12],
                         "sha256": sha, "statut": "actif sauvegarde" if sha == active_sha else "archive",
                         "fichier": str(path)})
    return rows


def activate(model, version, validation, *, independent=False, offline=False):
    """Activation manuelle apres reevaluation sur un jeu independant."""
    if not offline or not independent:
        raise ValueError("Confirmer l'arret du serveur et l'independance des donnees.")
    matches = [r for r in list_models() if r["modele"] == model
               and r["version"] == version and r["statut"] == "candidat"]
    if len(matches) != 1:
        raise ValueError("Candidat reel introuvable. Les candidats demo ne sont pas activables.")
    source = Path(matches[0]["fichier"])
    destination = PATHS[model]
    result = compare(model, version, validation)
    if result["mode_demo"] is not False:
        raise ValueError("Provenance reelle du candidat non confirmee.")
    if result["avertissements"]:
        raise ValueError("Independance non verifiable : " + "; ".join(result["avertissements"]))
    metric = "log_loss" if model == "frequence" else "mae"
    old, new = result["actif"][metric], result["candidat"][metric]
    if not (math.isfinite(old) and math.isfinite(new) and new < old):
        raise ValueError(f"Le candidat n'ameliore pas {metric} : {old} -> {new}.")
    if model == "frequence" and result["candidat"]["brier_score"] > result["actif"]["brier_score"]:
        raise ValueError("Le Brier Score se degrade.")
    # Controle des fichiers avant sauvegarde et remplacement.
    if fingerprint(destination) != result["actif_sha256"]:
        raise ValueError("Le modele actif a change depuis la comparaison.")
    if fingerprint(source) != result["candidat_sha256"]:
        raise ValueError("Le candidat a change depuis la comparaison.")
    if fingerprint(Path(validation)) != result["validation_sha256"]:
        raise ValueError("Les donnees de validation ont change.")
    backup = archive_active(model)
    REPORTS.mkdir(parents=True, exist_ok=True)
    report = REPORTS / f"{model}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.json"
    result["archive_avant_activation"] = backup
    result["statut"] = "Evaluation et autorisation manuelle avant remplacement"
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    atomic_copy(source, destination, result["candidat_sha256"])
    return {"modele": model, "version_active": fingerprint(destination)[:12],
            "archive": backup, "rapport": str(report),
            "statut": "Active sur disque. Redemarrer le serveur avant toute prediction."}


def rollback(model, version, *, offline=False):
    """Restaure une archive de confiance en sauvegardant l'actif courant."""
    if not offline:
        raise ValueError("Arreter le serveur avant le rollback.")
    matches = [r for r in list_archives() if r["modele"] == model
               and version in (r["version"], r["sha256"])]
    if len(matches) != 1:
        raise ValueError("Archive introuvable ou version ambigue.")
    target = matches[0]
    backup = archive_active(model)
    atomic_copy(Path(target["fichier"]), PATHS[model], target["sha256"])
    return {"modele": model, "version_active": fingerprint(PATHS[model])[:12],
            "archive_avant_rollback": backup,
            "statut": "Restaure sur disque. Redemarrer le serveur avant toute prediction."}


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
                           help="Confirme un jeu reel, independant, suffisant et revu.")
    promotion.add_argument("--offline", action="store_true", required=True,
                           help="Confirme l'arret de tous les processus de l'application.")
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
