import argparse
import hashlib
import re
from pathlib import Path

from app.database import get_connection

CANDIDATES_DIR = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "candidates"
)

MODEL_FILES = {
    "frequence": "modele_frequence.joblib",
    "gravite": "claim_amount_model.joblib",
}


def restore_candidate(candidate_id, root=CANDIDATES_DIR):
    """Restore a candidate saved in PostgreSQL."""

    with get_connection() as conn:

        row = conn.execute(
            """
            SELECT model_type, version, artifact,
                   sha256, is_demo
            FROM model_candidates
            WHERE id = %s
            """,
            (candidate_id,),
        ).fetchone()

    if row is None:
        raise ValueError("Unknown candidate.")

    artifact = bytes(row["artifact"])

    if hashlib.sha256(artifact).hexdigest() != row["sha256"]:
        raise ValueError("Corrupted artifact.")

    version = row["version"]

    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{8}", version):
        raise ValueError("Invalid candidate version.")

    mode = "demo" if row["is_demo"] else "real"

    path = (
        root
        / mode
        / version
        / MODEL_FILES[row["model_type"]]
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        if path.read_bytes() != artifact:
            raise ValueError("A different local artifact already exists.")
    else:
        with path.open("xb") as fichier:
            fichier.write(artifact)

    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate_id", type=int)
    args = parser.parse_args()

    print(restore_candidate(args.candidate_id))