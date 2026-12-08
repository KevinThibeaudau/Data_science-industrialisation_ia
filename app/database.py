import hashlib
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

MODEL_STORAGE_SQL = Path(__file__).resolve().parent / "model_storage.sql"
MONITORING_SQL = Path(__file__).resolve().parent / "monitoring.sql"
TRAINING_SQL = Path(__file__).resolve().parent / "training.sql"

# ============================================================
# POSTGRESQL CONNECTION
# ============================================================

def get_connection():
    """Open a connection to the PostgreSQL database."""

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError(
            "The DATABASE_URL variable is not configured."
        )

    return psycopg.connect(
        database_url,
        connect_timeout=30,
        row_factory=dict_row,
    )


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def init_db():
    """Create the predictions table if it does not exist."""

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id BIGSERIAL PRIMARY KEY,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                id_contrat TEXT NOT NULL,
                input_data JSONB NOT NULL,
                frequency DOUBLE PRECISION NOT NULL
                    CHECK (frequency BETWEEN 0 AND 1),
                claim_amount DOUBLE PRECISION NOT NULL
                    CHECK (claim_amount >= 0),
                premium DOUBLE PRECISION NOT NULL
                    CHECK (premium >= 0),
                execution_time_ms DOUBLE PRECISION NOT NULL
                    CHECK (execution_time_ms >= 0),
                model_version TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_created_at
            ON predictions (created_at DESC)
        """)

    print("Database initialized successfully.")


def setup_database():
    """Create all the tables. Safe to run again: existing data is kept."""

    init_db()

    with get_connection() as conn:
        conn.execute(MONITORING_SQL.read_text(encoding="utf-8"))
        conn.execute(TRAINING_SQL.read_text(encoding="utf-8"))
        conn.execute(MODEL_STORAGE_SQL.read_text(encoding="utf-8"))
# ============================================================
# SAVING A PREDICTION
# ============================================================

def save_prediction(
    input_data: dict,
    frequency: float,
    claim_amount: float,
    premium: float,
    execution_time_ms: float,
    model_version: str,
):
    """Save a prediction and return its identifier."""

    # The table requires a unique contract identifier to record the real
    # result later: one is generated when the client did not send any.
    id_contrat = input_data.get("id_contrat") or f"AUTO-{uuid4().hex}"

    with get_connection() as conn:

        result = conn.execute(
            """
            INSERT INTO predictions (
                id_contrat,
                input_data,
                frequency,
                claim_amount,
                premium,
                execution_time_ms,
                model_version
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                id_contrat,
                Jsonb(input_data),
                frequency,
                claim_amount,
                premium,
                execution_time_ms,
                model_version,
            ),
        ).fetchone()

        return result["id"]


# ============================================================
# HISTORY LOOKUP
# ============================================================

def get_predictions(limit: int = 100):
    """Fetch the most recently saved predictions."""

    with get_connection() as conn:

        return conn.execute(
            """
            SELECT *
            FROM predictions
            ORDER BY created_at DESC, id DESC
            LIMIT %s
            """,
            (limit,),
        ).fetchall()

# ============================================================
# HISTORICAL TRAINING DATA
# ============================================================

def get_training_data():
    """Load historical training data from PostgreSQL."""

    with get_connection() as conn:

        rows = conn.execute(
            """
            SELECT *
            FROM training_data
            ORDER BY row_id
            """
        ).fetchall()

    if not rows:
        raise ValueError("No historical training data available.")

    df = pd.DataFrame(rows)

    return df.drop(columns=["row_id"])

# ============================================================
# MODEL CANDIDATE STORAGE
# ============================================================

def save_model_candidate(
    model_type: str,
    version: str,
    path: Path,
    metadata: dict,
    is_demo: bool,
):
    """Save a candidate model in PostgreSQL."""

    artifact = path.read_bytes()

    sha256 = hashlib.sha256(artifact).hexdigest()

    with get_connection() as conn:

        result = conn.execute(
            """
            INSERT INTO model_candidates (
                model_type,
                version,
                artifact,
                sha256,
                metadata,
                is_demo
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                model_type,
                version,
                artifact,
                sha256,
                Jsonb(metadata),
                is_demo,
            ),
        ).fetchone()

    return result["id"]
# ============================================================
# DIRECT MODULE EXECUTION
# ============================================================

if __name__ == "__main__":
    init_db()
