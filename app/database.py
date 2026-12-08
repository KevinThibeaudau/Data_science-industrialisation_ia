
import os
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

MONITORING_SQL = Path(__file__).resolve().parent / "monitoring.sql"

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
        connect_timeout=5,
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

    # The predictions table comes first: the monitoring tables refer to it.
    init_db()

    with get_connection() as conn:
        conn.execute(MONITORING_SQL.read_text(encoding="utf-8"))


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
# DIRECT MODULE EXECUTION
# ============================================================

if __name__ == "__main__":
    init_db()
