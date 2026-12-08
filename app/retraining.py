from app.database import get_connection

# ============================================================
# FETCHING THE NEW TRAINING DATA
# ============================================================

def get_training_feedback():
    """Fetch the observations approved for retraining."""

    with get_connection() as conn:

        observations = conn.execute("""
            SELECT
                p.input_data,
                f.nombre_sinistres,
                f.montant_sinistre
            FROM prediction_feedback f
            JOIN predictions p
                ON p.id = f.prediction_id
            WHERE f.eligible_for_training = TRUE
            ORDER BY f.created_at, f.prediction_id
        """).fetchall()

    donnees = []

    for observation in observations:

        contrat = dict(observation["input_data"])

        # Add the two real targets
        contrat["nombre_sinistres"] = int(
            observation["nombre_sinistres"]
        )

        contrat["montant_sinistre"] = float(
            observation["montant_sinistre"]
        )

        donnees.append(contrat)

    return donnees
# ============================================================
# APPROVAL OF TRAINING OBSERVATIONS
# ============================================================

def approve_feedback(prediction_id: int):
    """Approve a verified observation for retraining."""

    with get_connection() as conn:

        result = conn.execute(
            """
            UPDATE prediction_feedback
            SET eligible_for_training = TRUE
            WHERE prediction_id = %s
            RETURNING prediction_id
            """,
            (prediction_id,),
        ).fetchone()

        if result is None:
            raise ValueError("Unknown feedback identifier.")

    return "Observation approved for retraining."

# ============================================================
# MODULE TEST
# ============================================================

if __name__ == "__main__":

    donnees = get_training_feedback()

    print(
        f"Observations available "
        f"for retraining: {len(donnees)}"
    )