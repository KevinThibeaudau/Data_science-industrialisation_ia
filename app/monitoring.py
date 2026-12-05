
import csv
import math

from app.database import get_connection

# ============================================================
# MONITORING PERIOD MANAGEMENT
# ============================================================

def get_active_period(conn):
    """Fetch the currently open monitoring period."""

    periode = conn.execute("""
        SELECT id
        FROM monitoring_periods
        WHERE closed_at IS NULL
    """).fetchone()

    if periode is None:
        raise ValueError("No active monitoring period.")

    return periode["id"]


# ============================================================
# RECORDING REAL RESULTS
# ============================================================

def insert_feedback(
    conn,
    period_id,
    prediction_id,
    nombre_sinistres,
    montant_sinistre,
):
    """Validate and save the real result of a contract."""

    # Check the real result
    if nombre_sinistres not in (0, 1):
        raise ValueError(
            "The result must be 0 or 1."
        )

    montant_sinistre = float(montant_sinistre)

    if not math.isfinite(montant_sinistre):
        raise ValueError("Invalid amount.")

    if nombre_sinistres == 0 and montant_sinistre != 0:
        raise ValueError(
            "A contract without a claim must have a zero amount."
        )

    if nombre_sinistres == 1 and montant_sinistre < 0.01:
        raise ValueError(
            "The claim amount must be positive."
        )

    # Look up the original prediction
    prediction = conn.execute(
        """
        SELECT id_contrat
        FROM predictions
        WHERE id = %s
        """,
        (prediction_id,),
    ).fetchone()

    if prediction is None:
        raise ValueError("Unknown prediction identifier.")

    # Check that there is no duplicate
    existant = conn.execute(
        """
        SELECT prediction_id
        FROM prediction_feedback
        WHERE prediction_id = %s
           OR id_contrat = %s
        """,
        (prediction_id, prediction["id_contrat"]),
    ).fetchone()

    if existant is not None:
        raise ValueError(
            "This contract has already been evaluated."
        )

    # Save the real result
    conn.execute(
        """
        INSERT INTO prediction_feedback (
            prediction_id,
            period_id,
            id_contrat,
            nombre_sinistres,
            montant_sinistre
        )
        VALUES (%s, %s, %s, %s, %s)
        """,
        (
            prediction_id,
            period_id,
            prediction["id_contrat"],
            int(nombre_sinistres),
            montant_sinistre,
        ),
    )


def save_feedback(
    prediction_id,
    nombre_sinistres,
    montant_sinistre,
):
    """Manually save a real result."""

    with get_connection() as conn:

        # Prevent a period change while saving
        conn.execute("SELECT pg_advisory_xact_lock(14001)")

        period_id = get_active_period(conn)

        insert_feedback(
            conn,
            period_id,
            prediction_id,
            nombre_sinistres,
            montant_sinistre,
        )

    return "Real result saved successfully."


# ============================================================
# IMPORTING REAL RESULTS FROM A CSV
# ============================================================

def import_feedback_csv(fichier):
    """Import several real results from a CSV file."""

    compteur = 0

    with open(fichier, "r", encoding="utf-8-sig") as f:

        lecteur = csv.DictReader(f)

        colonnes_requises = {
            "prediction_id",
            "nombre_sinistres",
            "montant_sinistre",
        }

        if not colonnes_requises.issubset(
            lecteur.fieldnames or []
        ):
            raise ValueError("Incorrect CSV columns.")

        with get_connection() as conn:

            conn.execute("SELECT pg_advisory_xact_lock(14001)")

            period_id = get_active_period(conn)

            for ligne in lecteur:

                insert_feedback(
                    conn,
                    period_id,
                    int(ligne["prediction_id"]),
                    int(ligne["nombre_sinistres"]),
                    float(ligne["montant_sinistre"]),
                )

                compteur += 1

    return compteur


# ============================================================
# INDIVIDUAL LOG LOSS COMPUTATION
# ============================================================

def calculer_log_loss(probabilite, resultat_reel):
    """Compute the probabilistic error of a prediction."""

    # Avoid the logarithm of zero
    epsilon = 1e-15

    p = max(
        epsilon,
        min(1 - epsilon, probabilite),
    )

    return -(
        resultat_reel * math.log(p)
        + (1 - resultat_reel) * math.log(1 - p)
    )


# ============================================================
# CUMULATIVE PERFORMANCE COMPUTATION
# ============================================================

def get_performance():
    """Compute the performance of the active period."""

    with get_connection() as conn:

        period_id = get_active_period(conn)

        observations = conn.execute(
            """
            SELECT
                p.id,
                p.frequency,
                p.claim_amount,
                p.premium,
                p.model_version,
                f.nombre_sinistres,
                f.montant_sinistre
            FROM prediction_feedback f
            JOIN predictions p
                ON p.id = f.prediction_id
            WHERE f.period_id = %s
            ORDER BY f.created_at, f.prediction_id
            """,
            (period_id,),
        ).fetchall()

    somme_log_loss = 0
    somme_brier = 0
    somme_mae = 0
    somme_biais = 0

    nombre_contrats = 0
    nombre_sinistres = 0

    historique = []

    for observation in observations:

        p = float(observation["frequency"])
        y = observation["nombre_sinistres"]

        montant_predit = float(
            observation["claim_amount"]
        )

        montant_reel = float(
            observation["montant_sinistre"]
        )

        # Frequency model performance
        log_loss = calculer_log_loss(p, y)

        somme_log_loss += log_loss
        somme_brier += (p - y) ** 2

        nombre_contrats += 1

        # Claim amount model performance
        # Only for contracts with a claim
        if y == 1:

            erreur = montant_predit - montant_reel

            somme_mae += abs(erreur)
            somme_biais += erreur

            nombre_sinistres += 1

        # Evolution of the cumulative performance
        historique.append({
            "prediction_id": observation["id"],
            "nombre_contrats": nombre_contrats,
            "log_loss_individuelle": log_loss,
            "log_loss_cumulee":
                somme_log_loss / nombre_contrats,
            "mae_cumulee":
                somme_mae / nombre_sinistres
                if nombre_sinistres else None,
        })

    # Performance summary
    return {
        "period_id": period_id,

        "nombre_contrats": nombre_contrats,

        "nombre_sinistres": nombre_sinistres,

        "log_loss":
            somme_log_loss / nombre_contrats
            if nombre_contrats else None,

        "brier_score":
            somme_brier / nombre_contrats
            if nombre_contrats else None,

        "mae":
            somme_mae / nombre_sinistres
            if nombre_sinistres else None,

        "biais":
            somme_biais / nombre_sinistres
            if nombre_sinistres else None,

        "model_versions": sorted({
            observation["model_version"]
            for observation in observations
        }),

        "historique": historique,
    }


# ============================================================
# MONITORING RESET
# ============================================================

def reset_monitoring():
    """Close the period and open a new one."""

    with get_connection() as conn:

        conn.execute("SELECT pg_advisory_xact_lock(14001)")

        period_id = get_active_period(conn)

        # Close the current period
        conn.execute(
            """
            UPDATE monitoring_periods
            SET closed_at = NOW()
            WHERE id = %s
            """,
            (period_id,),
        )

        # Create the new period
        nouvelle_periode = conn.execute("""
            INSERT INTO monitoring_periods (started_at)
            VALUES (NOW())
            RETURNING id
        """).fetchone()

    return nouvelle_periode["id"]
