
import csv
import math

from app.database import get_connection

# ============================================================
# GESTION DES PERIODES DE MONITORING
# ============================================================

def get_active_period(conn):
    """Recupere la periode de monitoring actuellement ouverte."""

    periode = conn.execute("""
        SELECT id
        FROM monitoring_periods
        WHERE closed_at IS NULL
    """).fetchone()

    if periode is None:
        raise ValueError("Aucune periode de monitoring active.")

    return periode["id"]


# ============================================================
# ENREGISTREMENT DES RESULTATS REELS
# ============================================================

def insert_feedback(
    conn,
    period_id,
    prediction_id,
    nombre_sinistres,
    montant_sinistre,
):
    """Valide et enregistre le resultat reel d'un contrat."""

    # Verification du resultat reel
    if nombre_sinistres not in (0, 1):
        raise ValueError(
            "Le resultat doit etre egal a 0 ou 1."
        )

    montant_sinistre = float(montant_sinistre)

    if not math.isfinite(montant_sinistre):
        raise ValueError("Montant invalide.")

    if nombre_sinistres == 0 and montant_sinistre != 0:
        raise ValueError(
            "Un contrat sans sinistre doit avoir un montant nul."
        )

    if nombre_sinistres == 1 and montant_sinistre < 0.01:
        raise ValueError(
            "Le montant du sinistre doit etre positif."
        )

    # Recherche de la prediction initiale
    prediction = conn.execute(
        """
        SELECT id_contrat
        FROM predictions
        WHERE id = %s
        """,
        (prediction_id,),
    ).fetchone()

    if prediction is None:
        raise ValueError("Identifiant de prediction inconnu.")

    # Verification de l'absence de doublon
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
            "Ce contrat a deja ete evalue."
        )

    # Enregistrement du resultat reel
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
    """Enregistre manuellement un resultat reel."""

    with get_connection() as conn:

        # Evite un changement de periode pendant l'enregistrement
        conn.execute("SELECT pg_advisory_xact_lock(14001)")

        period_id = get_active_period(conn)

        insert_feedback(
            conn,
            period_id,
            prediction_id,
            nombre_sinistres,
            montant_sinistre,
        )

    return "Resultat reel enregistre avec succes."


# ============================================================
# IMPORTATION DES RESULTATS REELS DEPUIS UN CSV
# ============================================================

def import_feedback_csv(fichier):
    """Importe plusieurs resultats reels depuis un CSV."""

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
            raise ValueError("Colonnes CSV incorrectes.")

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
# CALCUL DE LA LOG LOSS INDIVIDUELLE
# ============================================================

def calculer_log_loss(probabilite, resultat_reel):
    """Calcule l'erreur probabiliste d'une prediction."""

    # Evite les logarithmes de zero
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
# CALCUL DES PERFORMANCES CUMULEES
# ============================================================

def get_performance():
    """Calcule les performances de la periode active."""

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

        # Performance du modele de frequence
        log_loss = calculer_log_loss(p, y)

        somme_log_loss += log_loss
        somme_brier += (p - y) ** 2

        nombre_contrats += 1

        # Performance du modele de gravite
        # Uniquement pour les contrats sinistres
        if y == 1:

            erreur = montant_predit - montant_reel

            somme_mae += abs(erreur)
            somme_biais += erreur

            nombre_sinistres += 1

        # Evolution des performances cumulees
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

    # Synthese des performances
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
# REINITIALISATION DU MONITORING
# ============================================================

def reset_monitoring():
    """Cloture la periode et ouvre une nouvelle periode."""

    with get_connection() as conn:

        conn.execute("SELECT pg_advisory_xact_lock(14001)")

        period_id = get_active_period(conn)

        # Cloture de la periode actuelle
        conn.execute(
            """
            UPDATE monitoring_periods
            SET closed_at = NOW()
            WHERE id = %s
            """,
            (period_id,),
        )

        # Creation de la nouvelle periode
        nouvelle_periode = conn.execute("""
            INSERT INTO monitoring_periods (started_at)
            VALUES (NOW())
            RETURNING id
        """).fetchone()

    return nouvelle_periode["id"]
