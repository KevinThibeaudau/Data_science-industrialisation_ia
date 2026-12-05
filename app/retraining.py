from app.database import get_connection

# ============================================================
# RECUPERATION DES NOUVELLES DONNEES D'ENTRAINEMENT
# ============================================================

def get_training_feedback():
    """Recupere les observations validees pour le reentrainement."""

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

        # Ajout des deux cibles reelles
        contrat["nombre_sinistres"] = int(
            observation["nombre_sinistres"]
        )

        contrat["montant_sinistre"] = float(
            observation["montant_sinistre"]
        )

        donnees.append(contrat)

    return donnees


# ============================================================
# TEST DU MODULE
# ============================================================

if __name__ == "__main__":

    donnees = get_training_feedback()

    print(
        f"Observations disponibles pour "
        f"le reentrainement : {len(donnees)}"
    )