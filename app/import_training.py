import csv
from pathlib import Path

from psycopg import sql

from app.database import TRAINING_SQL, get_connection

PROJECT_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_DIR / "data" / "train.csv"

COLUMNS = [
    "index",
    "id_client",
    "id_vehicule",
    "id_contrat",
    "bonus",
    "type_contrat",
    "duree_contrat",
    "anciennete_info",
    "freq_paiement",
    "paiement",
    "utilisation",
    "code_postal",
    "conducteur2",
    "age_conducteur1",
    "age_conducteur2",
    "sex_conducteur1",
    "sex_conducteur2",
    "anciennete_permis1",
    "anciennete_permis2",
    "anciennete_vehicule",
    "cylindre_vehicule",
    "din_vehicule",
    "essence_vehicule",
    "marque_vehicule",
    "modele_vehicule",
    "debut_vente_vehicule",
    "fin_vente_vehicule",
    "vitesse_vehicule",
    "type_vehicule",
    "prix_vehicule",
    "poids_vehicule",
    "nombre_sinistres",
    "montant_sinistre",
]


def import_training_data():

    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(TRAIN_PATH)

    with TRAIN_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as fichier:

        reader = csv.reader(fichier)

        if next(reader, None) != COLUMNS:
            raise ValueError("Invalid CSV columns.")

        expected_count = sum(1 for _ in reader)

        if expected_count == 0:
            raise ValueError("The training file is empty.")

        fichier.seek(0)

        with get_connection() as conn:

            conn.execute(
                TRAINING_SQL.read_text(encoding="utf-8")
            )

            conn.execute(
                "LOCK TABLE training_data IN SHARE ROW EXCLUSIVE MODE"
            )

            result = conn.execute(
                "SELECT COUNT(*) AS n FROM training_data"
            ).fetchone()

            if result["n"] != 0:
                raise ValueError(
                    "Training data already exists."
                )

            query = sql.SQL(
                "COPY training_data ({}) "
                "FROM STDIN WITH (FORMAT CSV, HEADER TRUE)"
            ).format(
                sql.SQL(", ").join(
                    sql.Identifier(col) for col in COLUMNS
                )
            )

            with conn.cursor() as cursor, cursor.copy(query) as copy:

                while chunk := fichier.read(65536):
                    copy.write(chunk)

            result = conn.execute(
                "SELECT COUNT(*) AS n FROM training_data"
            ).fetchone()

            if result["n"] != expected_count:
                raise ValueError("Incorrect number of imported rows.")

    print(f"{expected_count} observations imported successfully.")


if __name__ == "__main__":
    import_training_data()