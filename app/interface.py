import json
import os
import secrets
from html import escape
from typing import get_args

import gradio as gr
import pandas as pd
import psycopg
from fastapi import HTTPException
from pydantic import ValidationError

from app.api import Contrat, app, premium_endpoint
from app.database import get_predictions
from app.monitoring import (
    get_performance,
    import_feedback_csv,
    reset_monitoring,
    save_feedback,
)
from app.retraining_candidates import train_candidate

# ============================================================
# DEMO CONTRACT
# ============================================================

EXEMPLE = {
    "id_client": "CLIENT_TEST_001",
    "id_vehicule": "VEHICULE_TEST_001",
    "id_contrat": "CONTRAT_TEST_001",
    "bonus": 0.58,
    "type_contrat": "Maxi",
    "duree_contrat": 1,
    "anciennete_info": 1,
    "freq_paiement": "Yearly",
    "paiement": "No",
    "utilisation": "Retired",
    "code_postal": "28388",
    "conducteur2": "No",
    "age_conducteur1": 66,
    "age_conducteur2": 0,
    "sex_conducteur1": "F",
    "sex_conducteur2": None,
    "anciennete_permis1": 34,
    "anciennete_permis2": 0,
    "anciennete_vehicule": 16.0,
    "cylindre_vehicule": 1239,
    "din_vehicule": 55,
    "essence_vehicule": "Gasoline",
    "marque_vehicule": "RENAULT",
    "modele_vehicule": "CLIO",
    "debut_vente_vehicule": 16,
    "fin_vente_vehicule": 15,
    "vitesse_vehicule": 150,
    "type_vehicule": "Tourism",
    "prix_vehicule": 10321,
    "poids_vehicule": 830,
}


# ============================================================
# FORM FIELDS
# ============================================================

# Values of the drop-down lists, taken from the training data.
CHOICES = {
    "type_contrat": ["Maxi", "Median2", "Median1", "Mini"],
    "freq_paiement": ["Yearly", "Biannual", "Quarterly", "Monthly"],
    "paiement": ["No", "Yes"],
    "utilisation": ["WorkPrivate", "Retired", "Professional", "AllTrips"],
    "conducteur2": ["No", "Yes"],
    "sex_conducteur1": ["M", "F"],
    "sex_conducteur2": ["M", "F"],
    "essence_vehicule": ["Diesel", "Gasoline", "Hybrid"],
    "type_vehicule": ["Tourism", "Commercial"],
    # "OTHER": a brand which is not listed, unknown to the models.
    "marque_vehicule": [
        "ACL", "ALFA ROMEO", "ALPINE", "ARO", "ASIA", "AUDI", "AUSTIN",
        "AUSTIN HEALEY", "AUTOBIANCHI", "AUVERLAND", "BABOULIN", "BEDFORD",
        "BENTLEY", "BERTONE", "BMW", "CADILLAC", "CHEVROLET", "CHRYSLER",
        "CITROEN", "CORVETTE", "COURNIL", "DACIA", "DAEWOO", "DAF",
        "DAIHATSU", "DAIMLER", "DATSUN", "DODGE", "EBRO", "FIAT", "FORD",
        "GME", "HONDA", "HOTCHKISS", "HUMMER", "HYUNDAI", "INFINITI",
        "ISUZU", "IVECO", "JAGUAR", "JEEP", "KIA", "LADA VAZ", "LANCIA",
        "LAND ROVER", "LDV", "LEXUS", "LOTUS", "MAHINDRA", "MAZDA", "MEGA",
        "MERCEDES BENZ", "MG", "MINI", "MITSUBISHI", "MORGAN", "MORRIS",
        "NISSAN", "OM", "OPEL", "PANHARD", "PEUGEOT", "PIAGGIO",
        "PININFARINA", "PONTIAC", "PORSCHE", "RENAULT", "ROVER", "SAAB",
        "SANTANA", "SAVIEM", "SEAT", "SIMCA", "SKODA", "SMART", "SSANGYONG",
        "SUBARU", "SUZUKI", "TALBOT", "TEILHOL", "TOYOTA", "TRIUMPH", "UMM",
        "UNIC", "UNIMOG", "VD 4 ROUES", "VOLKSWAGEN", "VOLVO", "WILLYS",
        "OTHER",
    ],
}

# Optional in general, but expected when there is a second driver.
SECOND_DRIVER_FIELDS = {
    "age_conducteur2",
    "anciennete_permis2",
    "sex_conducteur2",
}


def accepts_none(name):
    """Tell whether the API accepts an empty value for this field."""

    return type(None) in get_args(Contrat.model_fields[name].annotation)


def field_label(name):
    """Mark the mandatory fields, following the API contract."""

    if not accepts_none(name):
        return f"{name} *"

    if name in SECOND_DRIVER_FIELDS:
        return f"{name} (required if second driver)"

    return name


# Messages shown instead of technical errors.
DATABASE_ERROR = "The database is unavailable. Please try again later."

# psycopg.Error: the database fails. RuntimeError: DATABASE_URL is missing.
DATABASE_EXCEPTIONS = (psycopg.Error, RuntimeError)


# ============================================================
# READABLE VALIDATION ERRORS
# ============================================================

def format_validation_error(error):
    """Turn a Pydantic error into one readable line per invalid field."""

    lines = ["Please correct the following fields:"]

    for e in error.errors():
        field = ".".join(str(part) for part in e["loc"])
        message = e["msg"].replace("Input should be", "must be")

        # For a missing field there is no received value to show.
        if e["type"] != "missing":
            message += f" (received {e['input']!r})"

        # Gradio displays HTML: the user's text must be escaped.
        lines.append(f"- {escape(field)}: {escape(message)}")

    return "<br>".join(lines)


# ============================================================
# SHARED PRICING FUNCTION
# ============================================================

def predire_contrat(donnees):
    """Validate the contract and compute the three predictions."""

    try:
        # Validate the contract with Pydantic
        contrat = Contrat(**donnees)

        # Call the FastAPI prediction function
        resultat = premium_endpoint(contrat)

        # Format the results
        return (
            round(resultat["frequency"] * 100, 4),
            round(resultat["amount"], 2),
            round(resultat["premium"], 2),
        )

    except ValidationError as erreur:
        # An invalid contract is expected: no traceback in the logs.
        raise gr.Error(
            format_validation_error(erreur),
            print_exception=False,
        ) from erreur

    except HTTPException as erreur:
        raise gr.Error(str(erreur.detail)) from erreur


# ============================================================
# MODE 1: MANUAL ENTRY
# ============================================================

def calculer_prime(*valeurs):
    """Turn the entered fields into a dictionary."""

    # Map the variable names to the entered values
    donnees = dict(zip(EXEMPLE.keys(), valeurs))

    # An empty field means "no value": rejected if the field is mandatory
    donnees = {
        nom: None if valeur == "" else valeur
        for nom, valeur in donnees.items()
    }

    # Call the shared pricing function
    return predire_contrat(donnees)


# ============================================================
# MODE 2: JSON IMPORT
# ============================================================

def calculer_prime_json(fichier):
    """Load a JSON file and compute the premium."""

    # Check that a file was provided
    if fichier is None:
        raise gr.Error("Please import a JSON file.")

    try:
        # Read the imported file
        with open(fichier, "r", encoding="utf-8-sig") as f:
            donnees = json.load(f)

    except json.JSONDecodeError as erreur:
        raise gr.Error(
            "The JSON file is invalid."
        ) from erreur

    except (OSError, UnicodeError) as erreur:
        raise gr.Error(
            "Unable to read the file."
        ) from erreur

    # Check the JSON structure
    if not isinstance(donnees, dict):
        raise gr.Error(
            "The file must contain a single JSON contract."
        )

    # Handle a missing second driver
    if not donnees.get("sex_conducteur2"):
        donnees["sex_conducteur2"] = None

    # Call the shared pricing function
    return predire_contrat(donnees)

# ============================================================
# POSTGRESQL HISTORY LOOKUP
# ============================================================

def afficher_historique():
    """Fetch the 100 most recent predictions."""

    try:
        predictions = get_predictions(limit=100)

        return [
            [
                p["id"],
                p["created_at"].strftime("%d/%m/%Y %H:%M:%S"),
                p["id_contrat"],
                round(p["frequency"] * 100, 4),
                round(p["claim_amount"], 2),
                round(p["premium"], 2),
                round(p["execution_time_ms"], 2),
                p["model_version"],
            ]
            for p in predictions
        ]

    except Exception as erreur:
        raise gr.Error(
            "Unable to query PostgreSQL."
        ) from erreur
# ============================================================
# RECORDING REAL RESULTS
# ============================================================

def enregistrer_resultat(prediction_id, sinistre, montant):
    """Save the real result of a contract."""

    if prediction_id is None:
        raise gr.Error("Please enter an identifier.")

    if sinistre is None:
        raise gr.Error("Please indicate the real result.")

    if montant is None:
        raise gr.Error("Please enter an amount.")

    try:
        return save_feedback(
            int(prediction_id),
            int(sinistre),
            float(montant),
        )

    except ValueError as erreur:
        raise gr.Error(str(erreur)) from erreur

    except DATABASE_EXCEPTIONS as erreur:
        raise gr.Error(DATABASE_ERROR) from erreur


def importer_resultats(fichier):
    """Import real results from a CSV file."""

    if fichier is None:
        raise gr.Error("Please import a CSV file.")

    try:
        nombre = import_feedback_csv(fichier)

        return (
            f"{nombre} real result(s) "
            "saved successfully."
        )

    except (ValueError, OSError, UnicodeError) as erreur:
        raise gr.Error(str(erreur)) from erreur

    except DATABASE_EXCEPTIONS as erreur:
        raise gr.Error(DATABASE_ERROR) from erreur

    # ============================================================
# PERFORMANCE DISPLAY
# ============================================================

def afficher_performances():
    """Fetch and display the cumulative performance."""

    try:
        stats = get_performance()

        def formater(valeur, decimales=4):
            if valeur is None:
                return "Not available"
            return f"{valeur:.{decimales}f}"

        # Build the Log Loss chart
        historique = pd.DataFrame(
            stats["historique"],
            columns=[
                "prediction_id",
                "nombre_contrats",
                "log_loss_individuelle",
                "log_loss_cumulee",
                "mae_cumulee",
            ],
        )

        graphique = historique if not historique.empty else None

        # Information about the current period
        message = (
            f"### Monitoring period no. {stats['period_id']}\n"
            f"Evaluated contracts: {stats['nombre_contrats']}\n\n"
            f"Versions: "
            f"{', '.join(stats['model_versions']) or 'None'}"
        )

        return (
            message,
            formater(stats["log_loss"]),
            formater(stats["brier_score"]),
            formater(stats["mae"], 2),
            formater(stats["biais"], 2),
            stats["nombre_contrats"],
            stats["nombre_sinistres"],
            graphique,
        )

    except DATABASE_EXCEPTIONS as erreur:
        raise gr.Error(DATABASE_ERROR) from erreur

    except Exception as erreur:
        raise gr.Error(str(erreur)) from erreur


# ============================================================
# MONITORING RESET
# ============================================================

def reinitialiser_performances(confirmation):
    """Open a new period without deleting the data."""

    if not confirmation:
        raise gr.Error(
            "Please confirm the reset."
        )

    try:
        reset_monitoring()

    except DATABASE_EXCEPTIONS as erreur:
        raise gr.Error(DATABASE_ERROR) from erreur

    except Exception as erreur:
        raise gr.Error(str(erreur)) from erreur

    return (*afficher_performances(), False)

# ============================================================
# MODEL RETRAINING
# ============================================================

def reentrainer_modele(modele, demo, confirmation, admin_token=""):
    """Train a new candidate model."""

    if not confirmation:
        raise gr.Error("Please confirm the retraining.")

    expected_token = os.getenv("RETRAIN_ADMIN_TOKEN")

    if not expected_token or not secrets.compare_digest(
        (admin_token or "").encode(),
        expected_token.encode(),
    ):
        raise gr.Error("Unauthorized retraining.")

    try:
        resultat = train_candidate(
            modele,
            demo=demo,
        )

        return "\n".join(
            f"{cle}: {valeur}"
            for cle, valeur in resultat.items()
        )

    except DATABASE_EXCEPTIONS as erreur:
        raise gr.Error(DATABASE_ERROR) from erreur

    except ValueError as erreur:
        raise gr.Error(str(erreur)) from erreur


# ============================================================
# BUILDING THE GRADIO INTERFACE
# ============================================================

with gr.Blocks() as interface:

    # Application title
    gr.Markdown("# Motor insurance pricing")

    gr.Markdown(
        "Pure premium estimation with Machine Learning. "
        "Enter a contract manually or import "
        "a JSON file directly."
    )

    champs = []

    # ========================================================
    # INPUT TABS
    # ========================================================

    with gr.Tabs():

        # ----------------------------------------------------
        # TAB 1: MANUAL ENTRY
        # ----------------------------------------------------

        with gr.Tab("Manual entry") as tab_manuel:

            gr.Markdown(
                "## Contract characteristics"
            )

            gr.Markdown(
                "Enter the information about the client, "
                "the contract and the vehicle."
            )

            gr.Markdown("Fields marked with * are required.")

            with gr.Accordion(
                "Contract information",
                open=True,
            ):

                # Create the fields automatically
                for nom, valeur in EXEMPLE.items():
                    label = field_label(nom)

                    # Drop-down lists
                    if nom in CHOICES:
                        choix = CHOICES[nom]

                        # An optional list also offers an empty choice
                        if accepts_none(nom):
                            choix = [("", None), *choix]

                        champ = gr.Dropdown(
                            label=label,
                            choices=choix,
                            value=valeur,
                        )

                    # Numeric fields
                    elif isinstance(valeur, (int, float)):
                        champ = gr.Number(
                            label=label,
                            value=valeur,
                        )

                    # Text fields
                    else:
                        champ = gr.Textbox(
                            label=label,
                            value=valeur or "",
                        )

                    champs.append(champ)

            # Manual prediction button
            bouton_manuel = gr.Button(
                "Compute the premium",
                variant="primary",
            )

        # ----------------------------------------------------
        # TAB 2: JSON IMPORT
        # ----------------------------------------------------

        with gr.Tab("Import a JSON") as tab_json:

            gr.Markdown(
                "## Contract import"
            )

            gr.Markdown(
                "Select or drop a JSON file "
                "containing the contract characteristics."
            )

            # JSON file drop area
            fichier_json = gr.File(
                label="Contract JSON file",
                file_types=[".json"],
                file_count="single",
                type="filepath",
            )

            # Button to predict from the file
            bouton_json = gr.Button(
                "Compute the premium from the JSON",
                variant="primary",
            )
        # ----------------------------------------------------
        # TAB 3: HISTORY
        # ----------------------------------------------------

        with gr.Tab("History") as tab_historique:

            gr.Markdown("## Prediction history")

            gr.Markdown(
                "View the 100 most recent predictions "
                "saved in PostgreSQL."
            )

            bouton_historique = gr.Button(
                "Refresh the history",
                variant="primary",
            )

            tableau_historique = gr.Dataframe(
                headers=[
                    "ID",
                    "Date",
                    "Contract",
                    "Frequency (%)",
                    "Claim amount (EUR)",
                    "Premium (EUR)",
                    "Time (ms)",
                    "Version",
                ],
                interactive=False,
            )

            bouton_historique.click(
                fn=afficher_historique,
                inputs=[],
                outputs=tableau_historique,
            )

            interface.load(
                fn=afficher_historique,
                inputs=[],
                outputs=tableau_historique,
            )
        # ----------------------------------------------------
        # TAB 4: REAL RESULTS
        # ----------------------------------------------------

        with gr.Tab("Real results") as tab_feedback:

            gr.Markdown("## Record real results")

            gr.Markdown(
                "Find the prediction identifier "
                "in the History tab."
            )

            with gr.Row():

                prediction_id = gr.Number(
                    label="Prediction ID",
                    precision=0,
                    minimum=1,
                    value=None,
                )

                sinistre_reel = gr.Radio(
                    choices=[
                        ("No claim", 0),
                        ("Claim observed", 1),
                    ],
                    label="Real result",
                    value=None,
                )

                montant_reel = gr.Number(
                    label="Real claim amount (€)",
                    minimum=0,
                    value=0,
                )

            gr.Markdown(
                "A contract without a claim must be "
                "evaluated at the end of its observation period."
            )

            bouton_feedback = gr.Button(
                "Save the real result",
                variant="primary",
            )

            message_feedback = gr.Textbox(
                label="Saving status",
                interactive=False,
            )

            bouton_feedback.click(
                fn=enregistrer_resultat,
                inputs=[
                    prediction_id,
                    sinistre_reel,
                    montant_reel,
                ],
                outputs=message_feedback,
            )

            gr.Markdown("---")

            gr.Markdown("## Import several results")

            gr.Markdown(
                "Expected columns: prediction_id, "
                "nombre_sinistres, montant_sinistre."
            )

            fichier_feedback = gr.File(
                label="Real results CSV file",
                file_types=[".csv"],
                file_count="single",
                type="filepath",
            )

            bouton_import_feedback = gr.Button(
                "Import the results",
                variant="primary",
            )

            message_import = gr.Textbox(
                label="Import status",
                interactive=False,
            )

            bouton_import_feedback.click(
                fn=importer_resultats,
                inputs=fichier_feedback,
                outputs=message_import,
            )

        # ----------------------------------------------------
        # TAB 5: MONITORING
        # ----------------------------------------------------

        with gr.Tab("Monitoring") as tab_monitoring:

            gr.Markdown("# Model performance")

            periode_monitoring = gr.Markdown()

            gr.Markdown("## Frequency model")

            with gr.Row():

                log_loss = gr.Textbox(
                    label="Cumulative Log Loss",
                    interactive=False,
                )

                brier_score = gr.Textbox(
                    label="Brier Score",
                    interactive=False,
                )

            gr.Markdown("## Claim amount model")

            with gr.Row():

                mae = gr.Textbox(
                    label="MAE (€)",
                    interactive=False,
                )

                biais = gr.Textbox(
                    label="Mean bias (€)",
                    interactive=False,
                )

            gr.Markdown("## Evaluated sample")

            with gr.Row():

                nombre_contrats = gr.Number(
                    label="Evaluated contracts",
                    interactive=False,
                )

                nombre_sinistres = gr.Number(
                    label="Observed claims",
                    interactive=False,
                )

            graphique_log_loss = gr.LinePlot(
                x="nombre_contrats",
                y="log_loss_cumulee",
                title="Cumulative Log Loss over time",
                x_title="Number of evaluated contracts",
                y_title="Mean Log Loss",
                visible=False,
            )

            bouton_actualiser_monitoring = gr.Button(
                "Refresh the performance",
                variant="primary",
            )

            sorties_monitoring = [
                periode_monitoring,
                log_loss,
                brier_score,
                mae,
                biais,
                nombre_contrats,
                nombre_sinistres,
                graphique_log_loss,
            ]

            bouton_actualiser_monitoring.click(
                fn=afficher_performances,
                inputs=[],
                outputs=sorties_monitoring,
            )

            tab_monitoring.select(
                fn=afficher_performances,
                inputs=[],
                outputs=sorties_monitoring,
            )

            gr.Markdown("---")

            gr.Markdown("## New monitoring period")

            gr.Markdown(
                "Resetting sets the counters back to zero "
                "without deleting past observations."
            )

            confirmation_reset = gr.Checkbox(
                label="Confirm closing the period",
                value=False,
            )

            bouton_reset = gr.Button(
                "Reset monitoring",
                variant="stop",
            )

            bouton_reset.click(
                fn=reinitialiser_performances,
                inputs=confirmation_reset,
                outputs=[
                    *sorties_monitoring,
                    confirmation_reset,
                ],
            )
            # ------------------------------------------------
            # MODEL RETRAINING
            # ------------------------------------------------

            gr.Markdown("---")
            gr.Markdown("## Model retraining")

            gr.Markdown(
                "Retraining produces a new candidate "
                "model without replacing the active model."
            )

            modele_retrain = gr.Radio(
                choices=[
                    ("Frequency model", "frequence"),
                    ("Claim amount model", "gravite"),
                ],
                label="Model to retrain",
                value="frequence",
            )

            mode_demo = gr.Checkbox(
            label="Demo mode (historical database only)",
            value=True,
            )

            confirmation_retrain = gr.Checkbox(
                label="Confirm the retraining",
                value=False,
            )

            admin_token_retrain = gr.Textbox(
            label="Administrator token",
            type="password",
            placeholder="Enter your administrator token",
            )

            bouton_retrain = gr.Button(
                "Start the retraining",
                variant="primary",
            )

            resultat_retrain = gr.Textbox(
                label="Retraining result",
                lines=10,
                interactive=False,
            )

            bouton_retrain.click(
                fn=reentrainer_modele,
                inputs=[
                    modele_retrain,
                    mode_demo,
                    confirmation_retrain,
                    admin_token_retrain,
                ],
                outputs=resultat_retrain,
                concurrency_limit=1,
            )

    # ========================================================
    # RESULTS SHARED BY BOTH MODES
    # ========================================================

    with gr.Group(visible=True) as bloc_resultats:

        gr.Markdown("---")
        gr.Markdown("## Pricing results")

        with gr.Row():

            frequence = gr.Number(
                label="Claim probability (%)",
                interactive=False,
            )

            gravite = gr.Number(
                label="Expected claim amount (€)",
                interactive=False,
            )

            prime = gr.Number(
                label="Pure premium (€)",
                interactive=False,
            )

        gr.Markdown(
            "**Actuarial formula:** "
            "Pure premium = Claim probability "
            "× Expected claim amount."
        )

    # ========================================================
    # RESULT VISIBILITY DEPENDING ON THE TAB
    # ========================================================

    tab_manuel.select(
        fn=lambda: gr.update(visible=True),
        inputs=[],
        outputs=bloc_resultats,
        queue=False,
    )

    tab_json.select(
        fn=lambda: gr.update(visible=True),
        inputs=[],
        outputs=bloc_resultats,
        queue=False,
    )

    tab_historique.select(
        fn=lambda: gr.update(visible=False),
        inputs=[],
        outputs=bloc_resultats,
        queue=False,
    )
    tab_feedback.select(
        fn=lambda: gr.update(visible=False),
        inputs=[],
        outputs=bloc_resultats,
        queue=False,
    )
    tab_monitoring.select(
        fn=lambda: gr.update(visible=False),
        inputs=[],
        outputs=bloc_resultats,
        queue=False,
    )
    # ========================================================
    # BINDING BUTTONS TO FUNCTIONS
    # ========================================================

    # Prediction from manual entry
    bouton_manuel.click(
        fn=calculer_prime,
        inputs=champs,
        outputs=[frequence, gravite, prime],
    )

    # Prediction from a JSON file
    bouton_json.click(
        fn=calculer_prime_json,
        inputs=[fichier_json],
        outputs=[frequence, gravite, prime],
    )


# ============================================================
# INTEGRATING GRADIO INTO FASTAPI
# ============================================================

app = gr.mount_gradio_app(
    app,
    interface,
    path="/gradio",
)
