
import json
import gradio as gr

from fastapi import HTTPException
from pydantic import ValidationError
from app.api import app, Contrat, premium_endpoint


# ============================================================
# CONTRAT DE DEMONSTRATION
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
# FONCTION COMMUNE DE TARIFICATION
# ============================================================

def predire_contrat(donnees):
    """Valide le contrat et calcule les trois prédictions."""

    try:
        # Validation du contrat avec Pydantic
        contrat = Contrat(**donnees)

        # Appel de la fonction de prédiction FastAPI
        resultat = premium_endpoint(contrat)

        # Mise en forme des résultats
        return (
            round(resultat["frequency"] * 100, 4),
            round(resultat["claim_amount"], 2),
            round(resultat["premium"], 2),
        )

    except ValidationError as erreur:
        raise gr.Error(str(erreur)) from erreur

    except HTTPException as erreur:
        raise gr.Error(str(erreur.detail)) from erreur


# ============================================================
# MODE 1 : SAISIE MANUELLE
# ============================================================

def calculer_prime(*valeurs):
    """Transforme les champs saisis en dictionnaire."""

    # Association des noms de variables aux valeurs saisies
    donnees = dict(zip(EXEMPLE.keys(), valeurs))

    # Gestion du second conducteur absent
    if not donnees["sex_conducteur2"]:
        donnees["sex_conducteur2"] = None

    # Appel de la fonction commune de tarification
    return predire_contrat(donnees)


# ============================================================
# MODE 2 : IMPORTATION JSON
# ============================================================

def calculer_prime_json(fichier):
    """Charge un fichier JSON et calcule la prime."""

    # Vérification de la présence du fichier
    if fichier is None:
        raise gr.Error("Veuillez importer un fichier JSON.")

    try:
        # Lecture du fichier importé
        with open(fichier, "r", encoding="utf-8-sig") as f:
            donnees = json.load(f)

    except json.JSONDecodeError as erreur:
        raise gr.Error(
            "Le fichier JSON est invalide."
        ) from erreur

    except (OSError, UnicodeError) as erreur:
        raise gr.Error(
            "Impossible de lire le fichier."
        ) from erreur

    # Vérification de la structure du JSON
    if not isinstance(donnees, dict):
        raise gr.Error(
            "Le fichier doit contenir un seul contrat JSON."
        )

    # Gestion du second conducteur absent
    if not donnees.get("sex_conducteur2"):
        donnees["sex_conducteur2"] = None

    # Appel de la fonction commune de tarification
    return predire_contrat(donnees)


# ============================================================
# CONSTRUCTION DE L'INTERFACE GRADIO
# ============================================================

with gr.Blocks() as interface:

    # Titre de l'application
    gr.Markdown("# Tarification automobile")

    gr.Markdown(
        "Estimation de la prime pure par Machine Learning. "
        "Renseignez manuellement un contrat ou importez "
        "directement un fichier JSON."
    )

    champs = []

    # ========================================================
    # ONGLETS DE SAISIE
    # ========================================================

    with gr.Tabs():

        # ----------------------------------------------------
        # ONGLET 1 : SAISIE MANUELLE
        # ----------------------------------------------------

        with gr.Tab("Saisie manuelle"):

            gr.Markdown(
                "## Caractéristiques du contrat"
            )

            gr.Markdown(
                "Renseignez les informations du client, "
                "du contrat et du véhicule."
            )

            with gr.Accordion(
                "Informations du contrat",
                open=True,
            ):

                # Création automatique des champs
                for nom, valeur in EXEMPLE.items():

                    # Champs numériques
                    if isinstance(valeur, (int, float)):
                        champ = gr.Number(
                            label=nom,
                            value=valeur,
                        )

                    # Champs textuels
                    else:
                        champ = gr.Textbox(
                            label=nom,
                            value=valeur or "",
                        )

                    champs.append(champ)

            # Bouton de prédiction manuelle
            bouton_manuel = gr.Button(
                "Calculer la prime",
                variant="primary",
            )

        # ----------------------------------------------------
        # ONGLET 2 : IMPORTATION JSON
        # ----------------------------------------------------

        with gr.Tab("Importer un JSON"):

            gr.Markdown(
                "## Importation d'un contrat"
            )

            gr.Markdown(
                "Sélectionnez ou déposez un fichier JSON "
                "contenant les caractéristiques du contrat."
            )

            # Zone de dépôt du fichier JSON
            fichier_json = gr.File(
                label="Fichier JSON du contrat",
                file_types=[".json"],
                file_count="single",
                type="filepath",
            )

            # Bouton de prédiction depuis le fichier
            bouton_json = gr.Button(
                "Calculer la prime depuis le JSON",
                variant="primary",
            )

    # ========================================================
    # RESULTATS COMMUNS AUX DEUX MODES
    # ========================================================

    gr.Markdown("---")
    gr.Markdown("## Résultats de la tarification")

    with gr.Row():

        frequence = gr.Number(
            label="Probabilité de sinistre (%)",
            interactive=False,
        )

        gravite = gr.Number(
            label="Montant attendu du sinistre (€)",
            interactive=False,
        )

        prime = gr.Number(
            label="Prime pure (€)",
            interactive=False,
        )

    gr.Markdown(
        "**Formule actuarielle :** "
        "Prime pure = Probabilité de sinistre "
        "× Montant attendu du sinistre."
    )

    # ========================================================
    # ASSOCIATION DES BOUTONS AUX FONCTIONS
    # ========================================================

    # Prédiction depuis la saisie manuelle
    bouton_manuel.click(
        fn=calculer_prime,
        inputs=champs,
        outputs=[frequence, gravite, prime],
    )

    # Prédiction depuis un fichier JSON
    bouton_json.click(
        fn=calculer_prime_json,
        inputs=[fichier_json],
        outputs=[frequence, gravite, prime],
    )


# ============================================================
# INTEGRATION DE GRADIO DANS FASTAPI
# ============================================================

app = gr.mount_gradio_app(
    app,
    interface,
    path="/gradio",
)
