import json

import gradio as gr
import pandas as pd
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
# CONSULTATION DE L'HISTORIQUE POSTGRESQL
# ============================================================

def afficher_historique():
    """Recupere les 100 dernieres predictions."""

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
            "Impossible de consulter PostgreSQL."
        ) from erreur
# ============================================================
# ENREGISTREMENT DES RESULTATS REELS
# ============================================================

def enregistrer_resultat(prediction_id, sinistre, montant):
    """Enregistre le resultat reel d'un contrat."""

    if prediction_id is None:
        raise gr.Error("Veuillez renseigner un identifiant.")

    if sinistre is None:
        raise gr.Error("Veuillez indiquer le resultat reel.")

    if montant is None:
        raise gr.Error("Veuillez renseigner un montant.")

    try:
        return save_feedback(
            int(prediction_id),
            int(sinistre),
            float(montant),
        )

    except ValueError as erreur:
        raise gr.Error(str(erreur)) from erreur


def importer_resultats(fichier):
    """Importe les resultats reels depuis un fichier CSV."""

    if fichier is None:
        raise gr.Error("Veuillez importer un fichier CSV.")

    try:
        nombre = import_feedback_csv(fichier)

        return (
            f"{nombre} resultat(s) reel(s) "
            "enregistre(s) avec succes."
        )

    except (ValueError, OSError, UnicodeError) as erreur:
        raise gr.Error(str(erreur)) from erreur

    # ============================================================
# AFFICHAGE DES PERFORMANCES
# ============================================================

def afficher_performances():
    """Recupere et affiche les performances cumulees."""

    try:
        stats = get_performance()

        def formater(valeur, decimales=4):
            if valeur is None:
                return "Non disponible"
            return f"{valeur:.{decimales}f}"

        # Construction du graphique de Log Loss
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

        # Information sur la periode actuelle
        message = (
            f"### Periode de monitoring n° {stats['period_id']}\n"
            f"Contrats evalues : {stats['nombre_contrats']}\n\n"
            f"Versions : "
            f"{', '.join(stats['model_versions']) or 'Aucune'}"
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

    except Exception as erreur:
        raise gr.Error(str(erreur)) from erreur


# ============================================================
# REINITIALISATION DU MONITORING
# ============================================================

def reinitialiser_performances(confirmation):
    """Ouvre une nouvelle periode sans supprimer les donnees."""

    if not confirmation:
        raise gr.Error(
            "Veuillez confirmer la reinitialisation."
        )

    try:
        reset_monitoring()

    except Exception as erreur:
        raise gr.Error(str(erreur)) from erreur

    return (*afficher_performances(), False)

# ============================================================
# REENTRAINEMENT DES MODELES
# ============================================================

def reentrainer_modele(modele, demo, confirmation):
    """Entraine un nouveau modele candidat."""

    if not confirmation:
        raise gr.Error(
            "Veuillez confirmer le reentrainement."
        )

    try:
        resultat = train_candidate(
            modele,
            demo=demo,
        )

        return "\n".join(
            f"{cle} : {valeur}"
            for cle, valeur in resultat.items()
        )

    except Exception as erreur:
        raise gr.Error(str(erreur)) from erreur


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

        with gr.Tab("Saisie manuelle") as tab_manuel:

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

        with gr.Tab("Importer un JSON") as tab_json:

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
        # ----------------------------------------------------
        # ONGLET 3 : HISTORIQUE
        # ----------------------------------------------------

        with gr.Tab("Historique") as tab_historique:

            gr.Markdown("## Historique des predictions")

            gr.Markdown(
                "Consultation des 100 dernieres predictions "
                "enregistrees dans PostgreSQL."
            )

            bouton_historique = gr.Button(
                "Actualiser l'historique",
                variant="primary",
            )

            tableau_historique = gr.Dataframe(
                headers=[
                    "ID",
                    "Date",
                    "Contrat",
                    "Frequence (%)",
                    "Gravite (EUR)",
                    "Prime (EUR)",
                    "Temps (ms)",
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
        # ONGLET 4 : RESULTATS REELS
        # ----------------------------------------------------

        with gr.Tab("Résultats réels") as tab_feedback:

            gr.Markdown("## Enregistrer les résultats réels")

            gr.Markdown(
                "Retrouvez l'identifiant de la prédiction "
                "dans l'onglet Historique."
            )

            with gr.Row():

                prediction_id = gr.Number(
                    label="ID de la prédiction",
                    precision=0,
                    minimum=1,
                    value=None,
                )

                sinistre_reel = gr.Radio(
                    choices=[
                        ("Aucun sinistre", 0),
                        ("Sinistre constaté", 1),
                    ],
                    label="Résultat réel",
                    value=None,
                )

                montant_reel = gr.Number(
                    label="Montant réel du sinistre (€)",
                    minimum=0,
                    value=0,
                )

            gr.Markdown(
                "Un contrat sans sinistre doit être "
                "évalué à la fin de sa période d'observation."
            )

            bouton_feedback = gr.Button(
                "Enregistrer le résultat réel",
                variant="primary",
            )

            message_feedback = gr.Textbox(
                label="Statut de l'enregistrement",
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

            gr.Markdown("## Importation de plusieurs résultats")

            gr.Markdown(
                "Colonnes attendues : prediction_id, "
                "nombre_sinistres, montant_sinistre."
            )

            fichier_feedback = gr.File(
                label="Fichier CSV des résultats réels",
                file_types=[".csv"],
                file_count="single",
                type="filepath",
            )

            bouton_import_feedback = gr.Button(
                "Importer les résultats",
                variant="primary",
            )

            message_import = gr.Textbox(
                label="Statut de l'importation",
                interactive=False,
            )

            bouton_import_feedback.click(
                fn=importer_resultats,
                inputs=fichier_feedback,
                outputs=message_import,
            )

        # ----------------------------------------------------
        # ONGLET 5 : MONITORING
        # ----------------------------------------------------

        with gr.Tab("Monitoring") as tab_monitoring:

            gr.Markdown("# Performance des modèles")

            periode_monitoring = gr.Markdown()

            gr.Markdown("## Modèle de fréquence")

            with gr.Row():

                log_loss = gr.Textbox(
                    label="Log Loss cumulée",
                    interactive=False,
                )

                brier_score = gr.Textbox(
                    label="Brier Score",
                    interactive=False,
                )

            gr.Markdown("## Modèle de gravité")

            with gr.Row():

                mae = gr.Textbox(
                    label="MAE (€)",
                    interactive=False,
                )

                biais = gr.Textbox(
                    label="Biais moyen (€)",
                    interactive=False,
                )

            gr.Markdown("## Échantillon évalué")

            with gr.Row():

                nombre_contrats = gr.Number(
                    label="Contrats évalués",
                    interactive=False,
                )

                nombre_sinistres = gr.Number(
                    label="Sinistres observés",
                    interactive=False,
                )

            graphique_log_loss = gr.LinePlot(
                x="nombre_contrats",
                y="log_loss_cumulee",
                title="Évolution de la Log Loss cumulée",
                x_title="Nombre de contrats évalués",
                y_title="Log Loss moyenne",
            )

            bouton_actualiser_monitoring = gr.Button(
                "Actualiser les performances",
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

            gr.Markdown("## Nouvelle période de monitoring")

            gr.Markdown(
                "La réinitialisation remet les compteurs à zéro "
                "sans supprimer les anciennes observations."
            )

            confirmation_reset = gr.Checkbox(
                label="Confirmer la clôture de la période",
                value=False,
            )

            bouton_reset = gr.Button(
                "Réinitialiser le monitoring",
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
            # REENTRAINEMENT DES MODELES
            # ------------------------------------------------

            gr.Markdown("---")
            gr.Markdown("## Réentraînement des modèles")

            gr.Markdown(
                "Le réentraînement génère un nouveau modèle "
                "candidat sans remplacer le modèle actif."
            )

            modele_retrain = gr.Radio(
                choices=[
                    ("Modèle de fréquence", "frequence"),
                    ("Modèle de gravité", "gravite"),
                ],
                label="Modèle à réentraîner",
                value="frequence",
            )

            mode_demo = gr.Checkbox(
                label="Mode démonstration (train.csv uniquement)",
                value=True,
            )

            confirmation_retrain = gr.Checkbox(
                label="Confirmer le réentraînement",
                value=False,
            )

            bouton_retrain = gr.Button(
                "Lancer le réentraînement",
                variant="primary",
            )

            resultat_retrain = gr.Textbox(
                label="Résultat du réentraînement",
                lines=10,
                interactive=False,
            )

            bouton_retrain.click(
                fn=reentrainer_modele,
                inputs=[
                    modele_retrain,
                    mode_demo,
                    confirmation_retrain,
                ],
                outputs=resultat_retrain,
                concurrency_limit=1,
            )

    # ========================================================
    # RESULTATS COMMUNS AUX DEUX MODES
    # ========================================================

    with gr.Group(visible=True) as bloc_resultats:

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
    # VISIBILITE DES RESULTATS SELON L'ONGLET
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
