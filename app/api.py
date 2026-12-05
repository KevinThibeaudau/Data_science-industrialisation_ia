
import logging
import os
from time import perf_counter

import psycopg
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.database import save_prediction
from app.model_registry import get_active_model_versions
from claim_amount.predict import predict_claim_amount
from frequence.predict import predict_frequency

# ============================================================
# INITIALISATION DE FASTAPI
# ============================================================

app = FastAPI(
    title="Tarification automobile",
    description="API de prédiction des sinistres automobiles",
    version="1.0.0",
)

logger = logging.getLogger(__name__)


# ============================================================
# STRUCTURE DU CONTRAT AUTOMOBILE
# ============================================================

class Contrat(BaseModel):

    id_client: str
    id_vehicule: str
    id_contrat: str

    bonus: float
    type_contrat: str
    duree_contrat: float
    anciennete_info: float
    freq_paiement: str
    paiement: str
    utilisation: str
    code_postal: str
    conducteur2: str

    age_conducteur1: float
    age_conducteur2: float
    sex_conducteur1: str
    sex_conducteur2: str | None

    anciennete_permis1: float
    anciennete_permis2: float

    anciennete_vehicule: float | None
    cylindre_vehicule: float
    din_vehicule: float
    essence_vehicule: str
    marque_vehicule: str
    modele_vehicule: str

    debut_vente_vehicule: float
    fin_vente_vehicule: float
    vitesse_vehicule: float
    type_vehicule: str
    prix_vehicule: float
    poids_vehicule: float


# ============================================================
# STRUCTURES DES REPONSES API
# ============================================================

class FrequenceResponse(BaseModel):
    frequency: float


class ClaimAmountResponse(BaseModel):
    claim_amount: float


class PremiumResponse(BaseModel):
    frequency: float
    claim_amount: float
    premium: float


# ============================================================
# ENDPOINT 1 : VERIFICATION DE L'API
# ============================================================

@app.get("/health")
def health():
    """Vérifie que l'API répond."""

    return {"status": "ok"}


# ============================================================
# ENDPOINT 2 : PREDICTION DE LA FREQUENCE
# ============================================================

@app.post(
    "/predict_frequency",
    response_model=FrequenceResponse,
)
def prediction_frequence(contrat: Contrat):
    """Prédit la probabilité d'au moins un sinistre."""

    donnees = contrat.model_dump()

    try:

        probabilite = predict_frequency(donnees)

    except (ValueError, TypeError) as erreur:

        raise HTTPException(
            status_code=422,
            detail=str(erreur),
        ) from erreur

    return {"frequency": probabilite}


# ============================================================
# ENDPOINT 3 : PREDICTION DE LA GRAVITE
# ============================================================

@app.post(
    "/predict_claim_amount",
    response_model=ClaimAmountResponse,
)
def claim_amount_prediction(contract: Contrat):
    """Prédit le montant attendu du sinistre en euros."""

    try:

        amount = predict_claim_amount(
            contract.model_dump()
        )

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    return {"claim_amount": amount}


# ============================================================
# ENDPOINT 4 : CALCUL ET STOCKAGE DE LA PRIME PURE
# ============================================================

@app.post(
    "/predict_premium",
    response_model=PremiumResponse,
)
def premium_endpoint(contract: Contrat):
    """Calcule et enregistre la prime pure."""

    # Démarrage du chronomètre
    start_time = perf_counter()

    # Conversion du contrat en dictionnaire Python
    data = contract.model_dump()

    try:

        # Prédiction de la fréquence
        probability = float(
            predict_frequency(data)
        )

        # Prédiction de la gravité
        amount = float(
            predict_claim_amount(data)
        )

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    # Calcul de la prime pure
    premium = probability * amount

    # Calcul du temps de prédiction en millisecondes
    execution_time_ms = (
        perf_counter() - start_time
    ) * 1000

    # Vérification de la configuration PostgreSQL
    if os.getenv("DATABASE_URL"):

        try:

            # Enregistrement dans la base de données
            prediction_id = save_prediction(
                input_data=data,
                frequency=probability,
                claim_amount=amount,
                premium=premium,
                execution_time_ms=execution_time_ms,
                model_version=get_active_model_versions(),
            )

            # Confirmation de l'enregistrement
            logger.info(
                "Prediction enregistree dans PostgreSQL : ID %s",
                prediction_id,
            )

        except psycopg.Error as error:

            logger.exception(
                "Erreur de stockage PostgreSQL."
            )

            raise HTTPException(
                status_code=503,
                detail="Base de donnees indisponible.",
            ) from error

    else:

        # Avertissement si PostgreSQL n'est pas configuré
        logger.warning(
            "DATABASE_URL absente : prediction non enregistree."
        )

    # Retour des résultats
    return {
        "frequency": probability,
        "claim_amount": amount,
        "premium": premium,
    }
