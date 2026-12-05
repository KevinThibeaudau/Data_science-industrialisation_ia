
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
# FASTAPI INITIALIZATION
# ============================================================

app = FastAPI(
    title="Motor insurance pricing",
    description="Motor insurance claim prediction API",
    version="1.0.0",
)

logger = logging.getLogger(__name__)


# ============================================================
# MOTOR INSURANCE CONTRACT STRUCTURE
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
# API RESPONSE STRUCTURES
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
# ENDPOINT 1: API HEALTH CHECK
# ============================================================

@app.get("/health")
def health():
    """Check that the API responds."""

    return {"status": "ok"}


# ============================================================
# ENDPOINT 2: FREQUENCY PREDICTION
# ============================================================

@app.post(
    "/predict_frequency",
    response_model=FrequenceResponse,
)
def prediction_frequence(contrat: Contrat):
    """Predict the probability of at least one claim."""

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
# ENDPOINT 3: CLAIM AMOUNT PREDICTION
# ============================================================

@app.post(
    "/predict_claim_amount",
    response_model=ClaimAmountResponse,
)
def claim_amount_prediction(contract: Contrat):
    """Predict the expected claim amount in euros."""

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
# ENDPOINT 4: PURE PREMIUM COMPUTATION AND STORAGE
# ============================================================

@app.post(
    "/predict_premium",
    response_model=PremiumResponse,
)
def premium_endpoint(contract: Contrat):
    """Compute and save the pure premium."""

    # Start the timer
    start_time = perf_counter()

    # Convert the contract to a Python dictionary
    data = contract.model_dump()

    try:

        # Frequency prediction
        probability = float(
            predict_frequency(data)
        )

        # Claim amount prediction
        amount = float(
            predict_claim_amount(data)
        )

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    # Pure premium computation
    premium = probability * amount

    # Prediction time in milliseconds
    execution_time_ms = (
        perf_counter() - start_time
    ) * 1000

    # Check the PostgreSQL configuration
    if os.getenv("DATABASE_URL"):

        try:

            # Save to the database
            prediction_id = save_prediction(
                input_data=data,
                frequency=probability,
                claim_amount=amount,
                premium=premium,
                execution_time_ms=execution_time_ms,
                model_version=get_active_model_versions(),
            )

            # Confirm the record was saved
            logger.info(
                "Prediction saved in PostgreSQL: ID %s",
                prediction_id,
            )

        except psycopg.Error as error:

            logger.exception(
                "PostgreSQL storage error."
            )

            raise HTTPException(
                status_code=503,
                detail="Database unavailable.",
            ) from error

    else:

        # Warn if PostgreSQL is not configured
        logger.warning(
            "DATABASE_URL missing: prediction not saved."
        )

    # Return the results
    return {
        "frequency": probability,
        "claim_amount": amount,
        "premium": premium,
    }
