
import logging
import os
from contextlib import asynccontextmanager
from time import perf_counter

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app.database import save_prediction, setup_database
from app.model_registry import get_active_model_versions
from claim_amount.predict import predict_claim_amount
from frequence.predict import predict_frequency

logger = logging.getLogger(__name__)


# ============================================================
# FASTAPI INITIALIZATION
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepare the database when the application starts."""

    if os.getenv("DATABASE_URL"):

        try:
            setup_database()

        except psycopg.Error:
            # The application still starts: /health keeps answering.
            logger.exception("The database could not be prepared.")

    yield


app = FastAPI(
    lifespan=lifespan,
    title="Motor insurance pricing",
    description="Motor insurance claim prediction API",
    version="1.0.0",
)


# ============================================================
# ERROR HANDLING
# ============================================================

@app.exception_handler(RequestValidationError)
def invalid_request_handler(request: Request, error: RequestValidationError):
    """Return a 422 that lists the invalid fields."""

    # The rejected values are not sent back: NaN or Infinity cannot be
    # written in JSON and would turn the 422 into a 500.
    details = [
        {"loc": e["loc"], "msg": e["msg"], "type": e["type"]}
        for e in error.errors()
    ]

    return JSONResponse(status_code=422, content={"detail": details})


@app.exception_handler(FileNotFoundError)
def missing_model_handler(request: Request, error: FileNotFoundError):
    """Return a 503 when a model file is missing."""

    logger.error("Missing file: %s", error)

    return JSONResponse(status_code=503, content={"detail": "Model unavailable."})


# ============================================================
# MOTOR INSURANCE CONTRACT STRUCTURE
# ============================================================

# Example shown in the Swagger page (/docs).
CONTRACT_EXAMPLE = {
    "id_client": "A00000001",
    "id_vehicule": "V01",
    "id_contrat": "A00000001-V01",
    "bonus": 0.5,
    "type_contrat": "Maxi",
    "duree_contrat": 29,
    "anciennete_info": 9,
    "freq_paiement": "Biannual",
    "paiement": "No",
    "utilisation": "Retired",
    "code_postal": "36233",
    "conducteur2": "No",
    "age_conducteur1": 85,
    "age_conducteur2": 0,
    "sex_conducteur1": "M",
    "sex_conducteur2": None,
    "anciennete_permis1": 62,
    "anciennete_permis2": 0,
    "anciennete_vehicule": 10,
    "cylindre_vehicule": 1587,
    "din_vehicule": 98,
    "essence_vehicule": "Gasoline",
    "marque_vehicule": "PEUGEOT",
    "modele_vehicule": "306",
    "debut_vente_vehicule": 10,
    "fin_vente_vehicule": 9,
    "vitesse_vehicule": 182,
    "type_vehicule": "Tourism",
    "prix_vehicule": 20700,
    "poids_vehicule": 1210,
}


# Numbers must be positive or zero. The upper limits are deliberately wide:
# they only reject values that cannot be real.
class Contrat(BaseModel):

    # strict: the text "0.5" is not accepted where a number is expected.
    # allow_inf_nan: NaN and Infinity are rejected.
    model_config = ConfigDict(
        strict=True,
        allow_inf_nan=False,
        json_schema_extra={"examples": [CONTRACT_EXAMPLE]},
    )

    # Optional: no model uses the identifiers.
    id_client: str | None = None
    id_vehicule: str | None = None
    id_contrat: str | None = None

    bonus: float = Field(ge=0, le=10)
    type_contrat: str
    duree_contrat: float = Field(ge=0, le=1_000)
    anciennete_info: float = Field(ge=0, le=1_000)
    freq_paiement: str | None
    paiement: str
    utilisation: str
    code_postal: str
    conducteur2: str

    age_conducteur1: float = Field(ge=0, le=130)
    age_conducteur2: float | None = Field(ge=0, le=130)
    sex_conducteur1: str
    sex_conducteur2: str | None

    anciennete_permis1: float = Field(ge=0, le=130)
    anciennete_permis2: float | None = Field(ge=0, le=130)

    anciennete_vehicule: float | None = Field(ge=0, le=200)
    cylindre_vehicule: float = Field(ge=0, le=20_000)
    din_vehicule: float = Field(ge=0, le=3_000)
    essence_vehicule: str
    marque_vehicule: str
    modele_vehicule: str

    debut_vente_vehicule: float = Field(ge=0, le=200)
    fin_vente_vehicule: float = Field(ge=0, le=200)
    vitesse_vehicule: float = Field(ge=0, le=600)
    type_vehicule: str
    prix_vehicule: float = Field(ge=0, le=10_000_000)
    poids_vehicule: float = Field(ge=0, le=100_000)


# FastAPI removes null values from the examples of the documentation, so the
# example of /docs would miss "sex_conducteur2". It is put back here.
default_openapi = app.openapi


def openapi_with_complete_example():
    """Return the OpenAPI schema with the complete contract example."""

    schema = default_openapi()
    schema["components"]["schemas"]["Contrat"]["examples"] = [CONTRACT_EXAMPLE]

    return schema


app.openapi = openapi_with_complete_example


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
