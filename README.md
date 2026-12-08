# Motor insurance pricing API

Machine learning pricing of motor insurance contracts: an XGBoost claim frequency model, an XGBoost claim amount model, a FastAPI service and a Gradio interface.

**Pure premium = claim frequency × claim amount**

## Quick start

Requirements: Python 3.13 and [uv](https://docs.astral.sh/uv/). On macOS, XGBoost also needs `brew install libomp`.

```bash
uv sync
uv run uvicorn app.interface:app --reload
```

- API documentation (Swagger): http://127.0.0.1:8000/docs
- OpenAPI schema: http://127.0.0.1:8000/openapi.json
- Web interface: http://127.0.0.1:8000/gradio/

## API

| Route | Method | Response |
|---|---|---|
| `/health` | GET | `{"status": "ok"}` |
| `/predict_frequency` | POST | `{"frequency": 0.12}` |
| `/predict_claim_amount` | POST | `{"claim_amount": 1500.0}` |
| `/predict_premium` | POST | `{"frequency": 0.12, "claim_amount": 1500.0, "premium": 180.0}` |

The prediction routes take one contract in JSON. A complete example is shown in `/docs`.

Optional fields:

- `id_client`, `id_vehicule`, `id_contrat`: may be omitted or `null`, no model uses them.
- `freq_paiement`, `sex_conducteur2`, `anciennete_vehicule`, `age_conducteur2`, `anciennete_permis2`: may be `null`, but must be present.

All other fields are required.

| Status | Meaning |
|---|---|
| 200 | Success |
| 422 | Invalid input: missing field, wrong type, value out of range |
| 503 | A model file or the database is unavailable |

## Database

PostgreSQL is optional for predictions. It is required for the history, the real results and the monitoring. When `DATABASE_URL` is set, the tables are created at startup.

```bash
export DATABASE_URL="postgresql://localhost:5432/pricing"
```

## Docker

Complete application with PostgreSQL:

```bash
docker compose up --build     # start
docker compose down           # stop, data is kept
```

Image alone, without a database:

```bash
docker build -t pricing-api .
docker run --rm -p 8000:8000 pricing-api
```

## Quality and tests

```bash
uv run ruff check .
uv run pytest -v tests/
```

Tests cover data preparation, API responses and errors (with mocked models), and integration with the served models. They never write to the real prediction log or database.

## CI/CD

On every Pull Request, GitHub Actions runs the linter and the tests, then builds the Docker image and calls the running container. On `main`, the image is also published to the GitHub Container Registry. See [DEPLOYMENT.md](DEPLOYMENT.md) for the hosting.

## Project layout

| Path | Content |
|---|---|
| `app/` | API, web interface, database, monitoring, retraining |
| `frequence/` | Claim frequency model |
| `claim_amount/` | Claim amount model |
| `artifacts/` | The two served models |
| `tests/` | Automated tests |

## Retraining

Retraining needs `data/train.csv`, which is not committed. It creates a candidate model and never replaces the served one automatically:

```bash
uv run python -m app.retraining_candidates frequence --demo
uv run python -m app.model_registry list
```

## Known limitations

- The frequency model uses the sex of the drivers, which is not allowed for insurance pricing in the EU since 2012. The claim amount model does not use it. The frequency model should be retrained without it before any real use.
- Retraining on real feedback does not work yet: the column `eligible_for_training` is missing from the database.
- There is no authentication. Do not store real client data in a public deployment.
