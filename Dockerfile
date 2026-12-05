
FROM python:3.13-slim

# Copy uv from its official image
COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/

WORKDIR /app

# Use the Python already included in the image
ENV UV_PYTHON_DOWNLOADS=0

# Copy the dependency configuration
COPY pyproject.toml uv.lock ./

# Install production dependencies only
RUN uv sync --locked --no-dev --no-install-project --no-cache

# Copy the application and the model
COPY app/ ./app/
COPY frequence/ ./frequence/
COPY claim_amount/ ./claim_amount/
COPY artifacts/ ./artifacts/

# Use the Python of the virtual environment created by uv
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
