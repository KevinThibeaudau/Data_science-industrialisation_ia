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

# Copy the application and the models
COPY app/ ./app/
COPY frequence/ ./frequence/
COPY claim_amount/ ./claim_amount/
COPY artifacts/ ./artifacts/

# Run as an ordinary user, who may only write in the prediction log folder
# and in the folder of the retrained candidate models
RUN useradd --create-home appuser \
    && mkdir monitoring_data artifacts/candidates \
    && chown appuser monitoring_data artifacts/candidates
USER appuser

# Use the Python of the virtual environment created by uv
ENV PATH="/app/.venv/bin:$PATH"

# Hosting services such as Render choose the port through this variable
ENV PORT=8000
EXPOSE 8000

# Docker calls /health regularly to know whether the application responds
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"

# app.interface serves the API and the Gradio interface (/gradio/)
# "sh -c" replaces ${PORT} by its value; "exec" lets the server receive stop signals
CMD ["sh", "-c", "exec python -m uvicorn app.interface:app --host 0.0.0.0 --port ${PORT}"]
