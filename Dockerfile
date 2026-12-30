FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY arthaquant ./arthaquant
COPY scripts ./scripts
COPY ui ./ui
COPY bi ./bi
COPY cockpit ./cockpit
COPY tests/fixtures/pit ./tests/fixtures/pit

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir ".[kronos,ui]"

RUN useradd --create-home --uid 1000 arthaquant \
    && mkdir -p /models /app/data \
    && chown -R arthaquant:arthaquant /app /models
USER arthaquant

ENV ARTHAQUANT_MODEL_CACHE=/models \
    HF_HUB_OFFLINE=1

EXPOSE 8000
CMD ["uvicorn", "arthaquant.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
