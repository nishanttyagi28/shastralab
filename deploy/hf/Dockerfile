FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 user

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

WORKDIR /home/user/app
COPY --chown=user pyproject.toml README.md LICENSE ./
COPY --chown=user shastralab ./shastralab
RUN pip install --no-cache-dir -e .
COPY --chown=user cockpit ./cockpit
COPY --chown=user tests/fixtures/pit ./tests/fixtures/pit
RUN mkdir -p /home/user/app/data && chown user:user /home/user/app /home/user/app/data

USER user
ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    SHASTRA_RAG_BACKEND=cited \
    SHASTRALAB_BROKER=simulated \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/v5/health', timeout=4)"
CMD ["uvicorn", "shastralab.deploy:create_demo_app", "--factory", "--host", "0.0.0.0", \
     "--port", "7860", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*"]
