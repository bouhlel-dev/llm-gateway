FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=10

WORKDIR /app
COPY . /app
# The CPU index first: PyPI's Linux torch wheel bundles the CUDA runtime, which would add gigabytes to an image that only runs a 110M-parameter model.
# The cache mount keeps a rebuild after a source edit from re-downloading that wheel.
RUN --mount=type=cache,target=/root/.cache/pip pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install ".[semantic]"

# Baked in, not fetched at request time: this CDN intermittently stalls, and a stalled download used to sit
# on the embedder lock while every semantic lookup waited behind it. Failing here fails the build loudly.
ENV HF_HUB_DOWNLOAD_TIMEOUT=60
RUN python -c "from app.core.config import Settings; from sentence_transformers import SentenceTransformer; SentenceTransformer(Settings().embedding_model)"
# The model is on disk from here on, so a missing file becomes an immediate error the cache fails open on.
ENV HF_HUB_OFFLINE=1

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
