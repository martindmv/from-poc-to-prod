# Image de production : API FastAPI + interface Streamlit, modèles data science (complet et 10k), sans torch.
# Construire : docker build -t tagsuggest .
# Lancer     : docker run --rm -p 8501:8501 tagsuggest   puis http://localhost:8501

# --- Étape 1 : télécharger les poids depuis le Hugging Face Hub (huggingface_hub ne va pas dans l'image finale)
FROM python:3.13-slim AS weights
# Révision figée du repo de modèles : changer ce sha pour déployer de nouveaux poids.
ARG MODELS_REPO=martindmv/tagsuggest-models
ARG MODELS_REVISION=8f9e32d0ebb63e093f330239f69abaec6962a682
RUN pip install --no-cache-dir --disable-pip-version-check huggingface_hub
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('${MODELS_REPO}', revision='${MODELS_REVISION}', \
allow_patterns=['data_science/*', 'data_science_10k/*'], local_dir='/weights')" \
 && test -f /weights/data_science/model.joblib && test -f /weights/data_science_10k/model.joblib

# --- Étape 2 : image finale
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# Dépendances d'abord (couche mise en cache tant que requirements-deploy.txt ne change pas)
COPY requirements-deploy.txt .
RUN pip install -r requirements-deploy.txt

COPY pyproject.toml .
COPY tagsuggest/ tagsuggest/
RUN pip install --no-deps . && rm -rf build

COPY --from=weights /weights/data_science /models/data_science
COPY --from=weights /weights/data_science_10k /models/data_science_10k

RUN useradd --create-home app
USER app

ENV TAGSUGGEST_MODELS_DIR=/models \
    TAGSUGGEST_DEFAULT_MODEL=data_science \
    PORT=8501
EXPOSE 8501

# Render fournit le port public dans $PORT. Seule l'interface écoute dehors ; l'API reste sur 127.0.0.1.
CMD ["sh", "-c", "exec python -m tagsuggest.serve --headless --ui-address 0.0.0.0 --ui-port \"$PORT\""]
