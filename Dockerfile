# Image de l'API de prédiction (modèle ML). Construire et lancer depuis la racine du projet :
#   docker build -t tag-prediction-api .
#   docker run -p 8000:8000 tag-prediction-api
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dépendances d'abord : cette couche reste en cache tant que api/requirements.txt ne change pas
COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Code et modèle ML (BERT, données et notebooks sont exclus par .dockerignore)
COPY src/ src/
COPY api/ api/
COPY models/ZHANG_Jade_ml_model.joblib models/top_tags.json models/test_results.csv models/metadata.json models/

# L'API ne tourne pas en root
RUN useradd --create-home appuser
USER appuser

# Render fournit le port dans la variable PORT ; 8000 en local
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
