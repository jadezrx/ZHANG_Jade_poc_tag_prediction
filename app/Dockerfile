# Image du site Streamlit. Construire depuis la racine du projet (le contexte doit contenir src/) :
#   docker build -f app/Dockerfile -t tag-prediction-app .
#   docker run -p 8501:8501 -e API_URL=https://tag-prediction-zhang-jade.onrender.com tag-prediction-app
# Sans API_URL, l'app charge le modèle ML elle-même.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY app/ app/
COPY .streamlit/ .streamlit/
COPY models/ZHANG_Jade_ml_model.joblib models/top_tags.json models/test_results.csv models/metadata.json models/

RUN useradd --create-home appuser
USER appuser

# Render fournit le port dans la variable PORT ; 8501 en local
EXPOSE 8501
CMD ["sh", "-c", "streamlit run app/streamlit_app.py --server.port ${PORT:-8501} --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false"]
