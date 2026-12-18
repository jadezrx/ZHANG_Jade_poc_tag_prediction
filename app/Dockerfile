# Image du site Streamlit. L'app ne charge aucun modèle : tout vient de l'API (variable API_URL, obligatoire).
# Construire depuis la racine du projet :
#   docker build -f app/Dockerfile -t prediction-app .
#   docker run -p 8501:8501 -e API_URL=http://host.docker.internal:8000 prediction-app
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# le dossier app/ suffit (client de l'API, formulaire, thème) : ni src/ ni models/
COPY app/ app/
COPY .streamlit/ .streamlit/

RUN useradd --create-home appuser
USER appuser

# Render fournit le port dans la variable PORT ; 8501 en local
EXPOSE 8501
CMD ["sh", "-c", "streamlit run app/streamlit_app.py --server.port ${PORT:-8501} --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false"]
