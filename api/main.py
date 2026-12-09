"""API de prédiction du tag principal d'un post Stack Overflow à partir de son titre.

Lancer depuis la racine du projet :
    uvicorn api.main:app --reload
puis ouvrir http://127.0.0.1:8000/docs
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.predict import TagPredictor

TOP_N = 3

app = FastAPI(
    title="Stack Overflow tag prediction",
    description="Prédit les 3 tags principaux les plus probables d'un post à partir de son titre "
                "(modèle ML : TF-IDF + régression logistique).",
)

# Chargé une seule fois, au démarrage de l'API
predictor = TagPredictor()
top_tags = predictor.tags


class TitleIn(BaseModel):
    title: str = Field(min_length=1, max_length=300, examples=["How to parse JSON in Python?"])


class TitlesIn(BaseModel):
    titles: list[str] = Field(min_length=1, max_length=100,
                              examples=[["SELECT with JOIN in MySQL", "Android RecyclerView not showing"]])


class TagScore(BaseModel):
    tag: str
    proba: float


class Prediction(BaseModel):
    title: str
    tags: list[TagScore]


class BatchPrediction(BaseModel):
    results: list[Prediction]


def to_prediction(title: str, tags: list[tuple[str, float]]) -> Prediction:
    return Prediction(title=title, tags=[TagScore(tag=t, proba=round(p, 3)) for t, p in tags])


@app.get("/health")
def health():
    """Vérifie que l'API tourne."""
    return {"status": "ok"}


@app.get("/tags", response_model=list[str])
def tags():
    """Les 20 tags que le modèle sait reconnaître."""
    return top_tags


@app.post("/predict", response_model=Prediction)
def predict(body: TitleIn):
    """Single : un titre -> ses 3 tags les plus probables."""
    return to_prediction(body.title, predictor.predict([body.title], n=TOP_N)[0])


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(body: TitlesIn):
    """Batch : plusieurs titres en une requête (traités en un seul appel au modèle)."""
    all_tags = predictor.predict(body.titles, n=TOP_N)
    return BatchPrediction(results=[to_prediction(t, tags) for t, tags in zip(body.titles, all_tags)])
