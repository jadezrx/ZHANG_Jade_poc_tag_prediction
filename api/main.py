"""API de prédiction du tag principal d'un post Stack Overflow à partir de son titre.

Lancer depuis la racine du projet :
    uvicorn api.main:app --reload
puis ouvrir http://127.0.0.1:8000/docs
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.registry import available_models, describe, load_predictor

TOP_N = 3
DEFAULT_MODEL = "ml"      # le modèle ML livré (TF-IDF + régression logistique)

app = FastAPI(
    title="Stack Overflow tag prediction",
    description="Prédit les 3 tags principaux les plus probables d'un post à partir de son titre. "
                "Par défaut le modèle ML (TF-IDF + régression logistique) ; le modèle BERT se choisit avec le champ "
                "`model` (route /models), seulement si torch est installé (en local).",
)

# Le catalogue est lu au démarrage ; le modèle par défaut est chargé tout de suite, les autres au premier appel
models = {m.key: m for m in available_models()}
predictors = {DEFAULT_MODEL: load_predictor(models[DEFAULT_MODEL])}
top_tags = predictors[DEFAULT_MODEL].tags


def get_predictor(key: str):
    if key not in models:
        raise HTTPException(404, f"Modèle inconnu : {key}. Modèles disponibles : {', '.join(models)}")
    if key not in predictors:
        predictors[key] = load_predictor(models[key])
    return predictors[key]


class TitleIn(BaseModel):
    title: str = Field(min_length=1, max_length=300, examples=["How to parse JSON in Python?"])
    model: str = Field(DEFAULT_MODEL, description="clé du modèle (voir /models)")


class TitlesIn(BaseModel):
    titles: list[str] = Field(min_length=1, max_length=100,
                              examples=[["SELECT with JOIN in MySQL", "Android RecyclerView not showing"]])
    model: str = Field(DEFAULT_MODEL, description="clé du modèle (voir /models)")


class TagScore(BaseModel):
    tag: str
    proba: float


class Prediction(BaseModel):
    title: str
    tags: list[TagScore]


class BatchPrediction(BaseModel):
    results: list[Prediction]


class ModelOut(BaseModel):
    key: str
    name: str
    family: str
    description: str
    metrics: dict[str, float]
    version: int | None = Field(None, description="version du modèle (incrémentée à chaque promotion)")
    trained_at: str | None = Field(None, description="date de l'entraînement (UTC, ISO 8601)")
    n_train: int | None = Field(None, description="nombre de posts d'entraînement")
    n_test: int | None = Field(None, description="nombre de posts du jeu de test des métriques")


def to_prediction(title: str, tags: list[tuple[str, float]]) -> Prediction:
    return Prediction(title=title, tags=[TagScore(tag=t, proba=round(p, 3)) for t, p in tags])


@app.get("/health")
def health():
    """Vérifie que l'API tourne, et donne la version du modèle par défaut (celui en service)."""
    return {"status": "ok", "model_version": models[DEFAULT_MODEL].details.get("version")}


@app.get("/tags", response_model=list[str])
def tags():
    """Les 20 tags que le modèle sait reconnaître."""
    return top_tags


@app.get("/models", response_model=list[ModelOut])
def list_models():
    """Les modèles disponibles, le modèle par défaut en premier, avec leurs scores sur le jeu de test."""
    return [describe(m) for m in models.values()]


@app.post("/predict", response_model=Prediction)
def predict(body: TitleIn):
    """Single : un titre -> ses 3 tags les plus probables."""
    return to_prediction(body.title, get_predictor(body.model).predict([body.title], n=TOP_N)[0])


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(body: TitlesIn):
    """Batch : plusieurs titres en une requête (traités en un seul appel au modèle)."""
    all_tags = get_predictor(body.model).predict(body.titles, n=TOP_N)
    return BatchPrediction(results=[to_prediction(t, tags) for t, tags in zip(body.titles, all_tags)])
