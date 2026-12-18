"""API de prédiction générique : sert tous les modèles trouvés dans MODELS_DIR, décrits par leur metadata.json.

L'API ne connaît aucun modèle en particulier : noms, labels, champs d'entrée et métriques viennent des
metadata.json. C'est la seule source de vérité pour le Streamlit.

Variables d'environnement :
    MODELS_DIR      dossier des modèles (défaut : models/ à la racine du projet)
    DEFAULT_MODEL   modèle par défaut (défaut : le premier par ordre alphabétique)
    APP_ENV         dev | preprod | prod, renvoyé par /health (défaut : dev)
    RELOAD_TOKEN    jeton de POST /reload ; sans lui, /reload est désactivé

Lancer depuis la racine du projet :
    uvicorn api.main:app --reload
puis ouvrir http://127.0.0.1:8000/docs
"""
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, ValidationError, model_validator

from src.config import MODELS_DIR
from src.metadata import ModelMetadata, TrainedOn, instance_model
from src.predictors import InvalidInput
from src.registry import ModelRegistry

MAX_INSTANCES = 100     # entrées par requête de prédiction


@dataclass(frozen=True)
class Settings:
    models_dir: Path = MODELS_DIR
    default_model: str | None = None
    app_env: str = "dev"
    reload_token: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(models_dir=Path(os.environ.get("MODELS_DIR") or MODELS_DIR),
                   default_model=os.environ.get("DEFAULT_MODEL") or None,
                   app_env=os.environ.get("APP_ENV") or "dev",
                   reload_token=os.environ.get("RELOAD_TOKEN") or None)


# ---------------------------------------------------------------- schémas des réponses

class ModelSummary(BaseModel):
    """Ce que /models dit de chaque modèle. Le détail (input_schema, labels...) est dans /models/{name}."""
    name: str
    display_name: str | None
    description: str
    version: int
    task: str
    framework: str
    metrics: dict[str, float]
    trained_on: TrainedOn
    is_default: bool


class Health(BaseModel):
    status: str = Field(description="ok si au moins un modèle est chargé, sinon degraded")
    env: str = Field(description="environnement : dev, preprod ou prod (variable APP_ENV)")
    default_model: str | None
    models: list[str] = Field(description="modèles chargés")
    errors: dict[str, str] = Field(description="modèles trouvés mais pas chargés, avec la raison")
    commit: str | None = Field(description="commit déployé (fourni par Render)")
    memory_mb: float | None = Field(description="mémoire utilisée par l'API (RSS), si mesurable")
    max_instances: int = Field(description="nombre maximal d'entrées par requête de prédiction")


class PredictRequest(BaseModel):
    """Une entrée (`inputs`) ou plusieurs (`instances`). Les champs attendus sont dans /models/{name}."""
    inputs: dict[str, Any] | None = Field(None, examples=[{"title": "How to parse JSON in Python?"}])
    instances: list[dict[str, Any]] | None = Field(None, min_length=1, max_length=MAX_INSTANCES)

    @model_validator(mode="after")
    def _one_of(self):
        if (self.inputs is None) == (self.instances is None):
            raise ValueError("donner soit `inputs` (une entrée), soit `instances` (une liste d'entrées)")
        return self


class LabelScore(BaseModel):
    label: str
    proba: float


class Prediction(BaseModel):
    label: str = Field(description="la classe la plus probable")
    proba: float
    top: list[LabelScore] = Field(description="les top_k classes les plus probables, par ordre décroissant")


class PredictResponse(BaseModel):
    model: str
    version: int
    predictions: list[Prediction]


class ReloadResponse(BaseModel):
    models: list[str]
    errors: dict[str, str]


# ---------------------------------------------------------------- application

def memory_mb() -> float | None:
    """Mémoire résidente du processus en Mo (Linux : /proc ; ailleurs : None)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    registry = ModelRegistry(settings.models_dir).load()
    validators: dict[str, type[BaseModel]] = {}

    app = FastAPI(
        title="API de prédiction",
        description="Sert les modèles du dossier `models/`, chacun décrit par son `metadata.json`. "
                    "Commencer par `GET /models`, puis `GET /models/{name}` pour les champs attendus.",
    )
    app.state.settings, app.state.registry = settings, registry

    def default_model() -> str | None:
        if settings.default_model in registry.models:
            return settings.default_model
        return next(iter(registry.models), None)

    def get_model(name: str):
        if name not in registry.models:
            detail = f"Modèle inconnu : {name}. Modèles disponibles : {', '.join(registry.models) or 'aucun'}"
            raise HTTPException(404, detail)
        return registry.models[name]

    def validator_for(meta: ModelMetadata) -> type[BaseModel]:
        key = f"{meta.name}@{meta.version}"
        if key not in validators:
            validators[key] = instance_model(meta.input_schema, model_name=meta.name)
        return validators[key]

    @app.get("/health", response_model=Health)
    def health():
        """État de l'API : environnement, modèles chargés, modèles en erreur, mémoire."""
        return Health(status="ok" if registry.models else "degraded", env=settings.app_env,
                      default_model=default_model(), models=registry.names(), errors=registry.errors,
                      commit=os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_COMMIT"),
                      memory_mb=memory_mb(), max_instances=MAX_INSTANCES)

    @app.get("/models", response_model=list[ModelSummary])
    def list_models():
        """Les modèles chargés, le modèle par défaut en premier."""
        default = default_model()
        names = sorted(registry.models, key=lambda n: (n != default, n))
        return [ModelSummary(**registry.models[n].meta.model_dump(), is_default=n == default) for n in names]

    @app.get("/models/{name}", response_model=ModelMetadata)
    def model_details(name: str):
        """Toutes les métadonnées d'un modèle : champs d'entrée, labels, métriques, données d'entraînement."""
        return get_model(name).meta

    @app.post("/models/{name}/predict", response_model=PredictResponse)
    def predict(name: str, body: PredictRequest):
        """Prédiction pour une entrée (`inputs`) ou plusieurs (`instances`, jusqu'à 100)."""
        model = get_model(name)
        raw = [body.inputs] if body.inputs is not None else body.instances
        validator = validator_for(model.meta)
        instances, errors = [], []
        for i, item in enumerate(raw):
            try:
                instances.append(validator.model_validate(item).model_dump())
            except ValidationError as exc:
                loc = ("body", "inputs") if body.inputs is not None else ("body", "instances", i)
                errors += [{**e, "loc": (*loc, *e["loc"])} for e in exc.errors(include_url=False)]
        if errors:
            raise RequestValidationError(errors)
        try:
            results = model.predictor.predict(instances)
        except InvalidInput as exc:
            raise HTTPException(422, str(exc)) from exc
        return PredictResponse(model=name, version=model.meta.version, predictions=[
            Prediction(label=top[0][0], proba=round(top[0][1], 4),
                       top=[LabelScore(label=label, proba=round(p, 4)) for label, p in top])
            for top in results])

    bearer = HTTPBearer(auto_error=False, description="la valeur de RELOAD_TOKEN")

    @app.post("/reload", response_model=ReloadResponse)
    def reload(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        """Relit le dossier des modèles sans redémarrer. En-tête : `Authorization: Bearer <RELOAD_TOKEN>`."""
        if not settings.reload_token:
            raise HTTPException(503, "Rechargement désactivé : la variable RELOAD_TOKEN n'est pas définie.")
        if credentials is None or not secrets.compare_digest(credentials.credentials, settings.reload_token):
            raise HTTPException(401, "Jeton invalide.", headers={"WWW-Authenticate": "Bearer"})
        registry.load()
        validators.clear()
        return ReloadResponse(models=registry.names(), errors=registry.errors)

    return app


app = create_app()
