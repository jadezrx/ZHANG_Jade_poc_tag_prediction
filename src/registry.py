"""Catalogue des modèles disponibles : le modèle ML en service et le modèle BERT du notebook.

Le modèle ML est réentraîné par le pipeline (src/pipeline.py) : sa version, sa date, ses données et ses scores
sont lus dans models/metadata.json. Les scores de BERT viennent de test_results.csv (notebook).

Le modèle BERT n'est proposé que si torch et transformers sont installés (en local) :
ils ne sont ni dans l'image Docker de l'API ni dans app/requirements.txt.
"""
import csv
import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path

from src.config import BERT_MODEL_DIR, MAX_LEN, METADATA_FILE, ML_MODEL_FILE, MODELS_DIR

RESULTS_FILE = "test_results.csv"
BERT_DETAILS = {"version": 1, "trained_at": None, "n_train": 2289, "n_test": 491}   # notebook, données d'origine


@dataclass(frozen=True)
class ModelInfo:
    key: str
    name: str
    family: str                 # "ml" ou "bert"
    path: Path
    description: str = ""
    metrics: dict = field(default_factory=dict, compare=False, hash=False)
    details: dict = field(default_factory=dict, compare=False, hash=False)   # version, trained_at, n_train, n_test


def bert_available() -> bool:
    """BERT a besoin de torch et transformers : absents de l'image Docker et de Streamlit Cloud."""
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))


def _delivered_metrics(models_dir: Path) -> dict[str, dict]:
    """Métriques des deux modèles, lues dans test_results.csv (lignes « ML (...) » et « DL (...) »)."""
    path = models_dir / RESULTS_FILE
    if not path.exists():
        return {}
    out = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row.pop("")
            out["ml" if name.startswith("ML") else "bert"] = {k: float(v) for k, v in row.items()}
    return out


def ml_metadata(models_dir: Path = MODELS_DIR) -> dict:
    """Le contenu de models/metadata.json (vide s'il n'existe pas)."""
    path = models_dir / METADATA_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def available_models(models_dir: Path = MODELS_DIR, with_bert: bool | None = None) -> list[ModelInfo]:
    """Les modèles utilisables, le modèle ML en premier. BERT est omis si torch manque ou s'il n'est pas là."""
    if with_bert is None:
        with_bert = bert_available()
    metrics = _delivered_metrics(models_dir)
    models = []
    if (models_dir / ML_MODEL_FILE).exists():
        meta = ml_metadata(models_dir)
        details = {k: meta.get(k) for k in ("version", "trained_at", "n_train", "n_test")}
        description = ("Réentraîné par le pipeline à chaque arrivée de données ; C choisi en validation."
                       if meta else "Modèle ML du notebook (C choisi en validation).")
        models.append(ModelInfo("ml", "ML · TF-IDF mots + caractères, régression logistique", "ml",
                                models_dir / ML_MODEL_FILE, description,
                                meta.get("metrics") or metrics.get("ml", {}), details))
    if with_bert and (models_dir / BERT_MODEL_DIR / "config.json").exists():
        models.append(ModelInfo("bert", "BERT · bert-base-uncased", "bert", models_dir / BERT_MODEL_DIR,
                                f"Modèle deep learning du notebook : fine-tuning complet, {MAX_LEN} tokens.",
                                metrics.get("bert", {}), dict(BERT_DETAILS)))
    return models


def describe(info: ModelInfo) -> dict:
    """Ce qu'on montre d'un modèle (route /models de l'API, barre latérale de l'app) : tout sauf son chemin."""
    details = {k: info.details.get(k) for k in ("version", "trained_at", "n_train", "n_test")}
    return {"key": info.key, "name": info.name, "family": info.family,
            "description": info.description, "metrics": info.metrics, **details}


def load_predictor(info: ModelInfo, models_dir: Path = MODELS_DIR):
    """TagPredictor ou BertPredictor selon la famille : les deux ont `tags` et `predict(titles, n)`."""
    if info.family == "ml":
        from src.predict import TagPredictor
        return TagPredictor(models_dir, model_path=info.path)
    from src.predict import BertPredictor
    return BertPredictor(info.path, models_dir)
