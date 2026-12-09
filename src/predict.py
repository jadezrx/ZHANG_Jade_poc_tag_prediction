"""Prédiction avec les modèles livrés : TagPredictor (ML, scikit-learn) et BertPredictor (BERT, torch).

Les deux ont la même interface : un attribut `tags` et une méthode `predict(titles, n)`.
TagPredictor est utilisé par l'API et l'app ; BertPredictor seulement en local (il faut torch et transformers).
"""
import json
from pathlib import Path

import joblib
import numpy as np

from src.config import MAX_LEN, ML_MODEL_FILE, MODELS_DIR, TOP_TAGS_FILE


def _top_n(all_probas: np.ndarray, tags: list[str], n: int) -> list[list[tuple[str, float]]]:
    """Pour chaque ligne de probabilités, les n tags les plus probables, du plus au moins probable."""
    results = []
    for probas in all_probas:
        best = np.argsort(probas)[::-1][:n]
        results.append([(tags[i], float(probas[i])) for i in best])
    return results


class TagPredictor:
    """Charge un modèle ML (pipeline scikit-learn) et la liste des tags une seule fois."""

    def __init__(self, models_dir: Path = MODELS_DIR, model_path: Path | None = None):
        self.model = joblib.load(model_path or models_dir / ML_MODEL_FILE)
        self.tags: list[str] = json.loads((models_dir / TOP_TAGS_FILE).read_text())

    def predict(self, titles: list[str], n: int = 3) -> list[list[tuple[str, float]]]:
        """Pour chaque titre, les n tags les plus probables avec leur probabilité, du plus au moins probable."""
        return _top_n(self.model.predict_proba(titles), self.tags, n)


class BertPredictor:
    """Charge un BERT fine-tuné (dossier save_pretrained) et son tokenizer. Tourne sur CPU."""

    def __init__(self, model_dir: Path, models_dir: Path = MODELS_DIR, max_length: int = MAX_LEN):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.tags: list[str] = json.loads((models_dir / TOP_TAGS_FILE).read_text())
        self.max_length = max_length

    def predict(self, titles: list[str], n: int = 3, max_length: int | None = None,
                batch_size: int = 32) -> list[list[tuple[str, float]]]:
        """Comme TagPredictor.predict ; max_length = nombre de tokens gardés par titre (MAX_LEN, comme à l'entraînement)."""
        torch = self._torch
        out = []
        with torch.no_grad():
            for i in range(0, len(titles), batch_size):
                enc = self.tokenizer(titles[i:i + batch_size], truncation=True, padding=True,
                                     max_length=max_length or self.max_length, return_tensors="pt")
                out.append(torch.softmax(self.model(**enc).logits, dim=-1))
        return _top_n(torch.cat(out).numpy(), self.tags, n)
