"""Prédiction avec le modèle ML livré : utilisé par l'API (et plus tard par l'app Streamlit)."""
import json
from pathlib import Path

import joblib
import numpy as np

from src.config import ML_MODEL_FILE, MODELS_DIR, TOP_TAGS_FILE


class TagPredictor:
    """Charge le modèle ML et la liste des tags une seule fois, puis prédit les tags les plus probables."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.model = joblib.load(models_dir / ML_MODEL_FILE)
        self.tags: list[str] = json.loads((models_dir / TOP_TAGS_FILE).read_text())

    def predict(self, titles: list[str], n: int = 3) -> list[list[tuple[str, float]]]:
        """Pour chaque titre, les n tags les plus probables avec leur probabilité, du plus au moins probable."""
        all_probas = self.model.predict_proba(titles)
        results = []
        for probas in all_probas:
            best = np.argsort(probas)[::-1][:n]
            results.append([(self.tags[i], float(probas[i])) for i in best])
        return results
