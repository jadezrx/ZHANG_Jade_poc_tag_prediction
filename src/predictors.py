"""Les prédicteurs : une interface commune (`BasePredictor`) et un prédicteur par couple (task, framework).

Le prédicteur d'un modèle est choisi par `create_predictor` à partir de son metadata.json : l'API n'a jamais
besoin de connaître un modèle en particulier. Pour un nouveau type de modèle, on écrit une seule fois une
classe décorée par `@register(task, framework)`.

Tous les prédicteurs renvoient des probabilités dans l'ordre de `metadata.labels`.
"""
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from src.metadata import ModelMetadata


class InvalidInput(ValueError):
    """Entrée conforme au schéma mais inutilisable par le modèle (image illisible...) : erreur 422."""


class UnsupportedModel(ValueError):
    """Aucun prédicteur pour ce couple (task, framework)."""


class BasePredictor(ABC):
    """Interface commune : `load()` charge le modèle, `predict()` renvoie les classes les plus probables."""

    def __init__(self, model_dir: Path, meta: ModelMetadata):
        self.model_dir = model_dir
        self.meta = meta

    @property
    def model_path(self) -> Path:
        return self.model_dir / self.meta.model_file

    @abstractmethod
    def load(self) -> None:
        """Charge le modèle en mémoire (appelé une fois, au chargement de l'API ou à /reload)."""

    @abstractmethod
    def predict_proba(self, instances: list[dict]) -> np.ndarray:
        """Matrice (n_instances, n_labels) des probabilités, colonnes dans l'ordre de `meta.labels`."""

    def predict(self, instances: list[dict], top_k: int | None = None) -> list[list[tuple[str, float]]]:
        """Pour chaque entrée, les `top_k` labels les plus probables avec leur probabilité, par ordre décroissant."""
        return top_labels(self.predict_proba(instances), self.meta.labels, top_k or self.meta.top_k)


def top_labels(probas: np.ndarray, labels: list[str], k: int) -> list[list[tuple[str, float]]]:
    """Pour chaque ligne de probabilités, les k labels les plus probables, du plus au moins probable."""
    order = np.argsort(-probas, axis=1, kind="stable")[:, :k]
    return [[(labels[i], float(row[i])) for i in idx] for row, idx in zip(probas, order)]


def text_of(instance: dict, meta: ModelMetadata) -> str:
    """Le texte d'une entrée : les champs de type text, mis bout à bout (en général il n'y en a qu'un)."""
    return " ".join(str(instance[f.name]) for f in meta.input_schema.fields
                    if f.type == "text" and instance.get(f.name) is not None)


# ---------------------------------------------------------------- registre

PREDICTORS: dict[tuple[str, str], type[BasePredictor]] = {}


def register(task: str, framework: str):
    """Décorateur : associe une classe de prédicteur à un couple (task, framework) de metadata.json."""
    def wrap(cls: type[BasePredictor]) -> type[BasePredictor]:
        PREDICTORS[(task, framework)] = cls
        return cls
    return wrap


def create_predictor(model_dir: Path, meta: ModelMetadata) -> BasePredictor:
    """Le prédicteur qui correspond à metadata.json (pas encore chargé : appeler `load()`)."""
    try:
        cls = PREDICTORS[(meta.task, meta.framework)]
    except KeyError:
        known = ", ".join(f"{t}/{f}" for t, f in PREDICTORS)
        raise UnsupportedModel(f"aucun prédicteur pour {meta.task}/{meta.framework} (connus : {known})") from None
    return cls(model_dir, meta)


# ---------------------------------------------------------------- scikit-learn

@register("text_classification", "sklearn")
@register("tabular", "sklearn")
class SklearnPredictor(BasePredictor):
    """Un estimateur scikit-learn sauvegardé avec joblib (en général un Pipeline avec son preprocessing).

    Texte : le modèle reçoit une liste de chaînes. Tabulaire : un DataFrame avec les colonnes de `input_schema`.
    Les classes du modèle sont soit les indices des labels (0..n-1), soit les labels eux-mêmes.
    """

    def load(self) -> None:
        import joblib
        self.model = joblib.load(self.model_path)
        classes = list(self.model.classes_)
        labels = self.meta.labels
        if all(isinstance(c, (int, np.integer)) for c in classes):
            names = [labels[int(c)] for c in classes]
        else:
            names = [str(c) for c in classes]
        missing = set(labels) - set(names)
        if missing or len(names) != len(labels):
            raise ValueError(f"les classes du modèle ne correspondent pas aux labels de metadata.json "
                             f"(absents du modèle : {sorted(missing)})")
        self._columns = [names.index(label) for label in labels]    # colonne du modèle pour chaque label

    def _inputs(self, instances: list[dict]):
        if self.meta.task == "text_classification":
            return [text_of(i, self.meta) for i in instances]
        import pandas as pd
        return pd.DataFrame(instances, columns=[f.name for f in self.meta.input_schema.fields])

    def predict_proba(self, instances: list[dict]) -> np.ndarray:
        return np.asarray(self.model.predict_proba(self._inputs(instances)))[:, self._columns]


# ---------------------------------------------------------------- transformers (torch, en local seulement)

@register("text_classification", "transformers")
class TransformersPredictor(BasePredictor):
    """Un modèle Hugging Face enregistré avec save_pretrained (dossier du modèle = dossier du tokenizer).

    Demande torch et transformers : l'image Docker de l'API ne les a pas, ce modèle y est donc signalé
    comme indisponible. `preprocessing.max_length` : nombre de tokens gardés (comme à l'entraînement).
    """

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).eval()
        if self.model.config.num_labels != len(self.meta.labels):
            raise ValueError(f"le modèle a {self.model.config.num_labels} classes, "
                             f"metadata.json en déclare {len(self.meta.labels)}")
        self.max_length = int(self.meta.preprocessing.get("max_length", 128))

    def predict_proba(self, instances: list[dict], batch_size: int = 32) -> np.ndarray:
        torch = self._torch
        texts = [text_of(i, self.meta) for i in instances]
        out = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                enc = self.tokenizer(texts[start:start + batch_size], truncation=True, padding=True,
                                     max_length=self.max_length, return_tensors="pt")
                out.append(torch.softmax(self.model(**enc).logits, dim=-1))
        return torch.cat(out).numpy()
