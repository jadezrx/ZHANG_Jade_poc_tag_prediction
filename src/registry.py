"""Catalogue des modèles : chaque sous-dossier de `models/` qui contient un metadata.json.

`ModelRegistry.load()` lit tous les dossiers, valide leur metadata.json et charge leur prédicteur.
Un modèle qui ne se charge pas (metadata invalide, fichier absent, dépendance manquante comme torch)
ne bloque pas les autres : il est listé dans `errors`, et l'API le signale dans /health.

Ajouter un modèle = déposer son dossier dans models/, puis redéployer ou appeler POST /reload.
"""
from dataclasses import dataclass
from pathlib import Path

from src.metadata import METADATA_FILE, ModelMetadata, read_metadata
from src.predictors import BasePredictor, create_predictor


@dataclass(frozen=True)
class LoadedModel:
    meta: ModelMetadata
    predictor: BasePredictor


class ModelRegistry:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.models: dict[str, LoadedModel] = {}
        self.errors: dict[str, str] = {}

    def load(self) -> "ModelRegistry":
        """(Re)charge tout le dossier. Les nouveaux dictionnaires remplacent les anciens d'un coup :
        une requête en cours pendant un /reload utilise l'ancien catalogue jusqu'au bout."""
        models, errors = {}, {}
        for model_dir in model_dirs(self.models_dir):
            try:
                meta = read_metadata(model_dir)
                predictor = create_predictor(model_dir, meta)
                predictor.load()
                models[meta.name] = LoadedModel(meta, predictor)
            except Exception as exc:             # un modèle cassé ne doit pas empêcher l'API de démarrer
                errors[model_dir.name] = f"{type(exc).__name__}: {exc}"
        self.models, self.errors = models, errors
        return self

    def names(self) -> list[str]:
        return list(self.models)


def model_dirs(models_dir: Path) -> list[Path]:
    """Les dossiers de modèles, par ordre alphabétique (ceux qui ont un metadata.json)."""
    if not models_dir.is_dir():
        return []
    return sorted(d for d in models_dir.iterdir() if (d / METADATA_FILE).is_file())
