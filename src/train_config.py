"""Le format des configs d'entraînement (`configs/*.yaml`) : un nouveau dataset = une nouvelle config, pas de code.

Exemple (texte) :

    name: tags_tfidf                    # dossier models/<name>
    display_name: Tag Stack Overflow
    description: ...
    task: text_classification           # | tabular
    framework: sklearn
    dataset_name: stackoverflow_posts
    dataset: [data/stackoverflow_posts.csv, "data/added/*.csv"]   # CSV par défaut de train.py (motifs acceptés)
    target: primary_tag                 # colonne à prédire
    inputs:                             # colonnes d'entrée -> input_schema du metadata.json
      - {name: title, type: text, label: "Titre de la question", max_length: 300}
    preprocessing: {stackoverflow: true, top_k_classes: 20}
    model:
      base: tfidf_logreg                # | logreg | hist_gradient_boosting (tabulaire)
      params: {C_grid: [1, 3, 10, 30]}  # `<param>_grid` : valeurs essayées, la meilleure en validation est gardée
    split: {test_size: 0.15, val_size: 0.15, seed: 42}
    quality_gate: {metric: f1_macro, min_value: 0.50, tolerance: 0.01}

Modèle de type BERT (texte) : `model.base: minilm` (ou distilbert) et `framework: onnx`. Le modèle pré-entraîné
est fine-tuné (torch, à l'entraînement seulement), exporté en ONNX et quantifié en int8 ; `model.params` suit
`TransformerParams` (epochs, lr, max_length...), sans grille. Voir configs/stackoverflow_minilm.yaml.

Les champs d'entrée reprennent le format de `input_schema` (src/metadata.py). Pour un dataset tabulaire, ce qui
manque est déduit des données à l'entraînement : le type, `minimum` / `maximum`, `choices` et `default`.

`dataset` (facultatif) : les CSV d'entraînement, relatifs à la racine du dépôt, motifs `*` acceptés. train.py
les prend quand `--dataset` est absent, et le workflow Retrain réentraîne la config quand l'un d'eux change.
"""
import glob
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from src.metadata import FieldType, InputField, Task

# Les bases de modèle connues et la tâche de chacune (implémentées dans src/trainer.py)
MODEL_BASES: dict[str, Task] = {
    "tfidf_logreg": "text_classification",      # TF-IDF mots + caractères, régression logistique
    "logreg": "tabular",                        # one-hot + standardisation, régression logistique
    "hist_gradient_boosting": "tabular",        # one-hot, gradient boosting sur histogrammes
    "minilm": "text_classification",            # MiniLM-L6 fine-tuné, servi en ONNX int8 (22 M paramètres)
    "distilbert": "text_classification",        # DistilBERT fine-tuné, servi en ONNX int8 (66 M paramètres)
}
# Les bases de type BERT : modèle pré-entraîné Hugging Face de chacune (`model.params.pretrained` pour en changer)
TRANSFORMER_BASES: dict[str, str] = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "distilbert": "distilbert-base-uncased",
}
# Les métriques sur lesquelles une porte qualité peut porter (plus haut = meilleur)
GATE_METRICS = ("f1_macro", "accuracy", "top3_accuracy")


class ConfigError(ValueError):
    """Config illisible ou incohérente : le message dit quoi corriger."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")   # une faute de frappe dans le YAML est une erreur, pas un oubli


class InputConfig(InputField):
    """Un champ d'entrée : comme dans input_schema, mais `type` et `choices` peuvent venir des données."""
    model_config = ConfigDict(extra="forbid")
    type: FieldType | None = None

    def _choices_for_category(self):            # remplace la vérification d'InputField : choices déduits des données
        return self


class Preprocessing(_Strict):
    stackoverflow: bool = False                 # CSV Stack Overflow (une ligne par couple post/tag) -> tag principal
    top_k_classes: int | None = Field(None, ge=2)   # ne garder que les k classes les plus fréquentes


class ModelConfig(_Strict):
    base: str
    params: dict[str, Any] = {}


class TransformerParams(_Strict):
    """`model.params` d'une base de type BERT (minilm, distilbert)."""
    pretrained: str | None = None               # défaut : TRANSFORMER_BASES[base]
    max_length: int = Field(32, ge=8, le=512)   # tokens gardés par titre (32 couvre presque tous les titres)
    epochs: int = Field(5, ge=1)
    lr: float = Field(1e-4, gt=0)
    batch_size: int = Field(32, ge=1)
    patience: int = Field(2, ge=1)              # arrêt précoce : epochs sans amélioration en validation
    threads: int = Field(4, ge=1)               # threads torch à l'entraînement (au-delà de 4, plus lent sur CPU)
    quantize: bool = True                       # int8 dynamique, gardé s'il perd moins de 1 pt de F1 macro


class SplitConfig(_Strict):
    test_size: float = Field(0.15, gt=0, lt=0.5)
    val_size: float = Field(0.15, gt=0, lt=0.5)
    seed: int = 42


class QualityGate(_Strict):
    """La porte qualité d'un candidat : un seuil absolu, et la perte tolérée face au modèle en production."""
    metric: str = "f1_macro"
    min_value: float = Field(0.0, ge=0, le=1)
    tolerance: float = Field(0.0, ge=0, le=1)

    @model_validator(mode="after")
    def _known_metric(self):
        if self.metric not in GATE_METRICS:
            raise ValueError(f"metric « {self.metric} » inconnue (possibles : {', '.join(GATE_METRICS)})")
        return self


class TrainConfig(_Strict):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    display_name: str | None = None
    description: str = ""
    task: Task
    framework: Literal["sklearn", "onnx"] = "sklearn"
    dataset_name: str | None = None             # sinon : nom du premier fichier CSV
    dataset: list[str] = []                     # CSV par défaut (racine du dépôt, motifs `*`), voir dataset_files
    target: str
    inputs: list[InputConfig] = Field(min_length=1)
    top_k: int = Field(3, ge=1)
    preprocessing: Preprocessing = Preprocessing()
    model: ModelConfig
    split: SplitConfig = SplitConfig()
    quality_gate: QualityGate = QualityGate()

    @field_validator("dataset", mode="before")
    @classmethod
    def _one_or_more(cls, value):               # `dataset: data/x.csv` vaut `dataset: [data/x.csv]`
        return [value] if isinstance(value, str) else value

    @model_validator(mode="after")
    def _coherent(self):
        names = [f.name for f in self.inputs]
        if len(names) != len(set(names)):
            raise ValueError(f"noms en double dans inputs : {names}")
        if self.target in names:
            raise ValueError(f"la cible « {self.target} » est aussi dans inputs")
        if self.model.base not in MODEL_BASES:
            raise ValueError(f"model.base « {self.model.base} » inconnu (possibles : {', '.join(MODEL_BASES)})")
        if MODEL_BASES[self.model.base] != self.task:
            raise ValueError(f"model.base « {self.model.base} » sert à la tâche {MODEL_BASES[self.model.base]}, "
                             f"pas à {self.task}")
        expected = "onnx" if self.model.base in TRANSFORMER_BASES else "sklearn"
        if self.framework != expected:
            raise ValueError(f"model.base « {self.model.base} » donne un modèle framework {expected}, "
                             f"pas {self.framework}")
        if self.model.base in TRANSFORMER_BASES:
            TransformerParams.model_validate(self.model.params)    # erreur lisible si un paramètre est faux
        types = {f.type for f in self.inputs}
        if self.task == "text_classification" and types - {"text", None}:
            raise ValueError("une classification de texte n'accepte que des champs de type text")
        if self.task == "tabular" and types & {"text", "image"}:
            raise ValueError("un modèle tabulaire n'accepte pas de champ text ou image")
        if self.preprocessing.stackoverflow and (names != ["title"] or self.target != "primary_tag"):
            raise ValueError("preprocessing.stackoverflow produit les colonnes title et primary_tag : "
                             "inputs doit être [title] et target primary_tag")
        if self.split.test_size + self.split.val_size >= 0.8:
            raise ValueError("split : test_size + val_size doit rester sous 0.8")
        return self


def load_config(path: Path) -> TrainConfig:
    """Lit et valide une config YAML ; toute erreur devient une `ConfigError` lisible."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"config introuvable : {path}") from None
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} n'est pas un YAML valide : {e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} doit contenir un dictionnaire (name, task, target, inputs...)")
    try:
        return TrainConfig.model_validate(raw)
    except ValidationError as e:
        lines = [f"- {'.'.join(str(p) for p in err['loc']) or '(racine)'} : {err['msg']}" for err in e.errors()]
        raise ConfigError(f"config {path} invalide :\n" + "\n".join(lines)) from None


def dataset_files(cfg: TrainConfig, root: Path) -> list[Path]:
    """Les CSV de `cfg.dataset`, dans l'ordre de la config (le premier = données d'origine), motifs développés.

    Un motif sans correspondance ne donne rien (ex. : data/added/*.csv avant le premier ajout) ; un chemin sans
    `*` est gardé même s'il n'existe pas, pour que l'entraînement dise quel fichier manque.
    """
    files: list[Path] = []
    for pattern in cfg.dataset:
        matches = sorted(Path(m) for m in glob.glob(str(root / pattern))) if "*" in pattern else [root / pattern]
        files += [m for m in matches if m not in files]
    return files
