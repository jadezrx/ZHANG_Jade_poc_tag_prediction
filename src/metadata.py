"""Le format de `models/<nom>/metadata.json` : ce qui décrit un modèle, pour l'API et donc pour le Streamlit.

Chaque modèle a son dossier :
    models/<nom>/
        model.(joblib|onnx|...)     # le fichier du modèle (nom donné par `model_file`)
        metadata.json               # validé par `ModelMetadata`

`input_schema` décrit les champs attendus en entrée. Il sert à trois choses :
- l'API valide chaque requête avec (`instance_model`), donc une entrée invalide donne une erreur 422 ;
- le Streamlit génère son formulaire à partir de lui ;
- les tests construisent une entrée valide pour chaque modèle trouvé.
"""
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

METADATA_FILE = "metadata.json"

Task = Literal["text_classification", "tabular", "image_classification"]
FieldType = Literal["text", "number", "integer", "category", "boolean", "image"]

# Une image est envoyée en base64 dans le JSON : environ 4/3 de sa taille. Limite : ~5 Mo d'image.
MAX_IMAGE_B64 = 7_000_000


class InputField(BaseModel):
    """Un champ d'entrée du modèle."""
    name: str
    type: FieldType
    label: str | None = None                # texte affiché au-dessus du champ (sinon : `name`)
    description: str | None = None          # aide affichée sous le champ
    required: bool = True
    min_length: int | None = None           # text
    max_length: int | None = None           # text
    minimum: float | None = None            # number, integer
    maximum: float | None = None            # number, integer
    choices: list[str] | None = None        # category : les valeurs possibles
    default: Any = None
    examples: list[Any] = []                # exemples cliquables dans le Streamlit

    @model_validator(mode="after")
    def _choices_for_category(self):
        if self.type == "category" and not self.choices:
            raise ValueError(f"le champ « {self.name} » est de type category mais n'a pas de `choices`")
        return self


class InputSchema(BaseModel):
    fields: list[InputField] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_names(self):
        names = [f.name for f in self.fields]
        if len(names) != len(set(names)):
            raise ValueError(f"noms de champs en double dans input_schema : {names}")
        return self


class TrainedOn(BaseModel):
    """Les données d'entraînement : nom du dataset, fichiers, date et tailles des jeux."""
    dataset: str
    files: list[str] = []
    date: str | None = None                 # date de l'entraînement (ISO 8601)
    n_train: int | None = None
    n_val: int | None = None
    n_test: int | None = None


class ModelMetadata(BaseModel):
    """Le contenu de metadata.json. Les clés inconnues sont refusées (faute de frappe = erreur visible)."""
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")     # identifiant dans les URL : /models/{name}
    display_name: str | None = None
    description: str = ""
    version: int = Field(ge=1)
    task: Task
    framework: str                          # sklearn, onnx, transformers... : choisit le prédicteur
    model_file: str                         # chemin du fichier du modèle, relatif au dossier du modèle
    input_schema: InputSchema
    labels: list[str] = Field(min_length=2)
    top_k: int = Field(3, ge=1)             # nombre de classes renvoyées, de la plus à la moins probable
    preprocessing: dict[str, Any] = {}      # paramètres propres au prédicteur (max_length, taille d'image...)
    metrics: dict[str, float] = {}          # scores sur le jeu de test : f1_macro, accuracy...
    trained_on: TrainedOn
    extra: dict[str, Any] = {}              # informations libres (hyperparamètres...)

    @model_validator(mode="after")
    def _check(self):
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("labels en double")
        self.top_k = min(self.top_k, len(self.labels))
        return self


def read_metadata(model_dir: Path) -> ModelMetadata:
    """Lit et valide `model_dir/metadata.json`. Le nom du modèle doit être celui du dossier."""
    meta = ModelMetadata.model_validate_json((model_dir / METADATA_FILE).read_text(encoding="utf-8"))
    if meta.name != model_dir.name:
        raise ValueError(f"`name` vaut « {meta.name} » mais le dossier s'appelle « {model_dir.name} »")
    return meta


def write_metadata(model_dir: Path, meta: ModelMetadata) -> None:
    text = json.dumps(meta.model_dump(mode="json"), indent=2, ensure_ascii=False)
    (model_dir / METADATA_FILE).write_text(text + "\n", encoding="utf-8")


# ---------------------------------------------------------------- validation des entrées

def _annotation(f: InputField) -> tuple[Any, Any]:
    """Le type Pydantic d'un champ et ses contraintes, à partir de sa description."""
    if f.type == "text":
        kind = str
        constraints = {"min_length": f.min_length, "max_length": f.max_length}
    elif f.type == "image":                 # base64
        kind = str
        constraints = {"min_length": 1, "max_length": MAX_IMAGE_B64}
    elif f.type in ("number", "integer"):
        kind = float if f.type == "number" else int
        constraints = {"ge": f.minimum, "le": f.maximum}
    elif f.type == "boolean":
        kind, constraints = bool, {}
    else:                                   # category
        kind, constraints = Literal[tuple(f.choices)], {}
    constraints = {k: v for k, v in constraints.items() if v is not None}
    if f.required:
        return kind, Field(..., **constraints)
    return kind | None, Field(f.default, **constraints)


def instance_model(schema: InputSchema, model_name: str = "Instance") -> type[BaseModel]:
    """Un modèle Pydantic qui valide une entrée (un dict champ -> valeur) selon `input_schema`.

    Les champs inconnus sont refusés, les espaces autour des textes sont retirés (" " est donc un texte vide),
    et les entiers sont acceptés pour un champ `number`.
    """
    fields = {f.name: _annotation(f) for f in schema.fields}
    config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    return create_model(model_name, __config__=config, **fields)
