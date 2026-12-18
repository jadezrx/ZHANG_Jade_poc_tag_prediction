"""Entraînement générique piloté par une config YAML : un CSV + une config -> un dossier de modèle prêt à servir.

Depuis la racine du projet :
    python train.py --dataset data/stackoverflow_posts.csv --config configs/stackoverflow_tfidf.yaml
    python train.py --dataset data/examples/churn.csv --config configs/example_tabular.yaml
    python train.py --dataset data/stackoverflow_posts.csv data/added/*.csv --config configs/stackoverflow_minilm.yaml
    python train.py --config configs/example_tabular.yaml     # CSV pris dans le champ dataset de la config

Étapes :
1. lecture du ou des CSV, vérification des colonnes (`target` + `inputs`), lignes incomplètes écartées ;
2. préparation : tag principal Stack Overflow si `preprocessing.stackoverflow`, k classes les plus fréquentes ;
3. découpe stratifiée train / val / test ; les valeurs `<param>_grid` sont essayées, la meilleure en validation
   (selon la métrique de la porte qualité) est gardée. Base de type BERT (minilm, distilbert) : fine-tuning
   avec torch (`src.train.train_bert`), checkpoints dans build/checkpoints/<name>/ (reprise après coupure) ;
4. écriture de `<output>/model.joblib` (ou `model.onnx` + `tokenizer.json`, voir src/onnx_export.py) et
   `metadata.json` (input_schema complété depuis les données, labels, métriques sur le test, données
   d'entraînement), et du jeu de test `<output>/test.csv` pour evaluate.py.

Stack Overflow avec plusieurs fichiers (le premier = données d'origine) : comme dans le pipeline (src/pipeline.py),
les classes sont les k tags les plus fréquents des données d'origine, et les posts ajoutés sont répartis par
`hash_split`. Tous les modèles Stack Overflow ont donc les mêmes labels et le même jeu de test que tags_tfidf.

Par défaut, le modèle est écrit dans build/candidates/<name>/ : la production (models/<name>/) n'est remplacée
que par `python evaluate.py --promote`, si le candidat franchit la porte qualité. Sa version est celle de la
production + 1.

Code de sortie : 0 si le candidat est écrit, 2 si la config ou les données sont invalides.
"""
import argparse
import itertools
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.api import types as ptypes
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.data import hash_split, load_all, load_raw, validate
from src.evaluation import TARGET_COLUMN, TEST_FILE, classification_metrics, score_predictor
from src.metadata import InputField, InputSchema, ModelMetadata, TrainedOn, read_metadata, write_metadata
from src.predictors import create_predictor, softmax
from src.train import make_ml_pipeline, slim
from src.train_config import (
    TRANSFORMER_BASES,
    ConfigError,
    SplitConfig,
    TrainConfig,
    TransformerParams,
    dataset_files,
    load_config,
)

DEFAULT_OUTPUT_DIR = config.ROOT / "build" / "candidates"
CHECKPOINTS_DIR = config.ROOT / "build" / "checkpoints"
MODEL_FILE = "model.joblib"
ONNX_FILE, TOKENIZER_FILE = "model.onnx", "tokenizer.json"
MAX_ONNX_DIFF = 1e-2                # écart de probabilité toléré entre torch et ONNX fp32
MAX_QUANTIZATION_LOSS = 0.01        # perte de F1 macro tolérée par la quantification int8
MIN_ROWS_PER_CLASS = 5              # en dessous, la découpe stratifiée train / val / test n'est pas possible
TRUE_VALUES = {"true", "1", "yes", "oui", "vrai"}
FALSE_VALUES = {"false", "0", "no", "non", "faux"}


class DatasetError(ValueError):
    """Données inutilisables avec cette config : le message dit pourquoi."""


# ---------------------------------------------------------------- 1-2. lecture et préparation

def read_dataset(paths: list[Path], cfg: TrainConfig) -> pd.DataFrame:
    """Les lignes utiles de tous les CSV : colonnes `inputs` + `target`, et `source` (nom du fichier)."""
    for path in paths:
        if not path.exists():
            raise DatasetError(f"fichier introuvable : {path}")
    columns = [f.name for f in cfg.inputs] + [cfg.target]

    if cfg.preprocessing.stackoverflow:
        for path in paths:
            problems = validate(load_raw(path))
            if problems:
                raise DatasetError(f"{path.name} : " + "; ".join(problems))
        return load_all(paths)[[*columns, "source", "post_id"]]    # une ligne par post : title, primary_tag

    # Texte : `NA`, `null`... sont des mots comme les autres ; tabulaire : ce sont des valeurs manquantes
    na_values = cfg.task != "text_classification"
    frames = []
    for path in paths:
        frame = pd.read_csv(path, keep_default_na=na_values)
        missing = [c for c in columns if c not in frame.columns]
        if missing:
            raise DatasetError(f"{path.name} : colonnes manquantes {missing} "
                               f"(colonnes du fichier : {list(frame.columns)})")
        frames.append(frame[columns].assign(source=path.name))
    return pd.concat(frames, ignore_index=True)


def drop_incomplete(df: pd.DataFrame, cfg: TrainConfig) -> pd.DataFrame:
    """Écarte les lignes dont la cible ou un champ d'entrée est vide (en le signalant)."""
    columns = [f.name for f in cfg.inputs] + [cfg.target]
    empty = df[columns].isna().any(axis=1)
    for col in columns:
        if ptypes.is_object_dtype(df[col]) or ptypes.is_string_dtype(df[col]):
            empty |= df[col].astype(str).str.strip() == ""
    if empty.any():
        print(f"  {int(empty.sum())} ligne(s) incomplète(s) écartée(s)")
    return df[~empty].reset_index(drop=True)


def class_order(target: pd.Series, k: int | None = None) -> list[str]:
    """Les classes par fréquence décroissante (égalités : ordre alphabétique), les k premières si k est donné.

    C'est l'ordre des `labels` du modèle (comme `src.data.keep_top_tags` pour Stack Overflow).
    """
    counts = target.value_counts().rename_axis("label").reset_index(name="n")
    ordered = counts.sort_values(["n", "label"], ascending=[False, True]).label.tolist()
    return ordered[:k] if k else ordered


def label_rows(df: pd.DataFrame, cfg: TrainConfig, reference: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Garde les classes retenues et ajoute `label` (indice de la classe) ; renvoie (lignes, labels).

    `reference` : nom du fichier dont les fréquences fixent les classes (défaut : toutes les lignes).
    """
    df = df.assign(**{cfg.target: df[cfg.target].astype(str).str.strip()})
    ref = df[df.source == reference] if reference else df
    labels = class_order(ref[cfg.target], cfg.preprocessing.top_k_classes)
    df = df[df[cfg.target].isin(labels)].reset_index(drop=True)
    if len(labels) < 2:
        raise DatasetError(f"la cible « {cfg.target} » n'a qu'une classe : rien à prédire")
    counts = df[cfg.target].value_counts()
    too_small = counts[counts < MIN_ROWS_PER_CLASS]
    if not too_small.empty:
        raise DatasetError(f"classes avec moins de {MIN_ROWS_PER_CLASS} lignes : {too_small.to_dict()} "
                           "(les retirer, ou limiter les classes avec preprocessing.top_k_classes)")
    df["label"] = df[cfg.target].map({label: i for i, label in enumerate(labels)})
    return df, labels


def _infer_type(col: pd.Series) -> str:
    if ptypes.is_bool_dtype(col):
        return "boolean"
    if ptypes.is_integer_dtype(col):
        return "integer"
    if ptypes.is_float_dtype(col):
        return "number"
    return "category"


def _to_bool(col: pd.Series, name: str) -> pd.Series:
    if ptypes.is_bool_dtype(col):
        return col
    text = col.astype(str).str.strip().str.lower()
    unknown = sorted(set(text) - TRUE_VALUES - FALSE_VALUES)
    if unknown:
        raise DatasetError(f"« {name} » est booléen mais contient {unknown[:5]}")
    return text.isin(TRUE_VALUES)


def build_schema(df: pd.DataFrame, cfg: TrainConfig) -> tuple[pd.DataFrame, InputSchema]:
    """L'input_schema du modèle, complété depuis les données (tabulaire), et les colonnes converties dans ses types.

    Ce que la config donne est gardé ; le reste est déduit : type, minimum / maximum et valeur par défaut
    (médiane) d'un nombre, choix et valeur par défaut (la plus fréquente) d'une catégorie.
    """
    df = df.copy()
    fields = []
    for f in cfg.inputs:
        col = df[f.name]
        kind = "text" if cfg.task == "text_classification" else (f.type or _infer_type(col))
        extra: dict = {}
        if kind == "text":
            df[f.name] = col.astype(str).str.strip()
        elif kind in ("number", "integer"):
            values = pd.to_numeric(col, errors="coerce")
            if values.isna().any():
                raise DatasetError(f"« {f.name} » doit être numérique (valeurs : {col[values.isna()].unique()[:5]})")
            if kind == "integer":
                if (values % 1 != 0).any():
                    raise DatasetError(f"« {f.name} » est déclaré integer mais a des valeurs décimales")
                values = values.astype("int64")
            df[f.name] = values
            median = float(values.median())
            extra = {"minimum": f.minimum if f.minimum is not None else float(values.min()),
                     "maximum": f.maximum if f.maximum is not None else float(values.max()),
                     "default": f.default if f.default is not None else (round(median) if kind == "integer"
                                                                         else round(median, 4))}
        elif kind == "boolean":
            df[f.name] = _to_bool(col, f.name)
            extra = {"default": f.default if f.default is not None else bool(df[f.name].mode()[0])}
        else:                                                   # category
            values = col.astype(str).str.strip()
            df[f.name] = values
            choices = f.choices or sorted(values.unique().tolist())
            outside = sorted(set(values) - set(choices))
            if outside:
                raise DatasetError(f"« {f.name} » : valeurs hors de choices {outside[:5]}")
            extra = {"choices": choices, "default": f.default if f.default is not None else values.mode()[0]}
        fields.append(InputField(**{**f.model_dump(exclude={"type"}), **extra, "type": kind}))
    return df, InputSchema(fields=fields)


def split_frame(df: pd.DataFrame, split: SplitConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpe stratifiée train / val / test (les mêmes calculs que `src.data.split`)."""
    train_df, test_df = train_test_split(df, test_size=split.test_size, stratify=df.label,
                                         random_state=split.seed)
    train_df, val_df = train_test_split(train_df, test_size=split.val_size / (1 - split.test_size),
                                        stratify=train_df.label, random_state=split.seed)
    return train_df, val_df, test_df


def split_sets(df: pd.DataFrame, cfg: TrainConfig, reference: str | None = None):
    """(train, val, test). Avec `reference` (Stack Overflow) : découpe stratifiée des posts de ce fichier, et
    `hash_split` pour les posts ajoutés, comme `src.data.load_full_dataset` (même jeu de test que le pipeline)."""
    if reference is None or (df.source == reference).all():
        return split_frame(df, cfg.split)
    base, added = df[df.source == reference], df[df.source != reference]
    which = hash_split(added.post_id, cfg.split.test_size, cfg.split.val_size)
    sets = split_frame(base, cfg.split)
    return tuple(pd.concat([s, added[which == name]]) for s, name in zip(sets, ("train", "val", "test"), strict=True))


# ---------------------------------------------------------------- 3. modèle

def param_grid(params: dict) -> list[dict]:
    """Les combinaisons à essayer : `C_grid: [1, 3]` donne C=1 puis C=3 ; les autres paramètres sont fixes."""
    fixed = {k: v for k, v in params.items() if not k.endswith("_grid")}
    grids = {k.removesuffix("_grid"): v for k, v in params.items() if k.endswith("_grid")}
    for name, values in grids.items():
        if not isinstance(values, list) or not values:
            raise ConfigError(f"model.params.{name}_grid doit être une liste non vide")
    return [{**fixed, **dict(zip(grids, combo, strict=True))} for combo in itertools.product(*grids.values())]


def build_estimator(cfg: TrainConfig, schema: InputSchema, params: dict) -> Pipeline:
    """Le Pipeline scikit-learn de `model.base` ; `params` va au classifieur final (étape `clf`)."""
    base = cfg.model.base
    if base == "tfidf_logreg":
        pipe = make_ml_pipeline(C=1.0)
    else:
        categories = [f.name for f in schema.fields if f.type == "category"]
        numbers = [f.name for f in schema.fields if f.type != "category"]
        scale = StandardScaler() if base == "logreg" else "passthrough"
        prep = ColumnTransformer([
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
            ("number", scale, numbers),
        ])
        clf = (LogisticRegression(max_iter=2000, class_weight="balanced") if base == "logreg"
               else HistGradientBoostingClassifier(class_weight="balanced", random_state=cfg.split.seed))
        pipe = Pipeline([("prep", prep), ("clf", clf)])
    try:
        return pipe.set_params(**{f"clf__{k}": v for k, v in params.items()})
    except ValueError as e:
        raise ConfigError(f"model.params invalide pour {base} : {e}") from None


def model_inputs(frame: pd.DataFrame, cfg: TrainConfig, schema: InputSchema):
    """Ce que reçoit le modèle : les textes (champs mis bout à bout, comme le prédicteur) ou un DataFrame."""
    names = [f.name for f in schema.fields]
    if cfg.task == "text_classification":
        return frame[names].astype(str).agg(" ".join, axis=1).tolist()
    return frame[names]


def fit_best(cfg: TrainConfig, schema: InputSchema, train_df, val_df) -> tuple[Pipeline, dict, float]:
    """Entraîne une fois par combinaison de paramètres ; garde la meilleure en validation (métrique de la porte)."""
    metric = cfg.quality_gate.metric
    X_train, X_val = model_inputs(train_df, cfg, schema), model_inputs(val_df, cfg, schema)
    best = (None, {}, -1.0)
    for params in param_grid(cfg.model.params):
        model = build_estimator(cfg, schema, params).fit(X_train, train_df.label)
        score = classification_metrics(val_df.label, model.predict_proba(X_val)).get(metric, float("nan"))
        print(f"  {cfg.model.base} {params or ''} : val {metric} {score:.4f}")
        if score > best[2]:
            best = (model, params, score)
    model, params, score = best
    if model is None:
        raise ConfigError(f"la métrique {metric} n'est pas calculable en validation (pas assez de classes ?)")
    if len(param_grid(cfg.model.params)) > 1:
        print(f"  => retenu : {params}")
    return (slim(model) if cfg.model.base == "tfidf_logreg" else model), params, score


def transformer_params(cfg: TrainConfig) -> TransformerParams:
    params = TransformerParams.model_validate(cfg.model.params)
    return params.model_copy(update={"pretrained": params.pretrained or TRANSFORMER_BASES[cfg.model.base]})


def fit_transformer(cfg: TrainConfig, schema: InputSchema, labels: list[str], train_df, val_df):
    """Fine-tune le modèle pré-entraîné de `model.base` ; renvoie ((modèle torch, tokenizer), params, score val)."""
    import torch

    from src.onnx_export import torch_logits
    from src.train import train_bert

    p = transformer_params(cfg)
    torch.set_num_threads(p.threads)
    frame = lambda d: pd.DataFrame({"title": model_inputs(d, cfg, schema), "label": d.label.to_numpy()})  # noqa: E731
    print(f"  fine-tuning de {p.pretrained} ({p.epochs} epochs max, {p.threads} threads)")
    model, tokenizer = train_bert(frame(train_df), frame(val_df), labels, CHECKPOINTS_DIR / cfg.name,
                                  base=p.pretrained, max_length=p.max_length, epochs=p.epochs, lr=p.lr,
                                  batch_size=p.batch_size, patience=p.patience)
    logits = torch_logits(model, tokenizer, model_inputs(val_df, cfg, schema), p.max_length)
    score = classification_metrics(val_df.label, softmax(logits)).get(cfg.quality_gate.metric, float("nan"))
    return (model, tokenizer), p.model_dump(), score


def save_onnx(out: Path, cfg: TrainConfig, model, tokenizer, labels: list[str], texts: list[str], y) -> dict:
    """Exporte en ONNX, vérifie l'export, quantifie en int8 ; écrit model.onnx et tokenizer.json dans `out`.

    Renvoie le rapport de l'export (tailles, écart torch / ONNX, F1 macro de chaque variante sur le test).
    """
    from src import onnx_export as ox

    p = transformer_params(cfg)
    work = CHECKPOINTS_DIR / cfg.name
    work.mkdir(parents=True, exist_ok=True)
    fp32, int8 = work / "model_fp32.onnx", work / "model_int8.onnx"
    ox.export_onnx(model, tokenizer, fp32, p.max_length)
    ox.save_tokenizer(tokenizer, out / TOKENIZER_FILE, p.max_length)

    f1 = lambda probas: round(classification_metrics(y, probas)["f1_macro"], 4)    # noqa: E731
    reference = softmax(ox.torch_logits(model, tokenizer, texts, p.max_length))
    onnx_fp32 = softmax(ox.onnx_logits(fp32, tokenizer, texts, p.max_length))
    diff = float(np.abs(reference - onnx_fp32).max())
    if diff > MAX_ONNX_DIFF:
        raise RuntimeError(f"export ONNX incorrect : écart de probabilité {diff:.4f} avec torch")
    report = {"opset": ox.OPSET, "size_mb_fp32": ox.size_mb(fp32), "max_proba_diff_torch_onnx": round(diff, 6),
              "f1_macro_torch": f1(reference), "f1_macro_fp32": f1(onnx_fp32), "quantized": False}
    print(f"  ONNX fp32 : {report['size_mb_fp32']} Mo, écart max avec torch {diff:.2e}, F1 {report['f1_macro_fp32']}")

    chosen = fp32
    if p.quantize:
        ox.quantize_int8(fp32, int8)
        report.update(size_mb_int8=ox.size_mb(int8), f1_macro_int8=f1(softmax(ox.onnx_logits(int8, tokenizer, texts,
                                                                                               p.max_length))))
        loss = report["f1_macro_fp32"] - report["f1_macro_int8"]
        print(f"  ONNX int8 : {report['size_mb_int8']} Mo, F1 {report['f1_macro_int8']} (perte {loss:+.4f})")
        if loss <= MAX_QUANTIZATION_LOSS:
            chosen, report["quantized"] = int8, True
        else:
            print(f"  int8 perd plus de {MAX_QUANTIZATION_LOSS} de F1 macro : le modèle fp32 est gardé")
    shutil.copyfile(chosen, out / ONNX_FILE)
    ox.set_labels(out / ONNX_FILE, labels)
    return report


# ---------------------------------------------------------------- 4. écriture

def production_version(models_dir: Path, name: str) -> int:
    """La version du modèle en production (0 s'il n'y en a pas, ou s'il est illisible)."""
    try:
        return read_metadata(models_dir / name).version
    except (OSError, ValueError):
        return 0


def write_candidate(out: Path, cfg: TrainConfig, schema: InputSchema, labels: list[str], model, params: dict,
                    val_score: float, sets: tuple, files: list[str], version: int,
                    config_path: Path | None) -> ModelMetadata:
    """Écrit le modèle, son metadata.json (métriques calculées par le prédicteur, comme dans l'API) et test.csv."""
    train_df, val_df, test_df = sets
    out.mkdir(parents=True, exist_ok=True)
    if cfg.framework == "onnx":
        torch_model, tokenizer = model
        export = {"onnx": save_onnx(out, cfg, torch_model, tokenizer, labels, model_inputs(test_df, cfg, schema),
                                    test_df.label.to_numpy())}
        model_file = ONNX_FILE
        preprocessing = {"max_length": params["max_length"], "tokenizer": TOKENIZER_FILE}
    else:
        joblib.dump(model, out / MODEL_FILE)
        model_file, preprocessing, export = MODEL_FILE, {}, {}
    meta = ModelMetadata(
        name=cfg.name, display_name=cfg.display_name, description=cfg.description, version=version,
        task=cfg.task, framework=cfg.framework, model_file=model_file, input_schema=schema, labels=labels,
        top_k=cfg.top_k, preprocessing=preprocessing,
        trained_on=TrainedOn(dataset=cfg.dataset_name or Path(files[0]).stem, files=sorted(files),
                             date=datetime.now(UTC).isoformat(timespec="seconds"),
                             n_train=len(train_df), n_val=len(val_df), n_test=len(test_df)),
        extra={"model": cfg.model.base, "params": params,
               "val_score": {cfg.quality_gate.metric: round(val_score, 4)},
               "target": cfg.target, "preprocessing": cfg.preprocessing.model_dump(exclude_none=True),
               "quality_gate": cfg.quality_gate.model_dump(), **export,
               **({"config": config_path.name} if config_path else {})},
    )
    write_metadata(out, meta)

    names = [f.name for f in schema.fields]
    test_df[names].assign(**{TARGET_COLUMN: test_df[cfg.target]}).to_csv(out / TEST_FILE, index=False,
                                                                           lineterminator="\n")
    # Les métriques passent par le prédicteur de l'API : le dossier est vérifié de bout en bout
    predictor = create_predictor(out, meta)
    predictor.load()
    metrics = score_predictor(predictor, test_df[names].to_dict("records"), test_df[cfg.target].tolist())
    meta = meta.model_copy(update={"metrics": metrics})
    write_metadata(out, meta)
    return meta


def train(cfg: TrainConfig, paths: list[Path], output: Path | None = None, models_dir: Path = config.MODELS_DIR,
          config_path: Path | None = None) -> tuple[Path, ModelMetadata]:
    """Tout l'entraînement ; renvoie (dossier du candidat, son metadata)."""
    np.random.seed(cfg.split.seed)
    out = output or DEFAULT_OUTPUT_DIR / cfg.name
    df = drop_incomplete(read_dataset(paths, cfg), cfg)
    reference = paths[0].name if cfg.preprocessing.stackoverflow else None     # données d'origine
    df, labels = label_rows(df, cfg, reference)
    df, schema = build_schema(df, cfg)
    sets = split_sets(df, cfg, reference)
    print(f"{cfg.name} : train {len(sets[0])} | val {len(sets[1])} | test {len(sets[2])} | {len(labels)} classes")

    t0 = time.time()
    if cfg.model.base in TRANSFORMER_BASES:
        model, params, val_score = fit_transformer(cfg, schema, labels, sets[0], sets[1])
    else:
        model, params, val_score = fit_best(cfg, schema, sets[0], sets[1])
    version = production_version(models_dir, cfg.name) + 1
    files = sorted(df.source.unique().tolist())
    meta = write_candidate(out, cfg, schema, labels, model, params, val_score, sets, files, version, config_path)
    if cfg.model.base in TRANSFORMER_BASES:      # entraînement terminé : la reprise n'a plus lieu d'être
        shutil.rmtree(CHECKPOINTS_DIR / cfg.name, ignore_errors=True)
    print(f"  entraîné en {time.time() - t0:.0f} s ; test : {meta.metrics}")
    print(f"  écrit : {out} (version {version})")
    return out, meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Entraîne un modèle à partir d'un CSV et d'une config YAML.")
    parser.add_argument("--dataset", type=Path, nargs="+",
                        help="un ou plusieurs CSV (défaut : le champ dataset de la config)")
    parser.add_argument("--config", type=Path, required=True, help="config YAML (voir configs/)")
    parser.add_argument("--output", type=Path, help="dossier du modèle (défaut : build/candidates/<name>)")
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR,
                        help="dossier des modèles en production, pour la version (défaut : models/)")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        paths = args.dataset or dataset_files(cfg, config.ROOT)
        if not paths:
            raise ConfigError(f"aucun CSV : passer --dataset ou renseigner dataset dans {args.config}")
        train(cfg, paths, args.output, args.models_dir, args.config)
    except (ConfigError, DatasetError) as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
