"""Évaluation d'un modèle candidat et porte qualité : faut-il le mettre en production ?

Le candidat (écrit par `python train.py`) et le modèle en production sont chargés par leur prédicteur, comme dans
l'API, et évalués **sur le même jeu de test** : celui du candidat (`test.csv`, écrit à côté de lui).

Règles de la porte qualité (`quality_gate` de la config) :
1. la métrique du candidat doit atteindre `min_value` (seuil absolu) ;
2. si la production existe et a les mêmes labels et les mêmes champs d'entrée, le candidat peut perdre au plus
   `tolerance` face à elle ;
3. sinon (nouveau dataset, nouvelles classes) la production n'est pas comparable : seul le seuil absolu compte.

C'est la seule implémentation de la porte : `src/pipeline.py` l'utilise aussi (`check_gate`).

Depuis la racine du projet :
    python evaluate.py --candidate build/candidates/tags_tfidf --config configs/stackoverflow_tfidf.yaml
    python evaluate.py --candidate build/candidates/tags_tfidf --promote     # copie dans models/ si OK

Code de sortie : 0 porte franchie, 1 porte refusée, 2 erreur d'entrée (dossier, config ou test.csv invalide).
Le rapport est écrit dans build/evaluation.json, et en Markdown dans $GITHUB_STEP_SUMMARY s'il existe.
"""
import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score

from src import config
from src.metadata import METADATA_FILE, InputSchema, ModelMetadata, read_metadata
from src.predictors import BasePredictor, create_predictor
from src.train_config import ConfigError, QualityGate, load_config

TEST_FILE = "test.csv"              # jeu de test du candidat, dans son dossier (jamais copié en production)
TARGET_COLUMN = "_target"           # colonne du label (en clair) dans test.csv
DEFAULT_REPORT = config.ROOT / "build" / "evaluation.json"
EXIT_OK, EXIT_REFUSED, EXIT_INPUT_ERROR = 0, 1, 2
_EPS = 1e-9                         # les égalités exactes ne doivent pas dépendre d'un arrondi flottant


# ---------------------------------------------------------------- métriques

def classification_metrics(y_true, probas) -> dict[str, float]:
    """F1 macro, accuracy et (au-delà de 3 classes) top-3 accuracy.

    `y_true` : indices des classes ; `probas` : matrice (n, n_classes), colonnes dans l'ordre des indices.
    """
    probas = np.asarray(probas)
    labels = list(range(probas.shape[1]))
    y_pred = probas.argmax(axis=1)
    metrics = {
        "f1_macro": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }
    if len(labels) > 3:
        metrics["top3_accuracy"] = top_k_accuracy_score(y_true, probas, k=3, labels=labels)
    return {k: float(v) for k, v in metrics.items()}


def latency_ms(predictor: BasePredictor, instances: list[dict], n: int = 100) -> tuple[float, float]:
    """Latence d'une prédiction pour une seule entrée (comme une requête de l'API), en millisecondes :
    (moyenne, 95e centile) sur les n premières entrées, après une prédiction de chauffe."""
    sample = instances[:n]
    if not sample:
        return 0.0, 0.0
    predictor.predict_proba(sample[:1])         # la première prédiction alloue la mémoire : pas comptée
    times = []
    for instance in sample:
        start = time.perf_counter()
        predictor.predict_proba([instance])
        times.append((time.perf_counter() - start) * 1000)
    return float(np.mean(times)), float(np.percentile(times, 95))


def score_predictor(predictor: BasePredictor, instances: list[dict], y_labels: list[str]) -> dict[str, float]:
    """Métriques d'un modèle chargé sur un jeu de test (labels en clair), plus sa latence (moyenne, p95)."""
    index = {label: i for i, label in enumerate(predictor.meta.labels)}
    unknown = sorted(set(y_labels) - set(index))
    if unknown:
        raise ValueError(f"labels du jeu de test inconnus du modèle {predictor.meta.name} : {unknown[:5]}")
    metrics = classification_metrics([index[y] for y in y_labels], predictor.predict_proba(instances))
    metrics["latency_ms"], metrics["latency_p95_ms"] = latency_ms(predictor, instances)
    return {k: round(v, 4) for k, v in metrics.items()}


# ---------------------------------------------------------------- porte qualité

@dataclass
class GateResult:
    passed: bool
    metric: str
    candidate: float
    production: float | None                    # None : pas de production comparable
    reasons: list[str] = field(default_factory=list)    # pourquoi la porte est refusée


def check_gate(gate: QualityGate, candidate: float, production: float | None = None) -> GateResult:
    """Applique la porte qualité. `production` : score de la production sur le même test, None si non comparable."""
    reasons = []
    if candidate < gate.min_value - _EPS:
        reasons.append(f"{gate.metric} {candidate:.4f} < seuil absolu {gate.min_value:.4f}")
    if production is not None and candidate < production - gate.tolerance - _EPS:
        reasons.append(f"{gate.metric} {candidate:.4f} < production {production:.4f} "
                       f"- tolérance {gate.tolerance:g} = {production - gate.tolerance:.4f}")
    return GateResult(passed=not reasons, metric=gate.metric, candidate=candidate, production=production,
                      reasons=reasons)


def comparable(candidate: ModelMetadata, production: ModelMetadata) -> bool:
    """La production se compare au candidat si elle prédit les mêmes classes à partir des mêmes champs."""
    fields = lambda m: sorted(f.name for f in m.input_schema.fields)     # noqa: E731
    return set(candidate.labels) == set(production.labels) and fields(candidate) == fields(production)


# ---------------------------------------------------------------- jeu de test

def coerce(frame: pd.DataFrame, schema: InputSchema) -> list[dict]:
    """Les entrées du jeu de test (lu en texte) converties dans les types de `input_schema`."""
    missing = [f.name for f in schema.fields if f.name not in frame]
    if missing:
        raise ValueError(f"colonnes absentes du jeu de test : {missing}")
    columns = {}
    for f in schema.fields:
        col = frame[f.name]
        if f.type in ("number", "integer"):
            col = pd.to_numeric(col).astype("int64" if f.type == "integer" else "float64")
        elif f.type == "boolean":
            col = col.str.lower().map({"true": True, "false": False})
        columns[f.name] = col
    return pd.DataFrame(columns).to_dict("records")


def read_test_set(path: Path, meta: ModelMetadata) -> tuple[list[dict], list[str]]:
    """(entrées, labels en clair) du jeu de test écrit par l'entraînement."""
    if not path.exists():
        raise FileNotFoundError(f"jeu de test introuvable : {path} (écrit par python train.py)")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if TARGET_COLUMN not in frame:
        raise ValueError(f"{path} n'a pas de colonne {TARGET_COLUMN}")
    return coerce(frame, meta.input_schema), frame[TARGET_COLUMN].tolist()


# ---------------------------------------------------------------- évaluation complète

def load_predictor(model_dir: Path) -> BasePredictor:
    predictor = create_predictor(model_dir, read_metadata(model_dir))
    predictor.load()
    return predictor


def evaluate_candidate(candidate_dir: Path, production_dir: Path | None, gate: QualityGate,
                       test_path: Path | None = None) -> dict:
    """Évalue candidat et production sur le test du candidat, applique la porte ; renvoie le rapport (JSON)."""
    candidate = load_predictor(candidate_dir)
    instances, y = read_test_set(test_path or candidate_dir / TEST_FILE, candidate.meta)
    cand_metrics = score_predictor(candidate, instances, y)
    if gate.metric not in cand_metrics:
        raise ValueError(f"la métrique {gate.metric} n'est pas calculée pour ce modèle "
                         f"({len(candidate.meta.labels)} classes) : choisir parmi {sorted(cand_metrics)}")

    notes, prod_report, prod_score = [], None, None
    if production_dir is None or not (production_dir / METADATA_FILE).exists():
        notes.append("pas de modèle en production : seul le seuil absolu compte")
    else:
        prod_meta = read_metadata(production_dir)
        prod_report = {"dir": str(production_dir), "version": prod_meta.version}
        if comparable(candidate.meta, prod_meta):
            production = load_predictor(production_dir)
            prod_report["metrics"] = score_predictor(production, instances, y)
            prod_score = prod_report["metrics"][gate.metric]
        else:
            notes.append("labels ou champs d'entrée différents de la production : elle n'est pas comparable, "
                         "seul le seuil absolu compte")

    result = check_gate(gate, cand_metrics[gate.metric], prod_score)
    return {
        "passed": result.passed,
        "reasons": result.reasons,
        "notes": notes,
        "quality_gate": gate.model_dump(),
        "n_test": len(y),
        "candidate": {"dir": str(candidate_dir), "name": candidate.meta.name, "version": candidate.meta.version,
                      "metrics": cand_metrics},
        "production": prod_report,
        "gate": asdict(result),
    }


def promote(candidate_dir: Path, production_dir: Path) -> None:
    """Remplace le dossier de production par le candidat (sans test.csv), en gardant son history.csv.

    Le nouveau dossier est préparé à côté puis échangé : la production n'est jamais à moitié copiée.
    """
    staging = production_dir.with_name(production_dir.name + ".new")
    old = production_dir.with_name(production_dir.name + ".old")
    for leftover in (staging, old):
        if leftover.exists():
            shutil.rmtree(leftover)
    shutil.copytree(candidate_dir, staging, ignore=shutil.ignore_patterns(TEST_FILE))
    history = production_dir / config.HISTORY_FILE
    if history.exists():
        shutil.copy2(history, staging / config.HISTORY_FILE)
    if production_dir.exists():
        production_dir.rename(old)
    staging.rename(production_dir)
    if old.exists():
        shutil.rmtree(old)


# ---------------------------------------------------------------- affichage

def _fmt(value) -> str:
    return "—" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def report_table(report: dict) -> list[list[str]]:
    """Lignes du tableau : métrique, candidat, production."""
    cand = report["candidate"]["metrics"]
    prod = (report["production"] or {}).get("metrics") or {}
    return [[name, _fmt(cand[name]), _fmt(prod.get(name))] for name in cand]


def format_text(report: dict) -> str:
    gate = report["quality_gate"]
    prod = report["production"]
    head = ["métrique", f"candidat v{report['candidate']['version']}",
            f"production v{prod['version']}" if prod else "production"]
    rows = [head, *report_table(report)]
    widths = [max(len(r[i]) for r in rows) for i in range(3)]
    lines = [f"Évaluation de {report['candidate']['name']} sur {report['n_test']} exemples de test", ""]
    lines += ["  ".join(cell.ljust(w) for cell, w in zip(r, widths, strict=True)) for r in rows]
    lines += ["", f"Porte qualité : {gate['metric']} >= {gate['min_value']:g}, "
                  f"perte tolérée face à la production {gate['tolerance']:g}"]
    lines += [f"  note : {n}" for n in report["notes"]]
    lines += [f"  refus : {r}" for r in report["reasons"]]
    lines.append("=> ACCEPTÉ" if report["passed"] else "=> REFUSÉ")
    return "\n".join(lines)


def format_markdown(report: dict) -> str:
    prod = report["production"]
    verdict = "✅ porte qualité franchie" if report["passed"] else "❌ porte qualité refusée"
    lines = [f"### Évaluation de `{report['candidate']['name']}` : {verdict}", "",
             f"| métrique | candidat v{report['candidate']['version']} | "
             f"{f'production v{prod['version']}' if prod else 'production'} |", "|---|---|---|"]
    lines += [f"| {' | '.join(r)} |" for r in report_table(report)]
    gate = report["quality_gate"]
    lines += ["", f"Porte : `{gate['metric']}` >= {gate['min_value']:g}, tolérance {gate['tolerance']:g} "
                  f"({report['n_test']} exemples de test)."]
    lines += [f"- {n}" for n in report["notes"]] + [f"- **{r}**" for r in report["reasons"]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- point d'entrée

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compare un modèle candidat à la production (porte qualité).")
    parser.add_argument("--candidate", type=Path, required=True, help="dossier du candidat (écrit par train.py)")
    parser.add_argument("--production", type=Path, help="dossier en production (défaut : models/<nom du candidat>)")
    parser.add_argument("--config", type=Path,
                        help="config YAML (sa quality_gate) ; défaut : la porte enregistrée dans le metadata.json")
    parser.add_argument("--test", type=Path, help="jeu de test (défaut : test.csv du candidat)")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="rapport JSON (défaut : %(default)s)")
    parser.add_argument("--promote", action="store_true", help="copier le candidat en production s'il est accepté")
    args = parser.parse_args(argv)

    try:
        meta = read_metadata(args.candidate)
        if args.config:
            cfg = load_config(args.config)
            if cfg.name != meta.name:
                raise ConfigError(f"la config décrit « {cfg.name} », le candidat est « {meta.name} »")
            gate = cfg.quality_gate
        else:
            gate = QualityGate.model_validate(meta.extra.get("quality_gate", {}))
        production = args.production or config.MODELS_DIR / meta.name
        report = evaluate_candidate(args.candidate, production, gate, args.test)
    except (OSError, ValueError, KeyError) as e:          # ValueError couvre ConfigError et les erreurs Pydantic
        print(f"Erreur : {e}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    print(format_text(report))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(format_markdown(report))

    if not report["passed"]:
        return EXIT_REFUSED
    if args.promote:
        promote(args.candidate, production)
        print(f"Candidat promu : {production}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
