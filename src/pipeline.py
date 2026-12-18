"""Pipeline de mise à jour du modèle ML : nouveau fichier -> validation -> réentraînement -> comparaison -> promotion.

1. **Ingestion** : chaque CSV de data/incoming/ est vérifié (`src.data.validate`).
   Valide : il est nettoyé, privé des posts déjà connus et déplacé dans data/added/.
   Invalide : il est déplacé dans data/rejected/, avec un fichier .errors.txt qui explique pourquoi.
2. **Entraînement** du challenger sur toutes les données (origine + ajoutées), avec les 20 tags du modèle en service.
3. **Comparaison** du champion (modèle en service) et du challenger sur le même jeu de test (F1 macro).
4. **Promotion** : le challenger remplace le champion s'il franchit la porte qualité de
   configs/stackoverflow_tfidf.yaml (seuil absolu, perte tolérée face au champion), avec la même règle que
   `python evaluate.py` (`src.evaluation.check_gate`). models/tags_tfidf/metadata.json décrit le modèle en service ;
   models/tags_tfidf/history.csv garde une ligne par exécution.

Depuis la racine du projet :
    python -m src.pipeline              # traite data/incoming/ ; réentraîne si des données ont été ajoutées
    python -m src.pipeline --retrain    # réentraîne même sans nouveau fichier
    python -m src.pipeline --force      # promeut le challenger même s'il ne franchit pas la porte qualité

Code de sortie : 0 si tout va bien, 2 si un fichier a été rejeté (le reste est quand même traité).
Toute autre valeur (1 : erreur Python) signifie que le pipeline s'est arrêté en cours de route.
"""
import argparse
import csv
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib

from src import config
from src.data import clean, data_files, load_all, load_full_dataset, load_raw, validate
from src.evaluation import check_gate
from src.metadata import TrainedOn, read_metadata, write_metadata
from src.train import _round, evaluate, train_ml
from src.train_config import QualityGate, load_config

REJECTED_DIR = config.ROOT / "data" / "rejected"
REJECTED_EXIT_CODE = 2
HISTORY_COLUMNS = ["date", "champion_version", "champion_f1", "challenger_f1", "n_train", "n_test",
                   "new_files", "decision", "version"]


# ---------------------------------------------------------------- 1. ingestion

def ingest(incoming_dir: Path = config.INCOMING_DIR, added_dir: Path = config.ADDED_DIR,
           rejected_dir: Path = REJECTED_DIR, known_files: list[Path] | None = None) -> tuple[list[Path], dict]:
    """Traite les CSV déposés. Renvoie (fichiers ajoutés dans added_dir, {nom d'un fichier rejeté: problèmes})."""
    known = set(load_all(known_files or data_files(added_dir)).post_id)
    added, rejected = [], {}
    for path in sorted(incoming_dir.glob("*.csv")):
        try:
            raw = load_raw(path)
            problems = validate(raw)
        except Exception as e:                       # CSV illisible
            raw, problems = None, [f"fichier illisible : {e}"]
        if not problems:
            rows = clean(raw)
            rows = rows[~rows.post_id.isin(known)]
            if rows.empty:
                problems = ["aucun post nouveau : tous les post_id sont déjà dans les données"]
        if problems:
            rejected[path.name] = problems
            rejected_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(path, _free_name(rejected_dir / path.name))
            (rejected_dir / f"{path.stem}.errors.txt").write_text("\n".join(problems) + "\n", encoding="utf-8")
            print(f"  rejeté : {path.name} -> {'; '.join(problems)}")
            continue
        added_dir.mkdir(parents=True, exist_ok=True)
        out = _free_name(added_dir / path.name)
        rows.to_csv(out, index=False, lineterminator="\n")
        path.unlink()
        known |= set(rows.post_id)
        added.append(out)
        print(f"  ajouté : {path.name} -> {rows.post_id.nunique()} posts nouveaux")
    return added, rejected


def _free_name(path: Path) -> Path:
    """`path`, ou `nom_2.csv`, `nom_3.csv`... s'il existe déjà."""
    i = 2
    candidate = path
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{i}{path.suffix}")
        i += 1
    return candidate


# ---------------------------------------------------------------- 2 à 4. réentraînement et promotion

def retrain(model_dir: Path = config.ML_MODEL_DIR, files: list[Path] | None = None,
            new_files: list[str] = (), force: bool = False, gate: QualityGate | None = None) -> dict:
    """Entraîne un challenger, le compare au champion et le promeut s'il franchit la porte qualité.
    Renvoie la ligne d'historique.

    `model_dir` : dossier du modèle en service (model.joblib + metadata.json). Les labels sont ceux de
    metadata.json : le challenger apprend les mêmes classes que le champion.
    `gate` : porte qualité (défaut : celle de configs/stackoverflow_tfidf.yaml).
    """
    gate = gate or load_config(config.ML_CONFIG).quality_gate
    meta = read_metadata(model_dir)
    train_df, val_df, test_df = load_full_dataset(meta.labels, files)
    print(f"train {len(train_df)} | val {len(val_df)} | test {len(test_df)} | {len(meta.labels)} tags")

    print("Challenger")
    challenger = train_ml(train_df, val_df)
    challenger_metrics = evaluate(test_df.label, challenger.predict_proba(test_df.title))

    # Le champion a les mêmes labels : il est évalué sur le même jeu de test, il est donc toujours comparable
    champion_path = model_dir / meta.model_file
    champion_metrics = None
    if champion_path.exists():
        champion = joblib.load(champion_path)
        champion_metrics = evaluate(test_df.label, champion.predict_proba(test_df.title))
    champion_f1 = champion_metrics["f1_macro"] if champion_metrics else None
    print(f"F1 macro sur le test : champion {champion_f1 if champion_f1 is None else round(champion_f1, 4)} "
          f"| challenger {challenger_metrics['f1_macro']:.4f}")

    result = check_gate(gate, challenger_metrics[gate.metric],
                        champion_metrics[gate.metric] if champion_metrics else None)
    for reason in result.reasons:
        print(f"  porte qualité : {reason}")
    champion_version = meta.version
    version = meta.version
    if result.passed or force:
        version += 1
        joblib.dump(challenger, champion_path)
        base_test = test_df[test_df.source == config.DATA_PATH.name]
        meta = meta.model_copy(update={
            "version": version,
            "metrics": _round(challenger_metrics),
            "trained_on": TrainedOn(
                dataset=meta.trained_on.dataset,
                files=sorted(train_df.source.unique().tolist()),
                date=datetime.now(UTC).isoformat(timespec="seconds"),
                n_train=len(train_df), n_val=len(val_df), n_test=len(test_df)),
            "extra": {**meta.extra, "model": f"logreg_C{challenger.named_steps['clf'].C:g}",
                      "metrics_original_test": _round(evaluate(base_test.label,
                                                               challenger.predict_proba(base_test.title)))},
        })
        write_metadata(model_dir, meta)
        decision = "promu (forcé)" if force and not result.passed else "promu"
        print(f"=> challenger promu : version {version}")
    else:
        decision = "rejeté"
        print("=> challenger rejeté : le modèle en service reste en place")

    row = {"date": datetime.now(UTC).isoformat(timespec="seconds"),
           "champion_version": champion_version,
           "champion_f1": "" if champion_f1 is None else round(champion_f1, 4),
           "challenger_f1": round(challenger_metrics["f1_macro"], 4),
           "n_train": len(train_df), "n_test": len(test_df),
           "new_files": " ".join(new_files), "decision": decision, "version": version}
    append_history(row, model_dir)
    return row


def append_history(row: dict, model_dir: Path = config.ML_MODEL_DIR):
    path = model_dir / config.HISTORY_FILE
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingestion des nouveaux CSV, réentraînement et promotion du modèle ML.")
    parser.add_argument("--retrain", action="store_true", help="réentraîner même sans nouveau fichier")
    parser.add_argument("--force", action="store_true",
                        help="promouvoir le challenger même s'il ne franchit pas la porte qualité")
    args = parser.parse_args(argv)

    print("Ingestion de data/incoming/")
    added, rejected = ingest()
    if added or args.retrain:
        retrain(new_files=[p.name for p in added], force=args.force)
    else:
        print("Aucune nouvelle donnée : pas de réentraînement.")
    if rejected:
        print(f"{len(rejected)} fichier(s) rejeté(s), voir data/rejected/", file=sys.stderr)
        return REJECTED_EXIT_CODE
    return 0


if __name__ == "__main__":
    sys.exit(main())
