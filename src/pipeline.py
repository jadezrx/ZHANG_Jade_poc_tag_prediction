"""Pipeline de mise à jour du modèle ML : nouveau fichier -> validation -> réentraînement -> comparaison -> promotion.

1. **Ingestion** : chaque CSV de data/incoming/ est vérifié (`src.data.validate`).
   Valide : il est nettoyé, privé des posts déjà connus et déplacé dans data/added/.
   Invalide : il est déplacé dans data/rejected/, avec un fichier .errors.txt qui explique pourquoi.
2. **Entraînement** du challenger sur toutes les données (origine + ajoutées), avec les 20 tags du modèle en service.
3. **Comparaison** du champion (modèle en service) et du challenger sur le même jeu de test (F1 macro).
4. **Promotion** : le challenger remplace le champion seulement s'il est meilleur. models/metadata.json décrit
   le modèle en service ; models/history.csv garde une ligne par exécution.

Depuis la racine du projet :
    python -m src.pipeline              # traite data/incoming/ ; réentraîne si des données ont été ajoutées
    python -m src.pipeline --retrain    # réentraîne même sans nouveau fichier
    python -m src.pipeline --force      # promeut le challenger même s'il n'est pas meilleur

Code de sortie : 0 si tout va bien, 2 si un fichier a été rejeté (le reste est quand même traité).
Toute autre valeur (1 : erreur Python) signifie que le pipeline s'est arrêté en cours de route.
"""
import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from src import config
from src.data import clean, data_files, load_all, load_full_dataset, load_raw, validate
from src.train import _round, evaluate, train_ml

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

def read_metadata(models_dir: Path = config.MODELS_DIR) -> dict:
    path = models_dir / config.METADATA_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def retrain(models_dir: Path = config.MODELS_DIR, files: list[Path] | None = None,
            new_files: list[str] = (), force: bool = False) -> dict:
    """Entraîne un challenger, le compare au champion et le promeut s'il est meilleur. Renvoie la ligne d'historique."""
    top_tags = json.loads((models_dir / config.TOP_TAGS_FILE).read_text())
    train_df, val_df, test_df = load_full_dataset(top_tags, files)
    print(f"train {len(train_df)} | val {len(val_df)} | test {len(test_df)} | {len(top_tags)} tags")

    print("Challenger")
    challenger = train_ml(train_df, val_df)
    challenger_metrics = evaluate(test_df.label, challenger.predict_proba(test_df.title))

    meta = read_metadata(models_dir)
    champion_path = models_dir / config.ML_MODEL_FILE
    champion_f1 = None
    if champion_path.exists():
        champion = joblib.load(champion_path)
        champion_f1 = evaluate(test_df.label, champion.predict_proba(test_df.title))["f1_macro"]
    print(f"F1 macro sur le test : champion {champion_f1 if champion_f1 is None else round(champion_f1, 4)} "
          f"| challenger {challenger_metrics['f1_macro']:.4f}")

    better = champion_f1 is None or challenger_metrics["f1_macro"] > champion_f1
    version = meta.get("version", 1)
    if better or force:
        version += 1
        joblib.dump(challenger, champion_path)
        base_test = test_df[test_df.source == config.DATA_PATH.name]
        meta = {
            "version": version,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": f"logreg_C{challenger.named_steps['clf'].C:g}",
            "data_files": sorted(train_df.source.unique().tolist()),
            "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
            "metrics": _round(challenger_metrics),
            "metrics_original_test": _round(evaluate(base_test.label, challenger.predict_proba(base_test.title))),
        }
        (models_dir / config.METADATA_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        decision = "promu (forcé)" if force and not better else "promu"
        print(f"=> challenger promu : version {version}")
    else:
        decision = "rejeté"
        print("=> challenger rejeté : le modèle en service reste en place")

    row = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "champion_version": meta.get("version", 1) if decision == "rejeté" else version - 1,
           "champion_f1": "" if champion_f1 is None else round(champion_f1, 4),
           "challenger_f1": round(challenger_metrics["f1_macro"], 4),
           "n_train": len(train_df), "n_test": len(test_df),
           "new_files": " ".join(new_files), "decision": decision, "version": version}
    append_history(row, models_dir)
    return row


def append_history(row: dict, models_dir: Path = config.MODELS_DIR):
    path = models_dir / config.HISTORY_FILE
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Ingestion des nouveaux CSV, réentraînement et promotion du modèle ML.")
    parser.add_argument("--retrain", action="store_true", help="réentraîner même sans nouveau fichier")
    parser.add_argument("--force", action="store_true", help="promouvoir le challenger même s'il n'est pas meilleur")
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
