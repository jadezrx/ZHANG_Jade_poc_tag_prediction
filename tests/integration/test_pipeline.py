# Grey box : pipeline complet sur de vrais fichiers (ingestion) et le vrai modèle (champion contre challenger).
"""Pipeline : ingestion des fichiers déposés, puis champion contre challenger."""
import csv
import shutil

import joblib
import pandas as pd
import pytest

from src import config, pipeline
from src.metadata import read_metadata

HEADER = "post_id,tag_name,tag_position,title\n"


@pytest.fixture
def dirs(tmp_path):
    d = {name: tmp_path / name for name in ("incoming", "added", "rejected")}
    d["incoming"].mkdir()
    d["base"] = tmp_path / "base.csv"
    d["base"].write_text(HEADER + "1,python,0,Old post\n", encoding="utf-8")
    return d


def run_ingest(d):
    return pipeline.ingest(d["incoming"], d["added"], d["rejected"], known_files=[d["base"]])


def test_valid_file_is_added(dirs):
    (dirs["incoming"] / "new.csv").write_text(HEADER + "1,python,0,Old post\n2,java,0,New post\n", encoding="utf-8")
    added, rejected = run_ingest(dirs)
    assert rejected == {}
    assert [p.name for p in added] == ["new.csv"]
    assert pd.read_csv(added[0]).post_id.tolist() == [2]          # le post déjà connu est retiré
    assert not list(dirs["incoming"].iterdir())


def test_invalid_file_is_rejected_with_reason(dirs):
    (dirs["incoming"] / "bad.csv").write_text("post_id,title\n2,No tags\n", encoding="utf-8")
    added, rejected = run_ingest(dirs)
    assert added == [] and list(rejected) == ["bad.csv"]
    assert (dirs["rejected"] / "bad.csv").exists()
    assert "colonnes manquantes" in (dirs["rejected"] / "bad.errors.txt").read_text(encoding="utf-8")


def test_file_with_only_known_posts_is_rejected(dirs):
    (dirs["incoming"] / "dup.csv").write_text(HEADER + "1,python,0,Old post\n", encoding="utf-8")
    added, rejected = run_ingest(dirs)
    assert added == [] and "aucun post nouveau" in rejected["dup.csv"][0]


def test_same_name_does_not_overwrite(dirs):
    dirs["added"].mkdir()
    (dirs["added"] / "new.csv").write_text(HEADER, encoding="utf-8")
    (dirs["incoming"] / "new.csv").write_text(HEADER + "2,java,0,New post\n", encoding="utf-8")
    added, _ = run_ingest(dirs)
    assert added[0].name == "new_2.csv"


# ---------------------------------------------------------------- champion contre challenger

@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    """Copie du modèle en service (même nom de dossier) ; une seule valeur de C pour aller vite."""
    out = tmp_path / config.ML_MODEL_DIR.name
    out.mkdir()
    for name in (config.ML_MODEL_FILE, "metadata.json"):
        shutil.copy(config.ML_MODEL_DIR / name, out / name)
    monkeypatch.setattr(config, "ML_C_GRID", [1])
    return out


def history(model_dir):
    with (model_dir / config.HISTORY_FILE).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_worse_challenger_is_rejected(model_dir):
    # challenger entraîné sur les seules données d'origine : moins bon que le modèle en service
    before = (model_dir / config.ML_MODEL_FILE).read_bytes()
    version = read_metadata(model_dir).version
    row = pipeline.retrain(model_dir, files=[config.DATA_PATH])
    assert row["decision"] == "rejeté"
    assert (model_dir / config.ML_MODEL_FILE).read_bytes() == before
    assert read_metadata(model_dir).version == version
    assert history(model_dir)[-1]["decision"] == "rejeté"


def test_forced_challenger_is_promoted(model_dir):
    version = read_metadata(model_dir).version
    row = pipeline.retrain(model_dir, files=[config.DATA_PATH], force=True)
    meta = read_metadata(model_dir)          # toujours valide après réécriture par le pipeline
    assert row["decision"] == "promu (forcé)" and meta.version == version + 1
    assert {"f1_macro", "accuracy", "top3_accuracy"} <= set(meta.metrics)
    assert meta.trained_on.files == [config.DATA_PATH.name]
    assert meta.trained_on.n_train > 0 and meta.trained_on.date
    [label] = joblib.load(model_dir / config.ML_MODEL_FILE).predict(["How to parse JSON in Python?"])
    assert meta.labels[label] == "python"
    assert history(model_dir)[-1]["version"] == str(version + 1)
