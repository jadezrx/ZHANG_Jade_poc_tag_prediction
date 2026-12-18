# White box : lecture des configs YAML, input_schema déduit des données, grille de paramètres, préparation.
"""Config d'entraînement : erreurs lisibles, configs livrées valides, schéma complété depuis les données."""
import pandas as pd
import pytest
import yaml

from src.config import CONFIGS_DIR
from src.train_config import ConfigError, TrainConfig, load_config
from src.trainer import DatasetError, build_schema, class_order, label_rows, param_grid, split_sets

TABULAR = {
    "name": "t", "task": "tabular", "target": "y", "model": {"base": "logreg"},
    "inputs": [{"name": "age"}, {"name": "ville"}, {"name": "actif"}, {"name": "taille", "type": "number"}],
}


def config(**changes) -> TrainConfig:
    return TrainConfig.model_validate({**TABULAR, **changes})


def write(tmp_path, data) -> str:
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------- lecture

@pytest.mark.parametrize("path", sorted(CONFIGS_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_delivered_configs_are_valid(path):
    assert load_config(path).name


def test_defaults():
    cfg = config()
    assert cfg.framework == "sklearn" and cfg.split.seed == 42
    assert cfg.quality_gate.metric == "f1_macro" and cfg.quality_gate.tolerance == 0


@pytest.mark.parametrize("changes, message", [
    ({"modle": {"base": "logreg"}}, "modle"),                                    # faute de frappe
    ({"model": {"base": "xgboost"}}, "model.base « xgboost » inconnu"),
    ({"model": {"base": "tfidf_logreg"}}, "sert à la tâche text_classification"),
    ({"target": "age"}, "aussi dans inputs"),
    ({"inputs": [{"name": "a"}, {"name": "a"}]}, "en double"),
    ({"inputs": [{"name": "texte", "type": "text"}]}, "n'accepte pas de champ text"),
    ({"quality_gate": {"metric": "latency_ms"}}, "metric « latency_ms » inconnue"),
    ({"split": {"test_size": 0.45, "val_size": 0.45}}, "sous 0.8"),
    ({"model": {"base": "minilm"}}, "sert à la tâche text_classification"),
])
def test_invalid_config_is_explained(tmp_path, changes, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, {**TABULAR, **changes}))


def test_missing_and_malformed_files(tmp_path):
    with pytest.raises(ConfigError, match="introuvable"):
        load_config(tmp_path / "absent.yaml")
    (tmp_path / "liste.yaml").write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="dictionnaire"):
        load_config(tmp_path / "liste.yaml")


def test_stackoverflow_preprocessing_needs_title_and_primary_tag():
    with pytest.raises(ValueError, match="stackoverflow"):
        TrainConfig.model_validate({**TABULAR, "task": "text_classification", "model": {"base": "tfidf_logreg"},
                                    "inputs": [{"name": "texte"}], "preprocessing": {"stackoverflow": True}})


# ---------------------------------------------------------------- grille de paramètres

def test_param_grid_expands_grids_and_keeps_fixed_values():
    assert param_grid({}) == [{}]
    assert param_grid({"C_grid": [1, 3], "max_iter": 10}) == [{"max_iter": 10, "C": 1}, {"max_iter": 10, "C": 3}]
    assert len(param_grid({"a_grid": [1, 2], "b_grid": [1, 2, 3]})) == 6
    with pytest.raises(ConfigError, match="liste non vide"):
        param_grid({"C_grid": []})


# ---------------------------------------------------------------- préparation et schéma

FRAME = pd.DataFrame({
    "age": [20, 30, 40, 50, 60, 35],
    "ville": ["Paris", "Lyon", "Paris", "Nice", "Lyon", "Paris"],
    "actif": ["oui", "non", "oui", "oui", "non", "oui"],
    "taille": [1.6, 1.7, 1.8, 1.75, 1.65, 1.9],
    "y": ["a", "b", "a", "b", "a", "b"],
})


def test_schema_is_completed_from_data():
    cfg = config(inputs=[{"name": "age"}, {"name": "ville"}, {"name": "actif", "type": "boolean"},
                         {"name": "taille", "type": "number", "maximum": 2.5}])
    df, schema = build_schema(FRAME, cfg)
    age, ville, actif, taille = schema.fields
    assert (age.type, age.minimum, age.maximum, age.default) == ("integer", 20, 60, 38)
    assert (ville.type, ville.choices, ville.default) == ("category", ["Lyon", "Nice", "Paris"], "Paris")
    assert actif.type == "boolean" and df.actif.tolist() == [True, False, True, True, False, True]
    assert taille.maximum == 2.5 and taille.minimum == 1.6          # ce que la config donne est gardé


@pytest.mark.parametrize("inputs, message", [
    ([{"name": "ville", "type": "number"}], "doit être numérique"),
    ([{"name": "taille", "type": "integer"}], "valeurs décimales"),
    ([{"name": "ville", "type": "boolean"}], "booléen"),
    ([{"name": "ville", "choices": ["Paris"]}], "hors de choices"),
])
def test_schema_errors_are_explained(inputs, message):
    with pytest.raises(DatasetError, match=message):
        build_schema(FRAME, config(inputs=inputs))


def test_class_order_by_frequency_then_alphabet():
    assert class_order(pd.Series(["b", "a", "c", "c", "b"])) == ["b", "c", "a"]
    assert class_order(pd.Series(["b", "a", "c", "c", "b"]), k=1) == ["b"]


def test_label_rows_keeps_top_classes_and_rejects_tiny_ones():
    frame = pd.DataFrame({"y": ["a"] * 6 + ["b"] * 5 + ["c"] * 2, "age": range(13)})
    df, labels = label_rows(frame, config(preprocessing={"top_k_classes": 2}))
    assert labels == ["a", "b"] and sorted(df.label.unique()) == [0, 1]
    with pytest.raises(DatasetError, match="moins de 5 lignes"):
        label_rows(frame, config())


# ---------------------------------------------------------------- bases de type BERT (ONNX)

TEXT = {"name": "m", "task": "text_classification", "framework": "onnx", "target": "tag",
        "inputs": [{"name": "title"}], "model": {"base": "minilm"}}


def test_transformer_base_defaults():
    from src.trainer import transformer_params
    cfg = TrainConfig.model_validate(TEXT)
    p = transformer_params(cfg)
    assert p.pretrained == "sentence-transformers/all-MiniLM-L6-v2" and p.max_length == 32 and p.quantize


@pytest.mark.parametrize("changes, message", [
    ({"framework": "sklearn"}, "framework onnx, pas sklearn"),
    ({"model": {"base": "tfidf_logreg"}}, "framework sklearn, pas onnx"),
    ({"model": {"base": "minilm", "params": {"epoch": 3}}}, "epoch"),                     # faute de frappe
    ({"model": {"base": "minilm", "params": {"max_length": 2}}}, "max_length"),
])
def test_transformer_config_errors_are_explained(tmp_path, changes, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, {**TEXT, **changes}))


def test_reference_file_fixes_classes_and_added_posts_are_hash_split():
    # les données d'origine (base.csv) fixent les classes, même si un fichier ajouté en change les fréquences ;
    # elles sont découpées comme dans le pipeline, les posts ajoutés vont dans le jeu donné par hash_split
    from src.data import hash_split
    base = pd.DataFrame({"title": [f"t{i}" for i in range(40)], "tag": ["a"] * 20 + ["b"] * 20,
                         "source": "base.csv", "post_id": range(40)})
    added = pd.DataFrame({"title": [f"n{i}" for i in range(60)], "tag": ["b"] * 30 + ["c"] * 30,
                          "source": "added.csv", "post_id": range(1000, 1060)})
    cfg = TrainConfig.model_validate({**TEXT, "preprocessing": {"top_k_classes": 2}})
    df, labels = label_rows(pd.concat([base, added], ignore_index=True), cfg, reference="base.csv")
    assert labels == ["a", "b"]                             # « c » n'est fréquent que dans le fichier ajouté
    train, val, test = split_sets(df, cfg, reference="base.csv")
    assert len(train) + len(val) + len(test) == len(df)
    expected = hash_split(df[df.source == "added.csv"].post_id)
    for frame, name in ((train, "train"), (val, "val"), (test, "test")):
        ids = set(frame[frame.source == "added.csv"].post_id)
        assert ids == set(expected[expected == name].index.map(df.post_id))
