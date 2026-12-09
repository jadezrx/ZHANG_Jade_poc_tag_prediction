import json

import pandas as pd
import pytest

from src.config import MODELS_DIR, TOP_K, TOP_TAGS_FILE
from src.data import keep_top_tags, load_dataset, primary_tags, split


def make_raw(rows):
    return pd.DataFrame(rows, columns=["post_id", "title", "tag_name", "tag_position"])


# ---------------------------------------------------------------- tag principal

def test_primary_tag_is_smallest_position():
    raw = make_raw([
        (1, "t1", "java", 1),
        (1, "t1", "python", 0),
        (1, "t1", "pandas", 2),
    ])
    assert primary_tags(raw).primary_tag.tolist() == ["python"]


def test_primary_tag_without_position_zero():
    # certains posts n'ont pas de tag en position 0 : on prend la plus petite position
    raw = make_raw([(1, "t1", "css", 3), (1, "t1", "html", 2)])
    assert primary_tags(raw).primary_tag.tolist() == ["html"]


def test_one_row_per_post():
    raw = make_raw([
        (1, "t1", "python", 0), (1, "t1", "pandas", 1),
        (2, "t2", "java", 0),
    ])
    primary = primary_tags(raw)
    assert primary.post_id.tolist() == [1, 2]
    assert primary.title.tolist() == ["t1", "t2"]


# ---------------------------------------------------------------- top k

def test_keep_top_tags():
    primary = pd.DataFrame({
        "post_id": range(6),
        "title": [f"t{i}" for i in range(6)],
        "primary_tag": ["python", "python", "python", "java", "java", "rare"],
    })
    df, top_tags = keep_top_tags(primary, k=2)
    assert top_tags == ["python", "java"]            # triés par fréquence décroissante
    assert "rare" not in df.primary_tag.values
    assert (df.label == df.primary_tag.map(top_tags.index)).all()   # label = indice dans top_tags


# ---------------------------------------------------------------- découpe (sur les vraies données)

@pytest.fixture(scope="module")
def dataset():
    return load_dataset()


def test_split_sizes(dataset):
    train_df, val_df, test_df, _ = dataset
    n = len(train_df) + len(val_df) + len(test_df)
    assert len(test_df) / n == pytest.approx(0.15, abs=0.01)
    assert len(val_df) / n == pytest.approx(0.15, abs=0.01)


def test_split_is_disjoint(dataset):
    train_df, val_df, test_df, _ = dataset
    ids = [set(d.post_id) for d in (train_df, val_df, test_df)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_split_is_stratified(dataset):
    train_df, val_df, test_df, _ = dataset
    # chaque tag est présent dans chaque jeu, avec à peu près la même proportion
    for d in (val_df, test_df):
        assert d.label.nunique() == TOP_K
        diff = (d.label.value_counts(normalize=True) - train_df.label.value_counts(normalize=True)).abs()
        assert diff.max() < 0.02


def test_split_is_reproducible(dataset):
    train_df, _, test_df, _ = dataset
    train2, _, test2, _ = load_dataset()
    assert train_df.post_id.tolist() == train2.post_id.tolist()
    assert test_df.post_id.tolist() == test2.post_id.tolist()


def test_top_tags_match_delivered_model(dataset):
    # l'ordre des classes doit être celui avec lequel le modèle livré a été entraîné
    *_, top_tags = dataset
    assert top_tags == json.loads((MODELS_DIR / TOP_TAGS_FILE).read_text())
