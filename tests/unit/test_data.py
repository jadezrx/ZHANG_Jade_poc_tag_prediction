# White box : fonctions de préparation des données (tag principal, top 20, découpe, validation des CSV).
import pandas as pd
import pytest

from src.config import ML_MODEL_DIR, TOP_K
from src.data import keep_top_tags, load_dataset, primary_tags, split
from src.metadata import read_metadata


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
    assert top_tags == read_metadata(ML_MODEL_DIR).labels


# ---------------------------------------------------------------- fichiers ajoutés

from src.config import DATA_PATH                                         # noqa: E402
from src.data import clean, data_files, hash_split, load_full_dataset, load_raw, validate  # noqa: E402

GOOD = make_raw([(10, "How to sort a list?", "python", 0), (10, "How to sort a list?", "list", 1)])


def test_validate_accepts_good_file():
    assert validate(GOOD) == []


@pytest.mark.parametrize("bad, message", [
    (GOOD.drop(columns="title"), "colonnes manquantes"),
    (GOOD.assign(title=["", ""]), "`title` est vide"),
    (GOOD.assign(tag_position=[0, -1]), "`tag_position`"),
    (GOOD.assign(post_id=["10", "abc"]), "`post_id`"),
    (GOOD.assign(title=["a", "b"]), "plusieurs titres"),
    (GOOD.iloc[0:0], "aucune ligne"),
])
def test_validate_rejects(bad, message):
    problems = validate(bad)
    assert any(message in p for p in problems), problems


def test_null_tag_is_not_missing(tmp_path):
    # `null` est un vrai tag Stack Overflow : il ne doit pas devenir une valeur manquante
    path = tmp_path / "posts.csv"
    path.write_text("post_id,tag_name,tag_position,title\n1,null,0,Check for null\n", encoding="utf-8")
    raw = load_raw(path)
    assert validate(raw) == []
    assert raw.tag_name.tolist() == ["null"]


def test_clean_keeps_required_columns_and_drops_duplicates():
    raw = pd.concat([GOOD, GOOD]).assign(extra=1)
    out = clean(raw)
    assert out.columns.tolist() == ["post_id", "tag_name", "tag_position", "title"]
    assert len(out) == 2


def test_hash_split_is_stable_and_balanced():
    ids = pd.Series(range(20_000))
    which = hash_split(ids)
    assert which.equals(hash_split(ids))
    share = which.value_counts(normalize=True)
    assert share["test"] == pytest.approx(0.15, abs=0.01)
    assert share["val"] == pytest.approx(0.15, abs=0.01)


def test_full_dataset_without_added_files_is_the_original_split(dataset):
    *sets, top_tags = dataset
    full = load_full_dataset(top_tags, files=[DATA_PATH])
    for a, b in zip(sets, full):
        assert a.post_id.tolist() == b.post_id.tolist()


def test_full_dataset_with_added_file(tmp_path, dataset):
    *sets, top_tags = dataset
    rows = [(10_000_000 + i, f"title {i}", top_tags[i % len(top_tags)], 0) for i in range(400)]
    rows.append((int(sets[0].post_id.iloc[0]), "déjà connu, autre titre", "python", 0))   # doublon ignoré
    added = tmp_path / "added"
    added.mkdir()
    make_raw(rows).to_csv(added / "new.csv", index=False)

    full = load_full_dataset(top_tags, files=data_files(added))
    ids = [set(d.post_id) for d in full]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    for orig, new in zip(sets, full):                      # les posts d'origine restent dans leur jeu
        assert set(orig.post_id) <= set(new.post_id)
    assert sum(len(d) for d in full) == sum(len(d) for d in sets) + 400
