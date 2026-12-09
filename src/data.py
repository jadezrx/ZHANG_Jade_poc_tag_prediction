"""Préparation des données : chargement du CSV, tag principal, top 20 des tags, découpe train / val / test."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PATH, SEED, TEST_SIZE, TOP_K, VAL_SIZE


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Charge le CSV brut : une ligne par couple (post, tag)."""
    return pd.read_csv(path)


def primary_tags(raw: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par post : son titre et son tag principal (le tag de plus petite position)."""
    return (raw.sort_values(["post_id", "tag_position"])
               .groupby("post_id", as_index=False).first()[["post_id", "title", "tag_name"]]
               .rename(columns={"tag_name": "primary_tag"}))


def keep_top_tags(primary: pd.DataFrame, k: int = TOP_K) -> tuple[pd.DataFrame, list[str]]:
    """Garde les posts dont le tag principal est parmi les k plus fréquents.

    Renvoie les posts conservés, avec une colonne `label` (indice du tag dans `top_tags`),
    et la liste `top_tags` triée par fréquence décroissante : c'est l'ordre des classes des modèles.
    Les égalités sont départagées par ordre alphabétique (sinon l'ordre dépend de la version de pandas :
    `wpf` et `sql-server` ont tous les deux 52 posts).
    """
    counts = primary.primary_tag.value_counts().rename_axis("tag").reset_index(name="n")
    top_tags = counts.sort_values(["n", "tag"], ascending=[False, True]).tag[:k].tolist()
    df = primary[primary.primary_tag.isin(top_tags)].reset_index(drop=True)
    df["label"] = df.primary_tag.map({tag: i for i, tag in enumerate(top_tags)})
    return df, top_tags


def split(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpe stratifiée train / val / test (70 / 15 / 15)."""
    train_df, test_df = train_test_split(df, test_size=TEST_SIZE, stratify=df.label, random_state=seed)
    train_df, val_df = train_test_split(train_df, test_size=VAL_SIZE / (1 - TEST_SIZE),
                                        stratify=train_df.label, random_state=seed)
    return train_df, val_df, test_df


def load_dataset(path: Path = DATA_PATH):
    """Tout l'enchaînement : renvoie (train_df, val_df, test_df, top_tags)."""
    df, top_tags = keep_top_tags(primary_tags(load_raw(path)))
    return (*split(df), top_tags)
