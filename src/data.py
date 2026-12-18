"""Préparation des données : chargement des CSV, tag principal, top 20 des tags, découpe train / val / test.

Deux sources de posts :
- `data/stackoverflow_posts.csv` : les données d'origine du POC ;
- `data/added/*.csv` : les fichiers ajoutés ensuite (déposés dans `data/incoming/`, validés par le pipeline).

Tous ont le même format : une ligne par couple (post, tag), avec au moins les colonnes REQUIRED_COLUMNS.
"""
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ADDED_DIR, DATA_PATH, SEED, TEST_SIZE, TOP_K, VAL_SIZE

REQUIRED_COLUMNS = ["post_id", "tag_name", "tag_position", "title"]


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Charge le CSV brut : une ligne par couple (post, tag).

    `keep_default_na=False` : `null` et `nan` sont de vrais tags Stack Overflow, pas des valeurs manquantes.
    """
    return pd.read_csv(path, keep_default_na=False)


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
    return label_posts(primary, top_tags), top_tags


def label_posts(primary: pd.DataFrame, top_tags: list[str]) -> pd.DataFrame:
    """Garde les posts dont le tag principal est dans `top_tags` et ajoute `label` (son indice dans la liste)."""
    df = primary[primary.primary_tag.isin(top_tags)].reset_index(drop=True)
    df["label"] = df.primary_tag.map({tag: i for i, tag in enumerate(top_tags)})
    return df


def split(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpe stratifiée train / val / test (70 / 15 / 15)."""
    train_df, test_df = train_test_split(df, test_size=TEST_SIZE, stratify=df.label, random_state=seed)
    train_df, val_df = train_test_split(train_df, test_size=VAL_SIZE / (1 - TEST_SIZE),
                                        stratify=train_df.label, random_state=seed)
    return train_df, val_df, test_df


def load_dataset(path: Path = DATA_PATH):
    """Données d'origine seules (comme dans le notebook) : renvoie (train_df, val_df, test_df, top_tags)."""
    df, top_tags = keep_top_tags(primary_tags(load_raw(path)))
    return (*split(df), top_tags)


# ---------------------------------------------------------------- fichiers ajoutés

def validate(raw: pd.DataFrame) -> list[str]:
    """Les problèmes d'un CSV déposé (liste vide s'il est utilisable)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        return [f"colonnes manquantes : {', '.join(missing)} (attendues : {', '.join(REQUIRED_COLUMNS)})"]
    problems = []
    if raw.empty:
        problems.append("le fichier ne contient aucune ligne")
    for col in ("post_id", "tag_position"):
        values = pd.to_numeric(raw[col], errors="coerce")
        if values.isna().any() or (values < 0).any() or (values % 1 != 0).any():
            problems.append(f"`{col}` doit être un entier positif sur toutes les lignes")
    for col in ("tag_name", "title"):
        if raw[col].isna().any() or (raw[col].astype(str).str.strip() == "").any():
            problems.append(f"`{col}` est vide sur certaines lignes")
    if not problems and raw.groupby("post_id").title.nunique().max() > 1:
        problems.append("un même `post_id` a plusieurs titres différents")
    return problems


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Format commun à tous les fichiers ajoutés : colonnes REQUIRED_COLUMNS, types entiers, sans doublons."""
    df = raw[REQUIRED_COLUMNS].copy()
    df["post_id"] = df.post_id.astype("int64")
    df["tag_position"] = df.tag_position.astype("int64")
    df["tag_name"] = df.tag_name.astype(str).str.strip()
    df["title"] = df.title.astype(str).str.strip()
    return df.drop_duplicates(["post_id", "tag_name"]).sort_values(["post_id", "tag_position"]).reset_index(drop=True)


def data_files(added_dir: Path = ADDED_DIR, base: Path = DATA_PATH) -> list[Path]:
    """Les CSV utilisés à l'entraînement : les données d'origine, puis les fichiers ajoutés par ordre de nom."""
    return [base, *sorted(added_dir.glob("*.csv"))]


def load_all(files: list[Path] | None = None) -> pd.DataFrame:
    """Une ligne par post (titre, tag principal) sur tous les fichiers, avec la colonne `source` (nom du fichier).

    Un post présent dans plusieurs fichiers est gardé tel qu'il est dans le premier.
    """
    frames = []
    for path in files or data_files():
        raw = load_raw(path)
        frames.append(primary_tags(raw[REQUIRED_COLUMNS]).assign(source=path.name))
    posts = pd.concat(frames, ignore_index=True)
    return posts.drop_duplicates("post_id", keep="first").reset_index(drop=True)


def hash_split(post_ids: pd.Series, test_size: float = TEST_SIZE, val_size: float = VAL_SIZE) -> pd.Series:
    """Jeu ("train", "val" ou "test") d'un post ajouté, tiré de son post_id : il ne change jamais.

    Un post reste dans le même jeu quand d'autres données arrivent, donc un modèle n'est jamais
    évalué sur des posts qui ont servi à entraîner le modèle précédent.
    """
    def bucket(post_id) -> str:
        h = int(hashlib.md5(str(int(post_id)).encode()).hexdigest(), 16) % 100
        return "test" if h < test_size * 100 else "val" if h < (test_size + val_size) * 100 else "train"
    return post_ids.map(bucket)


def load_full_dataset(top_tags: list[str], files: list[Path] | None = None, base_name: str = DATA_PATH.name):
    """Toutes les données, avec les tags fixés : renvoie (train_df, val_df, test_df).

    Les posts d'origine gardent la découpe stratifiée du POC (identique à `load_dataset`),
    les posts ajoutés sont répartis par `hash_split`. Chaque jeu garde la colonne `source`.
    """
    df = label_posts(load_all(files), top_tags)
    base, added = df[df.source == base_name], df[df.source != base_name]
    sets = split(base)
    if added.empty:
        return sets
    which = hash_split(added.post_id)
    return tuple(pd.concat([s, added[which == name]]) for s, name in zip(sets, ("train", "val", "test"), strict=True))
