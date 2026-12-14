"""Collecte de nouvelles questions Stack Overflow, déposées dans data/incoming/ pour le pipeline.

Source : le dump public de Stack Overflow publié sur Hugging Face (dataset mikex86/stackoverflow-posts,
licence CC BY-SA). Les fichiers parquet sont triés par Id : on lit à distance seulement les colonnes utiles
(Id, PostTypeId, Title, Tags), pas le corps des posts.

On prend les N questions qui suivent le plus grand post_id déjà connu : chaque collecte apporte des posts
plus récents, comme s'ils venaient d'être publiés. Le résultat est reproductible.

Depuis la racine du projet :
    python -m src.collect               # 20 000 questions après le dernier post_id connu
    python -m src.collect --n 5000
"""
import argparse
from pathlib import Path

import pandas as pd

from src.config import ADDED_DIR, DATA_PATH, INCOMING_DIR

DUMP_REPO = "datasets/mikex86/stackoverflow-posts"
N_SHARDS = 59
COLUMNS = ["Id", "PostTypeId", "Title", "Tags"]


def shard_path(i: int) -> str:
    return f"{DUMP_REPO}/stackoverflow-posts-{i:05d}-of-{N_SHARDS - 1:05d}.parquet"


def last_known_post_id(files: list[Path] | None = None) -> int:
    """Le plus grand post_id des données d'origine, des fichiers ajoutés et de ceux en attente."""
    files = files or [DATA_PATH, *ADDED_DIR.glob("*.csv"), *INCOMING_DIR.glob("*.csv")]
    return max(int(pd.read_csv(f, usecols=["post_id"]).post_id.max()) for f in files)


def fetch_questions(after: int, n: int, fs=None) -> pd.DataFrame:
    """Les n premières questions (PostTypeId 1) dont l'Id est > after : colonnes Id, Title, Tags."""
    import pyarrow.parquet as pq
    if fs is None:
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()

    parts, total = [], 0
    for i in range(N_SHARDS):
        pf = pq.ParquetFile(fs.open(shard_path(i)))
        id_col = pf.schema_arrow.get_field_index("Id")
        for rg in range(pf.metadata.num_row_groups):
            if pf.metadata.row_group(rg).column(id_col).statistics.max <= after:
                continue                     # tout le groupe est déjà connu : on ne le télécharge pas
            df = pf.read_row_group(rg, columns=COLUMNS).to_pandas()
            df = df[(df.Id > after) & (df.PostTypeId == 1) & df.Title.notna() & df.Tags.notna()]
            parts.append(df[["Id", "Title", "Tags"]])
            total += len(df)
            print(f"  fichier {i}, groupe {rg} : {len(df)} questions (total {total})")
            if total >= n:
                return pd.concat(parts).sort_values("Id").head(n).reset_index(drop=True)
    return pd.concat(parts).sort_values("Id").reset_index(drop=True) if parts else pd.DataFrame(columns=COLUMNS)


def to_rows(questions: pd.DataFrame) -> pd.DataFrame:
    """Format des CSV du projet : une ligne par couple (post, tag), tag_position = rang du tag dans le post."""
    rows = [(int(q.Id), tag, pos, q.Title.strip())
            for q in questions.itertuples() for pos, tag in enumerate(q.Tags)]
    return pd.DataFrame(rows, columns=["post_id", "tag_name", "tag_position", "title"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Collecte de nouvelles questions dans data/incoming/.")
    parser.add_argument("--n", type=int, default=20_000, help="nombre de questions (défaut : 20 000)")
    parser.add_argument("--after", type=int, help="post_id de départ (défaut : le plus grand déjà connu)")
    parser.add_argument("--out-dir", type=Path, default=INCOMING_DIR)
    args = parser.parse_args(argv)

    after = args.after if args.after is not None else last_known_post_id()
    print(f"Collecte de {args.n} questions après le post {after}")
    rows = to_rows(fetch_questions(after, args.n))
    if rows.empty:
        print("Aucune nouvelle question.")
        return None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"so_{rows.post_id.min()}_{rows.post_id.max()}.csv"
    rows.to_csv(out, index=False, lineterminator="\n")
    print(f"{rows.post_id.nunique()} questions, {len(rows)} lignes -> {out}")
    return out


if __name__ == "__main__":
    main()
