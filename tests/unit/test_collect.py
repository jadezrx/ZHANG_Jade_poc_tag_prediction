# White box : conversion du dump Stack Overflow au format du projet.
"""Collecte : lecture du dump parquet (remplacé ici par un fichier local) et mise au format du projet."""
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import collect


def test_to_rows_keeps_tag_order():
    questions = pd.DataFrame({"Id": [5], "Title": [" Sort a dict "], "Tags": [["python", "dictionary"]]})
    rows = collect.to_rows(questions)
    assert rows.values.tolist() == [[5, "python", 0, "Sort a dict"], [5, "dictionary", 1, "Sort a dict"]]


class LocalFS:
    """Remplace HfFileSystem : chaque fichier du dump est un fichier local."""
    def __init__(self, files):
        self.files = files

    def open(self, path):
        return open(self.files[path], "rb")


def test_fetch_questions_after_id(tmp_path, monkeypatch):
    table = pa.table({
        "Id": [1, 2, 3, 4, 5, 6],
        "PostTypeId": [1, 1, 2, 1, 1, 1],                 # 3 est une réponse
        "Title": ["a", "b", None, "d", "e", "f"],
        "Tags": [["x"], ["y"], None, ["z"], ["w"], ["v"]],
    })
    path = tmp_path / "shard.parquet"
    pq.write_table(table, path, row_group_size=2)
    monkeypatch.setattr(collect, "N_SHARDS", 1)
    out = collect.fetch_questions(after=1, n=3, fs=LocalFS({collect.shard_path(0): path}))
    assert out.Id.tolist() == [2, 4, 5]


def test_last_known_post_id(tmp_path):
    for name, ids in (("a.csv", [3, 9]), ("b.csv", [12])):
        pd.DataFrame({"post_id": ids}).to_csv(tmp_path / name, index=False)
    assert collect.last_known_post_id(list(tmp_path.glob("*.csv"))) == 12
