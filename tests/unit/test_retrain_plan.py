# White box : src/retrain_plan.py et dataset_files, sur un faux dépôt (configs et CSV dans tmp_path).
"""Quel push réentraîne quoi : config modifiée, dataset modifié, CSV Stack Overflow déposé."""
import pytest
import yaml

from src import retrain_plan
from src.config import CONFIGS_DIR
from src.retrain_plan import explicit_plan, make_plan
from src.train_config import ConfigError, dataset_files, load_config


@pytest.fixture
def repo(tmp_path):
    """Un dépôt minimal : deux configs livrées (tabulaire et MiniLM), le dataset de chacune pointant dans data/."""
    (tmp_path / "configs").mkdir()
    for source, dataset in [("example_tabular.yaml", "data/datasets/prof.csv"),
                            ("stackoverflow_minilm.yaml", ["data/so.csv", "data/added/*.csv"])]:
        data = yaml.safe_load((CONFIGS_DIR / source).read_text(encoding="utf-8"))
        data["dataset"] = dataset
        (tmp_path / "configs" / source).write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    (tmp_path / "data" / "added").mkdir(parents=True)
    for name in ["so.csv", "added/b.csv", "added/a.csv"]:
        (tmp_path / "data" / name).write_text("x\n", encoding="utf-8")
    return tmp_path


def plan(repo, *changed):
    return make_plan(list(changed), repo / "configs", repo)


def test_changed_config_is_retrained(repo):
    p = plan(repo, "configs/example_tabular.yaml", "README.md")
    assert p.configs == ["configs/example_tabular.yaml"]
    assert p.names == ["churn_example"]
    assert (p.pipeline, p.torch) == (False, False)


def test_changed_dataset_retrains_its_config(repo):
    assert plan(repo, "data/datasets/prof.csv").configs == ["configs/example_tabular.yaml"]
    p = plan(repo, "data/added/a.csv")              # motif data/added/*.csv de la config MiniLM
    assert p.configs == ["configs/stackoverflow_minilm.yaml"]
    assert p.torch


def test_incoming_csv_runs_the_pipeline_only(repo):
    p = plan(repo, "data/incoming/new_posts.csv", "data/incoming/notes.txt")
    assert p.configs == []
    assert p.pipeline


def test_unrelated_push_does_nothing(repo):
    p = plan(repo, "app/theme.py", "docs/workflow.md")
    assert (p.configs, p.pipeline, p.torch) == ([], False, False)


def test_windows_paths_are_accepted(repo):
    assert plan(repo, "configs\\example_tabular.yaml\r").configs == ["configs/example_tabular.yaml"]


def test_invalid_config_stops_the_plan(repo):
    (repo / "configs" / "broken.yaml").write_text("name: broken\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="broken.yaml"):
        plan(repo, "configs/broken.yaml")


def test_explicit_plan_skips_the_pipeline(repo):
    p = explicit_plan([repo / "configs" / "stackoverflow_minilm.yaml"])
    assert p.configs == [(repo / "configs" / "stackoverflow_minilm.yaml").as_posix()]
    assert p.names == ["tags_minilm"]
    assert (p.torch, p.pipeline) == (True, False)


def test_main_writes_github_output(repo, tmp_path, monkeypatch, capsys):
    output = tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.chdir(repo)
    assert retrain_plan.main(["--config", "configs/example_tabular.yaml"]) == 0
    assert output.read_text(encoding="utf-8").splitlines() == [
        "jobs=configs/example_tabular.yaml=churn_example", "pipeline=false", "torch=false"]
    assert retrain_plan.main(["--config", str(repo / "missing.yaml")]) == 2
    assert "introuvable" in capsys.readouterr().err


def test_dataset_files_keeps_order_and_expands_patterns(repo):
    cfg = load_config(repo / "configs" / "stackoverflow_minilm.yaml")
    assert [f.relative_to(repo).as_posix() for f in dataset_files(cfg, repo)] == [
        "data/so.csv", "data/added/a.csv", "data/added/b.csv"]       # données d'origine d'abord


def test_dataset_files_keeps_missing_plain_paths(repo):
    cfg = load_config(repo / "configs" / "example_tabular.yaml")
    assert dataset_files(cfg, repo) == [repo / "data" / "datasets" / "prof.csv"]    # train.py dira qu'il manque
    assert dataset_files(cfg.model_copy(update={"dataset": ["data/none/*.csv"]}), repo) == []
