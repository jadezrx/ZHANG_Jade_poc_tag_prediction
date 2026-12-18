"""Ce que le workflow Retrain doit réentraîner, d'après les fichiers modifiés par un push.

    git diff --name-only <avant> <après> | python -m src.retrain_plan
    python -m src.retrain_plan --config configs/example_tabular.yaml       # lancement à la main (workflow_dispatch)

Règles (aucune liste de modèles à tenir à jour : tout vient des configs) :
- une config modifiée ou ajoutée (`configs/*.yaml`) est réentraînée ;
- une config dont un CSV du champ `dataset` a changé aussi (ex. : `data/datasets/prof.csv` redéposé) ;
- un CSV déposé dans `data/incoming/` passe par le pipeline Stack Overflow (src/pipeline.py), qui le valide,
  le range dans `data/added/` et réentraîne tags_tfidf (champion contre challenger).

Écrit dans `$GITHUB_OUTPUT` : `jobs` (`<config>=<nom du modèle>` séparés par des espaces : le candidat est écrit
dans build/candidates/<nom>), `pipeline` et `torch` (true/false).
`torch` dit s'il faut installer torch (une config de type BERT est à réentraîner). Code 2 si une config est invalide.
"""
import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from src.config import CONFIGS_DIR, ROOT
from src.train_config import TRANSFORMER_BASES, ConfigError, dataset_files, load_config


@dataclass
class Plan:
    configs: list[str]          # chemins relatifs à la racine, dans l'ordre alphabétique
    names: list[str]            # le nom du modèle de chaque config (dossier models/<name>)
    pipeline: bool              # lancer src.pipeline (nouveaux CSV Stack Overflow)
    torch: bool                 # une des configs est de type BERT


def relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def make_plan(changed: list[str], configs_dir: Path = CONFIGS_DIR, root: Path = ROOT) -> Plan:
    """Le plan d'un push : `changed` = fichiers modifiés, relatifs à la racine du dépôt (sortie de git diff)."""
    changed_set = {c.strip().replace("\\", "/") for c in changed if c.strip()}
    configs, names, torch = [], [], False
    for path in sorted(configs_dir.glob("*.yaml")):
        cfg = load_config(path)             # une config invalide arrête le plan avec un message lisible
        rel = relative(path, root)
        data = {relative(f, root) for f in dataset_files(cfg, root)}
        if rel in changed_set or data & changed_set:
            configs.append(rel)
            names.append(cfg.name)
            torch = torch or cfg.model.base in TRANSFORMER_BASES
    pipeline = any(c.startswith("data/incoming/") and c.endswith(".csv") for c in changed_set)
    return Plan(configs, names, pipeline, torch)


def explicit_plan(config_paths: list[Path]) -> Plan:
    """Le plan d'un lancement à la main : les configs données (chemins gardés tels quels), sans le pipeline."""
    cfgs = [load_config(p) for p in config_paths]
    return Plan([Path(p).as_posix() for p in config_paths], [c.name for c in cfgs], False,
                any(c.model.base in TRANSFORMER_BASES for c in cfgs))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Configs à réentraîner d'après les fichiers modifiés (stdin).")
    parser.add_argument("--config", type=Path, nargs="+", help="configs imposées (stdin ignoré)")
    args = parser.parse_args(argv)
    try:
        plan = explicit_plan(args.config) if args.config else make_plan(sys.stdin.read().splitlines())
    except ConfigError as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 2

    print(f"Configs à réentraîner : {', '.join(plan.configs) or 'aucune'}")
    print(f"Pipeline Stack Overflow (data/incoming/) : {'oui' if plan.pipeline else 'non'}")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a", encoding="utf-8") as f:
            f.write(f"jobs={' '.join(f'{c}={n}' for c, n in zip(plan.configs, plan.names, strict=True))}\n")
            f.write(f"pipeline={str(plan.pipeline).lower()}\ntorch={str(plan.torch).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
