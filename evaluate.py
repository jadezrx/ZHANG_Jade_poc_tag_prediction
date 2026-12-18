"""Point d'entrée : python evaluate.py --candidate <dossier> [--config ...] [--promote] (voir src/evaluation.py)."""
import sys

from src.evaluation import main

if __name__ == "__main__":
    sys.exit(main())
