"""Point d'entrée : python train.py --dataset <csv> --config configs/<config>.yaml (voir src/trainer.py)."""
import sys

from src.trainer import main

if __name__ == "__main__":
    sys.exit(main())
