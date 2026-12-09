"""Configuration du projet : chemins, noms des modèles livrés et hyperparamètres (les mêmes que dans le notebook)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "stackoverflow_posts.csv"
MODELS_DIR = ROOT / "models"

# Noms des fichiers livrés dans models/
ML_MODEL_FILE = "ZHANG_Jade_ml_model.joblib"
BERT_MODEL_DIR = "ZHANG_Jade_bert_model"
TOP_TAGS_FILE = "top_tags.json"
CHECKPOINTS_DIR = "checkpoints"

# Données
TOP_K = 20                    # nombre de tags principaux conservés
SEED = 42
TEST_SIZE, VAL_SIZE = 0.15, 0.15

# Modèle ML : TF-IDF + régression logistique (C choisi sur la validation)
ML_C_GRID = [1, 3, 10, 30]

# Modèle DL : fine-tuning de BERT
BERT_BASE = "bert-base-uncased"
MAX_LEN = 32
EPOCHS = 10
LR = 5e-5
BATCH_SIZE = 32
PATIENCE = 4                  # arrêt précoce : epochs sans amélioration du F1 macro en validation
