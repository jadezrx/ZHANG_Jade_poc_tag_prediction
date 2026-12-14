"""Configuration du projet : chemins, noms des modèles livrés et hyperparamètres (les mêmes que dans le notebook)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "stackoverflow_posts.csv"   # données d'origine du POC
INCOMING_DIR = ROOT / "data" / "incoming"              # dépôt : les nouveaux CSV arrivent ici
ADDED_DIR = ROOT / "data" / "added"                    # CSV validés par le pipeline, utilisés à l'entraînement
MODELS_DIR = ROOT / "models"

# Noms des fichiers livrés dans models/
ML_MODEL_FILE = "ZHANG_Jade_ml_model.joblib"
BERT_MODEL_DIR = "ZHANG_Jade_bert_model"
TOP_TAGS_FILE = "top_tags.json"
CHECKPOINTS_DIR = "checkpoints"
METADATA_FILE = "metadata.json"     # version, date, données et scores du modèle ML en service
HISTORY_FILE = "history.csv"        # une ligne par exécution du pipeline (champion contre challenger)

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
