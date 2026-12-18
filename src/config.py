"""Configuration du projet : chemins, noms des modèles livrés et hyperparamètres (les mêmes que dans le notebook)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "stackoverflow_posts.csv"   # données d'origine du POC
INCOMING_DIR = ROOT / "data" / "incoming"              # dépôt : les nouveaux CSV arrivent ici
ADDED_DIR = ROOT / "data" / "added"                    # CSV validés par le pipeline, utilisés à l'entraînement
MODELS_DIR = ROOT / "models"
CONFIGS_DIR = ROOT / "configs"                         # configs d'entraînement (train.py, evaluate.py)

# Un dossier par modèle dans models/ : le fichier du modèle et son metadata.json (voir src/metadata.py)
ML_MODEL_DIR = MODELS_DIR / "tags_tfidf"      # modèle ML en service, réentraîné par le pipeline
BERT_MODEL_DIR = MODELS_DIR / "tags_bert"     # BERT du notebook (torch : en local seulement)
ML_MODEL_FILE = "model.joblib"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"  # checkpoints de BERT (ignorés par git)
ML_CONFIG = CONFIGS_DIR / "stackoverflow_tfidf.yaml"  # sa config (porte qualité du pipeline)
HISTORY_FILE = "history.csv"        # dans le dossier du modèle ML : une ligne par exécution du pipeline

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
