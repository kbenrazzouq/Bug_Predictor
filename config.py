"""Configuration centrale du projet Bug Predictor."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
MODEL_PATH = MODELS_DIR / "model.joblib"

RANDOM_STATE = 42
TARGET = "defects"

# Seuils de probabilité pour le niveau de risque affiché à l'utilisateur
RISK_LOW_MAX = 0.35      # proba < 0.35  -> risque faible
RISK_MEDIUM_MAX = 0.65   # proba < 0.65  -> risque moyen, sinon élevé

MAX_UPLOAD_MB = 10
MAX_FILES_PER_ANALYSIS = 500
