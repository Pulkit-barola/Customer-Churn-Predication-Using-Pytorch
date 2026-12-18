"""Central configuration for the Customer Churn Prediction System."""

from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
LOGS_DIR = ROOT_DIR / "logs"
DB_PATH = ARTIFACTS_DIR / "churn_predictions.db"

RAW_CSV_PATH = RAW_DATA_DIR / "telco_customer_churn.csv"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
PYTORCH_MODEL_PATH = MODELS_DIR / "churn_mlp.pt"
LOGREG_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"
RF_MODEL_PATH = MODELS_DIR / "random_forest.joblib"
EVALUATION_METRICS_PATH = REPORTS_DIR / "evaluation_metrics.json"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"

TELCO_DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and split configuration for model training."""

    random_seed: int = 42
    test_size: float = 0.20
    val_size: float = 0.15  # fraction of train_val set
    batch_size: int = 64
    epochs: int = 60
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    hidden_dims: tuple[int, ...] = (128, 64, 32)
    dropout_rate: float = 0.30
    early_stopping_patience: int = 10


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        ARTIFACTS_DIR,
        PLOTS_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
