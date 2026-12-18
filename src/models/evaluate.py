"""Model evaluation and comparison across PyTorch ChurnMLP, Logistic Regression, and Random Forest."""

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch

from src.config import (
    EVALUATION_METRICS_PATH,
    LOGREG_MODEL_PATH,
    PLOTS_DIR,
    PREPROCESSOR_PATH,
    PYTORCH_MODEL_PATH,
    RAW_CSV_PATH,
    RF_MODEL_PATH,
    TrainingConfig,
    ensure_directories,
)
from src.data.preprocess import prepare_datasets
from src.exceptions import ModelTrainingError
from src.logger import get_logger
from src.models.churn_net import ChurnMLP

logger = get_logger(__name__)


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute Precision, Recall, F1, Accuracy, ROC-AUC, and Confusion Matrix."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
    }


def load_pytorch_model(model_path: Path = PYTORCH_MODEL_PATH) -> ChurnMLP:
    """Load saved PyTorch ChurnMLP checkpoint for inference."""
    if not model_path.exists():
        raise ModelTrainingError(f"PyTorch model checkpoint not found at {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = ChurnMLP(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dims=tuple(checkpoint["hidden_dims"]),
        dropout_rate=float(checkpoint["dropout_rate"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def evaluate_all_models(
    config: TrainingConfig = TrainingConfig(),
    metrics_path: Path = EVALUATION_METRICS_PATH,
    plots_dir: Path = PLOTS_DIR,
) -> dict[str, Any]:
    """Evaluate PyTorch ChurnMLP, Logistic Regression, and Random Forest on the test set."""
    ensure_directories()
    data = prepare_datasets(
        csv_path=RAW_CSV_PATH,
        config=config,
        save_preprocessor_path=PREPROCESSOR_PATH,
    )

    pytorch_model = load_pytorch_model(PYTORCH_MODEL_PATH)
    logreg = joblib.load(LOGREG_MODEL_PATH)
    rf = joblib.load(RF_MODEL_PATH)

    with torch.no_grad():
        X_test_tensor = torch.tensor(data.X_test, dtype=torch.float32)
        pt_probs = pytorch_model.predict_proba(X_test_tensor).numpy().ravel()

    lr_probs = logreg.predict_proba(data.X_test)[:, 1]
    rf_probs = rf.predict_proba(data.X_test)[:, 1]

    model_probs = {
        "PyTorch ChurnMLP": pt_probs,
        "Logistic Regression": lr_probs,
        "Random Forest": rf_probs,
    }

    results: dict[str, Any] = {
        "test_samples": int(len(data.y_test)),
        "test_positive_rate": round(float(data.y_test.mean()), 4),
        "models": {},
    }

    # ROC Curves Plot
    fig_roc, ax_roc = plt.subplots(figsize=(7, 5.5))
    # Confusion Matrices Plot
    fig_cm, axes_cm = plt.subplots(1, 3, figsize=(15, 4.5))

    for (name, probs), ax_cm in zip(model_probs.items(), axes_cm):
        metrics = _compute_classification_metrics(data.y_test, probs)
        results["models"][name] = metrics

        fpr, tpr, _ = roc_curve(data.y_test, probs)
        ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {metrics['roc_auc']:.4f})")

        cm = np.array(metrics["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["No Churn", "Churn"],
            yticklabels=["No Churn", "Churn"],
            ax=ax_cm,
        )
        ax_cm.set_title(name)
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, label="Random Chance")
    ax_roc.set_title("ROC Curves — Customer Churn Models")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(plots_dir / "model_roc_curves.png", dpi=150)
    plt.close(fig_roc)

    fig_cm.suptitle("Confusion Matrices (Test Set)", fontsize=13)
    fig_cm.tight_layout()
    fig_cm.savefig(plots_dir / "model_confusion_matrices.png", dpi=150)
    plt.close(fig_cm)

    # Bar chart comparison
    metric_names = ["precision", "recall", "f1_score", "roc_auc"]
    x = np.arange(len(metric_names))
    width = 0.25
    fig_bar, ax_bar = plt.subplots(figsize=(9, 5))
    for idx, name in enumerate(model_probs.keys()):
        vals = [results["models"][name][m] for m in metric_names]
        ax_bar.bar(x + idx * width, vals, width, label=name)
    ax_bar.set_xticks(x + width)
    ax_bar.set_xticklabels(["Precision", "Recall", "F1-Score", "ROC-AUC"])
    ax_bar.set_ylim(0, 1.0)
    ax_bar.set_ylabel("Score")
    ax_bar.set_title("Model Performance Comparison (Test Set)")
    ax_bar.legend()
    fig_bar.tight_layout()
    fig_bar.savefig(plots_dir / "model_comparison_bar.png", dpi=150)
    plt.close(fig_bar)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("Evaluation metrics saved to %s", metrics_path)
    return results


if __name__ == "__main__":
    evaluate_all_models()
