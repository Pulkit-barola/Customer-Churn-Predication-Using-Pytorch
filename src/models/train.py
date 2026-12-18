"""Training pipeline for PyTorch ChurnMLP and scikit-learn baseline models."""

import json
import random
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn

from src.config import (
    LOGREG_MODEL_PATH,
    PLOTS_DIR,
    PYTORCH_MODEL_PATH,
    RAW_CSV_PATH,
    REPORTS_DIR,
    RF_MODEL_PATH,
    TrainingConfig,
    ensure_directories,
)
from src.data.download import download_telco_dataset
from src.data.preprocess import PreparedData, prepare_datasets
from src.exceptions import ModelTrainingError
from src.logger import get_logger
from src.models.churn_net import ChurnMLP
from src.models.dataset import create_dataloaders

logger = get_logger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _evaluate_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Compute average loss and ROC-AUC on a DataLoader."""
    model.eval()
    total_loss = 0.0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            total_loss += loss.item() * X_batch.size(0)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            all_probs.append(probs)
            all_targets.append(y_batch.cpu().numpy().ravel())

    avg_loss = total_loss / max(len(loader.dataset), 1)
    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    auc = float(roc_auc_score(y_true, y_prob))
    return avg_loss, auc


def train_pytorch_model(
    data: PreparedData,
    config: TrainingConfig = TrainingConfig(),
    model_path: Path = PYTORCH_MODEL_PATH,
    plots_dir: Path = PLOTS_DIR,
) -> dict[str, Any]:
    """Train ChurnMLP with BCEWithLogitsLoss(pos_weight), AdamW, and early stopping."""
    try:
        set_seed(config.random_seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Training PyTorch ChurnMLP on device: %s", device)

        train_loader, val_loader, _ = create_dataloaders(
            data.X_train,
            data.y_train,
            data.X_val,
            data.y_val,
            data.X_test,
            data.y_test,
            batch_size=config.batch_size,
        )

        input_dim = data.X_train.shape[1]
        model = ChurnMLP(
            input_dim=input_dim,
            hidden_dims=config.hidden_dims,
            dropout_rate=config.dropout_rate,
        ).to(device)

        pos_weight_tensor = torch.tensor([data.pos_weight], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=4
        )

        best_val_auc = -1.0
        patience_counter = 0
        history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_auc": [],
        }

        for epoch in range(1, config.epochs + 1):
            model.train()
            running_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                optimizer.zero_grad()
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                running_loss += loss.item() * X_batch.size(0)

            train_loss = running_loss / max(len(train_loader.dataset), 1)
            val_loss, val_auc = _evaluate_loader(model, val_loader, criterion, device)
            scheduler.step(val_auc)

            history["train_loss"].append(round(train_loss, 5))
            history["val_loss"].append(round(val_loss, 5))
            history["val_auc"].append(round(val_auc, 5))

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "input_dim": input_dim,
                        "hidden_dims": config.hidden_dims,
                        "dropout_rate": config.dropout_rate,
                        "feature_names": data.feature_names,
                        "best_val_auc": best_val_auc,
                    },
                    model_path,
                )
            else:
                patience_counter += 1

            if epoch % 5 == 0 or epoch == 1:
                logger.info(
                    "Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f | val_auc=%.4f",
                    epoch,
                    config.epochs,
                    train_loss,
                    val_loss,
                    val_auc,
                )

            if patience_counter >= config.early_stopping_patience:
                logger.info("Early stopping triggered at epoch %d (best val_auc=%.4f)", epoch, best_val_auc)
                break

        # Plot training curves
        epochs_range = range(1, len(history["train_loss"]) + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        ax1.plot(epochs_range, history["train_loss"], label="Train Loss")
        ax1.plot(epochs_range, history["val_loss"], label="Validation Loss")
        ax1.set_title("PyTorch ChurnMLP Loss Curve")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("BCEWithLogitsLoss")
        ax1.legend()

        ax2.plot(epochs_range, history["val_auc"], color="green", label="Validation ROC-AUC")
        ax2.set_title("PyTorch ChurnMLP Validation ROC-AUC")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("ROC-AUC")
        ax2.legend()

        fig.tight_layout()
        fig.savefig(plots_dir / "pytorch_training_curves.png", dpi=150)
        plt.close(fig)

        return {"best_val_auc": round(best_val_auc, 4), "history": history}
    except Exception as exc:
        logger.exception("PyTorch training failed")
        raise ModelTrainingError(f"PyTorch training failed: {exc}") from exc


def train_baselines(
    data: PreparedData,
    config: TrainingConfig = TrainingConfig(),
    logreg_path: Path = LOGREG_MODEL_PATH,
    rf_path: Path = RF_MODEL_PATH,
) -> tuple[LogisticRegression, RandomForestClassifier]:
    """Train Logistic Regression and Random Forest baselines with class_weight='balanced'."""
    try:
        X_train_full = np.vstack([data.X_train, data.X_val])
        y_train_full = np.concatenate([data.y_train, data.y_val])

        logreg = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=config.random_seed,
        )
        logreg.fit(X_train_full, y_train_full)
        joblib.dump(logreg, logreg_path)
        logger.info("Saved Logistic Regression baseline to %s", logreg_path)

        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=config.random_seed,
            n_jobs=-1,
        )
        rf.fit(X_train_full, y_train_full)
        joblib.dump(rf, rf_path)
        logger.info("Saved Random Forest baseline to %s", rf_path)

        return logreg, rf
    except Exception as exc:
        logger.exception("Baseline model training failed")
        raise ModelTrainingError(f"Baseline training failed: {exc}") from exc


def run_training_pipeline(config: TrainingConfig = TrainingConfig()) -> dict[str, Any]:
    """End-to-end training orchestrator: download -> preprocess -> train PyTorch & baselines."""
    ensure_directories()
    if not RAW_CSV_PATH.exists():
        download_telco_dataset(output_path=RAW_CSV_PATH)

    data = prepare_datasets(csv_path=RAW_CSV_PATH, config=config)
    pytorch_summary = train_pytorch_model(data, config=config)
    train_baselines(data, config=config)

    summary_path = REPORTS_DIR / "training_history.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(pytorch_summary, f, indent=2)
    logger.info("Training pipeline completed successfully.")
    return pytorch_summary


if __name__ == "__main__":
    run_training_pipeline()
