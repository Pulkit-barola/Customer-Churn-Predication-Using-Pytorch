"""Dynamic Auto-PyTorch trainer for arbitrary binary classification CSV datasets."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.exceptions import ModelTrainingError, PreprocessingError
from src.models.churn_net import ChurnMLP
from src.models.dataset import ChurnTabularDataset
from src.models.train import set_seed


@dataclass
class AutoTrainResult:
    """Artifacts and metrics produced by training on a custom CSV."""

    preprocessor: ColumnTransformer
    pytorch_model: ChurnMLP
    logreg_model: LogisticRegression
    rf_model: RandomForestClassifier
    metrics: dict[str, dict[str, Any]]
    train_losses: list[float]
    positive_label: Any
    negative_label: Any
    feature_columns: list[str]
    n_train: int
    n_test: int


def _infer_column_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split DataFrame columns into numeric and categorical lists."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            parsed = pd.to_numeric(df[col], errors="coerce")
            if parsed.notna().mean() >= 0.85:
                df[col] = parsed
                numeric_cols.append(col)
            else:
                categorical_cols.append(col)
    return numeric_cols, categorical_cols


def train_on_custom_dataframe(
    df: pd.DataFrame,
    target_col: str,
    drop_cols: list[str] | None = None,
    epochs: int = 25,
    random_seed: int = 42,
) -> AutoTrainResult:
    """Train PyTorch ChurnMLP, Logistic Regression, and Random Forest on any binary CSV."""
    set_seed(random_seed)
    work_df = df.dropna(subset=[target_col]).copy()
    if work_df.empty:
        raise PreprocessingError("Dataset has no valid rows after dropping missing targets.")

    unique_vals = list(pd.Series(work_df[target_col]).dropna().unique())
    if len(unique_vals) != 2:
        raise PreprocessingError(
            f"Target column '{target_col}' must have exactly 2 unique values, found {len(unique_vals)}: {unique_vals[:5]}"
        )

    # Map minority class to 1 (positive) and majority class to 0 (negative)
    counts = work_df[target_col].value_counts()
    positive_label = counts.index[-1]
    negative_label = counts.index[0]
    y = (work_df[target_col] == positive_label).astype(np.float32).to_numpy()

    cols_to_drop = [target_col] + (drop_cols or [])
    X_df = work_df.drop(columns=[c for c in cols_to_drop if c in work_df.columns]).copy()
    if X_df.shape[1] == 0:
        raise PreprocessingError("No feature columns remain after dropping target/excluded columns.")

    numeric_cols, categorical_cols = _infer_column_types(X_df)
    feature_columns = list(X_df.columns)

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df, y, test_size=0.20, random_state=random_seed, stratify=y
    )

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", max_categories=30, sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    X_train = preprocessor.fit_transform(X_train_df).astype(np.float32)
    X_test = preprocessor.transform(X_test_df).astype(np.float32)

    n_pos = float((y_train == 1.0).sum())
    n_neg = float((y_train == 0.0).sum())
    pos_weight = n_neg / max(n_pos, 1.0)

    train_loader = DataLoader(
        ChurnTabularDataset(X_train, y_train),
        batch_size=min(32, max(len(X_train), 1)),
        shuffle=True,
    )

    model = ChurnMLP(input_dim=X_train.shape[1], hidden_dims=(64, 32), dropout_rate=0.25)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    train_losses: list[float] = []
    try:
        for _ in range(epochs):
            model.train()
            running_loss = 0.0
            for xb, yb in train_loader:
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * xb.size(0)
            train_losses.append(round(running_loss / max(len(X_train), 1), 5))
    except Exception as exc:
        raise ModelTrainingError(f"Auto-PyTorch training failed: {exc}") from exc

    logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_seed)
    logreg.fit(X_train, y_train)

    rf = RandomForestClassifier(
        n_estimators=150, max_depth=10, class_weight="balanced", random_state=random_seed, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    with torch.no_grad():
        pt_probs = model.predict_proba(torch.tensor(X_test, dtype=torch.float32)).numpy().ravel()
    lr_probs = logreg.predict_proba(X_test)[:, 1]
    rf_probs = rf.predict_proba(X_test)[:, 1]

    metrics: dict[str, dict[str, Any]] = {}
    for name, probs in [
        ("PyTorch ChurnMLP", pt_probs),
        ("Logistic Regression", lr_probs),
        ("Random Forest", rf_probs),
    ]:
        preds = (probs >= 0.5).astype(int)
        metrics[name] = {
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        }

    return AutoTrainResult(
        preprocessor=preprocessor,
        pytorch_model=model,
        logreg_model=logreg,
        rf_model=rf,
        metrics=metrics,
        train_losses=train_losses,
        positive_label=positive_label,
        negative_label=negative_label,
        feature_columns=feature_columns,
        n_train=len(X_train),
        n_test=len(X_test),
    )
