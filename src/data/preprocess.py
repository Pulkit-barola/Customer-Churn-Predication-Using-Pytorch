"""Data cleaning, feature engineering, preprocessing, and stratified splitting."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    PREPROCESSOR_PATH,
    RAW_CSV_PATH,
    TrainingConfig,
    ensure_directories,
)
from src.exceptions import PreprocessingError
from src.logger import get_logger

logger = get_logger(__name__)

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_spend",
    "num_services",
    "charge_to_tenure_ratio",
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
    "has_auto_pay",
]


@dataclass
class PreparedData:
    """Container for preprocessed train, validation, and test arrays."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    pos_weight: float
    preprocessor: ColumnTransformer


def clean_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco dataframe and add domain-specific churn features."""
    try:
        out = df.copy()

        # Drop identifier if present
        if "customerID" in out.columns:
            out = out.drop(columns=["customerID"])

        # Coerce TotalCharges (handles blank strings ' ' in raw IBM Telco CSV)
        out["TotalCharges"] = pd.to_numeric(
            out["TotalCharges"].astype(str).str.strip(), errors="coerce"
        )
        # Ensure SeniorCitizen is treated as categorical Yes/No for uniform encoding
        out["SeniorCitizen"] = out["SeniorCitizen"].map(
            {1: "Yes", 0: "No", "Yes": "Yes", "No": "No"}
        ).fillna("No")

        out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce").fillna(0.0)
        out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"], errors="coerce")

        # Domain feature engineering
        # 1. Average monthly spend over tenure (falls back to MonthlyCharges when tenure == 0)
        safe_tenure = np.where(out["tenure"] > 0, out["tenure"], 1.0)
        imputed_total = out["TotalCharges"].fillna(out["MonthlyCharges"] * out["tenure"])
        out["avg_monthly_spend"] = np.where(
            out["tenure"] > 0, imputed_total / safe_tenure, out["MonthlyCharges"]
        )

        # 2. Count of active add-on services
        out["num_services"] = sum(
            (out[col].astype(str) == "Yes").astype(int) for col in SERVICE_COLUMNS
        )

        # 3. Charge-to-tenure ratio (captures high-bill / low-tenure risk)
        out["charge_to_tenure_ratio"] = out["MonthlyCharges"] / (out["tenure"] + 1.0)

        # 4. Tenure lifecycle bucket
        out["tenure_group"] = pd.cut(
            out["tenure"],
            bins=[-1, 6, 12, 24, 48, 72, 1000],
            labels=["0-6m", "6-12m", "12-24m", "24-48m", "48-72m", "72m+"],
        ).astype(str)

        # 5. Automatic payment indicator
        out["has_auto_pay"] = np.where(
            out["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False),
            "Yes",
            "No",
        )

        return out
    except Exception as exc:
        logger.exception("Feature engineering failed")
        raise PreprocessingError(f"Feature engineering failed: {exc}") from exc


def build_preprocessor() -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def prepare_datasets(
    csv_path: Path = RAW_CSV_PATH,
    config: TrainingConfig = TrainingConfig(),
    save_preprocessor_path: Path | None = PREPROCESSOR_PATH,
) -> PreparedData:
    """Load raw CSV, engineer features, split stratified, and fit preprocessor on train only."""
    try:
        ensure_directories()
        if not csv_path.exists():
            raise PreprocessingError(f"Raw dataset not found at {csv_path}")

        raw_df = pd.read_csv(csv_path)
        if "Churn" not in raw_df.columns:
            raise PreprocessingError("Target column 'Churn' missing from dataset.")

        y = (raw_df["Churn"].astype(str).str.strip() == "Yes").astype(np.float32).to_numpy()
        features_df = clean_and_engineer_features(raw_df.drop(columns=["Churn"]))

        # Stratified train_val / test split
        X_train_val_df, X_test_df, y_train_val, y_test = train_test_split(
            features_df,
            y,
            test_size=config.test_size,
            random_state=config.random_seed,
            stratify=y,
        )

        # Stratified train / val split
        X_train_df, X_val_df, y_train, y_val = train_test_split(
            X_train_val_df,
            y_train_val,
            test_size=config.val_size,
            random_state=config.random_seed,
            stratify=y_train_val,
        )

        preprocessor = build_preprocessor()
        X_train = preprocessor.fit_transform(X_train_df).astype(np.float32)
        X_val = preprocessor.transform(X_val_df).astype(np.float32)
        X_test = preprocessor.transform(X_test_df).astype(np.float32)

        feature_names = list(preprocessor.get_feature_names_out())

        n_pos = float((y_train == 1.0).sum())
        n_neg = float((y_train == 0.0).sum())
        pos_weight = n_neg / max(n_pos, 1.0)

        if save_preprocessor_path is not None:
            joblib.dump(preprocessor, save_preprocessor_path)
            logger.info("Saved fitted preprocessor to %s", save_preprocessor_path)

        logger.info(
            "Prepared datasets | train=%s, val=%s, test=%s, features=%d, pos_weight=%.3f",
            X_train.shape,
            X_val.shape,
            X_test.shape,
            len(feature_names),
            pos_weight,
        )

        return PreparedData(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            feature_names=feature_names,
            pos_weight=pos_weight,
            preprocessor=preprocessor,
        )
    except PreprocessingError:
        raise
    except Exception as exc:
        logger.exception("Dataset preparation failed")
        raise PreprocessingError(f"Dataset preparation failed: {exc}") from exc


def transform_single_or_batch(
    records: list[dict[str, Any]],
    preprocessor: ColumnTransformer,
) -> np.ndarray:
    """Transform raw API/dashboard customer dictionaries into model-ready float32 matrix."""
    try:
        df = pd.DataFrame(records)
        engineered = clean_and_engineer_features(df)
        return preprocessor.transform(engineered).astype(np.float32)
    except Exception as exc:
        logger.exception("Failed to transform input records")
        raise PreprocessingError(f"Input transformation failed: {exc}") from exc
