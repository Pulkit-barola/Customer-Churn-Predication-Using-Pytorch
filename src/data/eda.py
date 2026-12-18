"""Exploratory Data Analysis (EDA) for the Telco Customer Churn dataset."""

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import EDA_SUMMARY_PATH, PLOTS_DIR, RAW_CSV_PATH, ensure_directories
from src.data.download import download_telco_dataset
from src.exceptions import DataIngestionError
from src.logger import get_logger

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", palette="muted")


def run_eda(
    csv_path: Path = RAW_CSV_PATH,
    plots_dir: Path = PLOTS_DIR,
    summary_path: Path = EDA_SUMMARY_PATH,
) -> dict[str, Any]:
    """Perform complete EDA, save plots, and export structured summary JSON."""
    ensure_directories()
    if not csv_path.exists():
        download_telco_dataset(output_path=csv_path)

    df = pd.read_csv(csv_path)
    if df.empty:
        raise DataIngestionError("Cannot run EDA on an empty dataset.")

    # Detect hidden whitespace-only strings (e.g., TotalCharges in Telco dataset)
    df_clean = df.copy()
    df_clean["TotalCharges_numeric"] = pd.to_numeric(
        df_clean["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    blank_total_charges = int(df_clean["TotalCharges_numeric"].isna().sum())

    churn_counts = df_clean["Churn"].value_counts().to_dict()
    churn_rate = float((df_clean["Churn"] == "Yes").mean())

    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges_numeric"]
    numeric_summary = (
        df_clean[numeric_cols]
        .describe()
        .round(4)
        .to_dict()
    )

    categorical_cols = [
        col
        for col in df.columns
        if col not in {"customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"}
    ]
    churn_by_category: dict[str, dict[str, float]] = {}
    for col in ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling"]:
        grouped = (
            df_clean.assign(churn_flag=(df_clean["Churn"] == "Yes").astype(int))
            .groupby(col)["churn_flag"]
            .mean()
            .round(4)
            .to_dict()
        )
        churn_by_category[col] = {str(k): float(v) for k, v in grouped.items()}

    # 1. Target Distribution Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    order = ["No", "Yes"]
    sns.countplot(data=df_clean, x="Churn", order=order, hue="Churn", legend=False, ax=ax)
    ax.set_title("Customer Churn Class Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Customer Count")
    for p in ax.patches:
        height = p.get_height()
        pct = 100.0 * height / len(df_clean)
        ax.annotate(
            f"{int(height)} ({pct:.1f}%)",
            (p.get_x() + p.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    fig.tight_layout()
    fig.savefig(plots_dir / "eda_churn_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Numeric Feature Distributions by Churn
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, col, label in zip(
        axes,
        ["tenure", "MonthlyCharges", "TotalCharges_numeric"],
        ["Tenure (Months)", "Monthly Charges ($)", "Total Charges ($)"],
    ):
        sns.histplot(
            data=df_clean.dropna(subset=[col]),
            x=col,
            hue="Churn",
            kde=True,
            bins=30,
            ax=ax,
            stat="density",
            common_norm=False,
        )
        ax.set_title(f"{label} by Churn")
        ax.set_xlabel(label)
    fig.tight_layout()
    fig.savefig(plots_dir / "eda_numeric_distributions.png", dpi=150)
    plt.close(fig)

    # 3. Categorical Churn Rates
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, col in zip(
        axes.flat,
        ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling"],
    ):
        rates = (
            df_clean.assign(churn_flag=(df_clean["Churn"] == "Yes").astype(int))
            .groupby(col, as_index=False)["churn_flag"]
            .mean()
            .sort_values("churn_flag", ascending=False)
        )
        sns.barplot(data=rates, x="churn_flag", y=col, hue=col, legend=False, ax=ax)
        ax.set_title(f"Churn Rate by {col}")
        ax.set_xlabel("Churn Rate")
        ax.set_xlim(0, 0.6)
        for p in ax.patches:
            width = p.get_width()
            ax.annotate(
                f"{width:.1%}",
                (width + 0.01, p.get_y() + p.get_height() / 2.0),
                va="center",
                fontsize=9,
            )
    fig.tight_layout()
    fig.savefig(plots_dir / "eda_categorical_churn_rates.png", dpi=150)
    plt.close(fig)

    # 4. Numeric Correlation Heatmap
    corr_df = df_clean[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges_numeric"]].copy()
    corr_df["Churn"] = (df_clean["Churn"] == "Yes").astype(int)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Matrix")
    fig.tight_layout()
    fig.savefig(plots_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    summary = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "blank_total_charges_count": blank_total_charges,
        "churn_counts": {str(k): int(v) for k, v in churn_counts.items()},
        "churn_rate": round(churn_rate, 4),
        "categorical_columns_count": len(categorical_cols),
        "numeric_summary": numeric_summary,
        "churn_by_category": churn_by_category,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("EDA completed. Summary saved to %s and plots to %s", summary_path, plots_dir)
    return summary


if __name__ == "__main__":
    run_eda()
