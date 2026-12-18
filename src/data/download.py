"""Download and validate the IBM Telco Customer Churn dataset."""

from pathlib import Path
import urllib.request

import pandas as pd

from src.config import RAW_CSV_PATH, TELCO_DATASET_URL, ensure_directories
from src.exceptions import DataIngestionError
from src.logger import get_logger

logger = get_logger(__name__)

EXPECTED_COLUMNS = {
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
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
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
}


def download_telco_dataset(
    url: str = TELCO_DATASET_URL,
    output_path: Path = RAW_CSV_PATH,
    force: bool = False,
) -> Path:
    """Download the Telco Customer Churn CSV and verify its schema."""
    try:
        ensure_directories()
        if output_path.exists() and not force:
            logger.info("Dataset already exists at %s", output_path)
        else:
            logger.info("Downloading Telco Customer Churn dataset from %s", url)
            urllib.request.urlretrieve(url, output_path)
            logger.info("Saved raw dataset to %s", output_path)

        df = pd.read_csv(output_path)
        missing_cols = EXPECTED_COLUMNS - set(df.columns)
        if missing_cols:
            raise DataIngestionError(
                f"Downloaded dataset is missing expected columns: {sorted(missing_cols)}"
            )
        if df.empty:
            raise DataIngestionError("Downloaded dataset is empty.")

        logger.info(
            "Validated dataset: %d rows, %d columns", df.shape[0], df.shape[1]
        )
        return output_path
    except DataIngestionError:
        raise
    except Exception as exc:
        logger.exception("Failed to download or validate dataset")
        raise DataIngestionError(f"Dataset ingestion failed: {exc}") from exc


if __name__ == "__main__":
    download_telco_dataset()
