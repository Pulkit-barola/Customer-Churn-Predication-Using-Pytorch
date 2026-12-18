"""Custom domain exceptions for the Customer Churn Prediction System."""


class ChurnSystemError(Exception):
    """Base exception for all customer churn system errors."""


class DataIngestionError(ChurnSystemError):
    """Raised when downloading or validating the raw dataset fails."""


class PreprocessingError(ChurnSystemError):
    """Raised when data cleaning, feature engineering, or transformation fails."""


class ModelTrainingError(ChurnSystemError):
    """Raised when model training or artifact saving fails."""


class PredictionError(ChurnSystemError):
    """Raised when inference or payload validation fails."""


class DatabaseError(ChurnSystemError):
    """Raised when SQLite persistence or retrieval fails."""
