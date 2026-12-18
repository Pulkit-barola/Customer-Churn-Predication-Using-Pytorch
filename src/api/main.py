"""FastAPI application for Customer Churn Prediction."""

from contextlib import asynccontextmanager
import json
from typing import Any

from fastapi import FastAPI, HTTPException, Query
import joblib
import numpy as np
import torch

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionRequest,
    PredictionResponse,
)
from src.config import (
    EVALUATION_METRICS_PATH,
    LOGREG_MODEL_PATH,
    PREPROCESSOR_PATH,
    PYTORCH_MODEL_PATH,
    RF_MODEL_PATH,
)
from src.data.preprocess import transform_single_or_batch
from src.db.sqlite_store import get_prediction_stats, get_recent_predictions, init_db, log_prediction
from src.exceptions import ChurnSystemError, PredictionError
from src.logger import get_logger
from src.models.evaluate import load_pytorch_model

logger = get_logger(__name__)


class ModelRegistry:
    """Holds loaded preprocessor and trained models in memory."""

    def __init__(self) -> None:
        self.preprocessor: Any = None
        self.pytorch_model: Any = None
        self.logreg_model: Any = None
        self.rf_model: Any = None

    def load(self) -> None:
        """Load preprocessor and all available trained models."""
        if PREPROCESSOR_PATH.exists():
            self.preprocessor = joblib.load(PREPROCESSOR_PATH)
        if PYTORCH_MODEL_PATH.exists():
            self.pytorch_model = load_pytorch_model(PYTORCH_MODEL_PATH)
        if LOGREG_MODEL_PATH.exists():
            self.logreg_model = joblib.load(LOGREG_MODEL_PATH)
        if RF_MODEL_PATH.exists():
            self.rf_model = joblib.load(RF_MODEL_PATH)

    def available_models(self) -> list[str]:
        """Return names of loaded models."""
        loaded: list[str] = []
        if self.pytorch_model is not None:
            loaded.append("pytorch")
        if self.logreg_model is not None:
            loaded.append("logistic_regression")
        if self.rf_model is not None:
            loaded.append("random_forest")
        return loaded


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database and load trained model artifacts on startup."""
    init_db()
    registry.load()
    logger.info("FastAPI startup complete. Loaded models: %s", registry.available_models())
    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Industry-level Customer Churn Prediction powered by PyTorch, Scikit-learn, and SQLite.",
    version="1.0.0",
    lifespan=lifespan,
)


def _classify_risk(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


def _predict_probabilities(X: np.ndarray, model_name: str) -> np.ndarray:
    if registry.preprocessor is None:
        raise PredictionError("Preprocessor is not loaded. Run training pipeline first.")

    if model_name == "pytorch":
        if registry.pytorch_model is None:
            raise PredictionError("PyTorch model is not loaded.")
        with torch.no_grad():
            tensor_x = torch.tensor(X, dtype=torch.float32)
            return registry.pytorch_model.predict_proba(tensor_x).numpy().ravel()

    if model_name == "logistic_regression":
        if registry.logreg_model is None:
            raise PredictionError("Logistic Regression model is not loaded.")
        return registry.logreg_model.predict_proba(X)[:, 1]

    if model_name == "random_forest":
        if registry.rf_model is None:
            raise PredictionError("Random Forest model is not loaded.")
        return registry.rf_model.predict_proba(X)[:, 1]

    raise PredictionError(f"Unsupported model_name: {model_name}")


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Health check endpoint reporting loaded models."""
    return {
        "status": "ok",
        "preprocessor_loaded": registry.preprocessor is not None,
        "models_loaded": registry.available_models(),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_single(request: PredictionRequest) -> PredictionResponse:
    """Predict churn probability for a single customer and persist the result to SQLite."""
    try:
        if registry.preprocessor is None:
            registry.load()

        payload_dict = request.customer.model_dump()
        X = transform_single_or_batch([payload_dict], registry.preprocessor)
        prob = float(_predict_probabilities(X, request.model_name)[0])
        pred = int(prob >= request.threshold)
        risk = _classify_risk(prob)

        pred_id = log_prediction(
            customer_id=request.customer.customerID,
            model_name=request.model_name,
            churn_probability=round(prob, 4),
            churn_prediction=pred,
            risk_level=risk,
            payload=payload_dict,
        )

        return PredictionResponse(
            prediction_id=pred_id,
            customer_id=request.customer.customerID,
            model_name=request.model_name,
            churn_probability=round(prob, 4),
            churn_prediction=pred,
            churn_label="Yes" if pred == 1 else "No",
            risk_level=risk,
        )
    except ChurnSystemError as exc:
        logger.error("Prediction error: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during /predict")
        raise HTTPException(status_code=500, detail=f"Internal prediction error: {exc}") from exc


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict churn probabilities for a batch of customers."""
    try:
        if registry.preprocessor is None:
            registry.load()

        records = [c.model_dump() for c in request.customers]
        X = transform_single_or_batch(records, registry.preprocessor)
        probs = _predict_probabilities(X, request.model_name)

        responses: list[PredictionResponse] = []
        for customer, payload_dict, prob in zip(request.customers, records, probs):
            prob_f = float(prob)
            pred = int(prob_f >= request.threshold)
            risk = _classify_risk(prob_f)
            pred_id = log_prediction(
                customer_id=customer.customerID,
                model_name=request.model_name,
                churn_probability=round(prob_f, 4),
                churn_prediction=pred,
                risk_level=risk,
                payload=payload_dict,
            )
            responses.append(
                PredictionResponse(
                    prediction_id=pred_id,
                    customer_id=customer.customerID,
                    model_name=request.model_name,
                    churn_probability=round(prob_f, 4),
                    churn_prediction=pred,
                    churn_label="Yes" if pred == 1 else "No",
                    risk_level=risk,
                )
            )

        return BatchPredictionResponse(count=len(responses), predictions=responses)
    except ChurnSystemError as exc:
        logger.error("Batch prediction error: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during /predict/batch")
        raise HTTPException(status_code=500, detail=f"Internal batch error: {exc}") from exc


@app.get("/history")
def prediction_history(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    """Return recent predictions and aggregate stats from SQLite."""
    try:
        return {
            "stats": get_prediction_stats(),
            "records": get_recent_predictions(limit=limit),
        }
    except ChurnSystemError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/metrics")
def model_metrics() -> dict[str, Any]:
    """Return the latest model evaluation metrics JSON."""
    if not EVALUATION_METRICS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation metrics not found. Run evaluation script first.",
        )
    with open(EVALUATION_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
