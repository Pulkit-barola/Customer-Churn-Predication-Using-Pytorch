"""Integration tests for FastAPI endpoint handlers, schemas, and SQLite persistence."""

from src.api.main import (
    health_check,
    model_metrics,
    predict_batch,
    predict_single,
    prediction_history,
    registry,
)
from src.api.schemas import BatchPredictionRequest, CustomerFeatures, PredictionRequest
from src.db.sqlite_store import init_db


def _sample_customer(customer_id: str = "API-TEST-001") -> CustomerFeatures:
    return CustomerFeatures(
        customerID=customer_id,
        gender="Male",
        SeniorCitizen=0,
        Partner="No",
        Dependents="No",
        tenure=3,
        PhoneService="Yes",
        MultipleLines="No",
        InternetService="Fiber optic",
        OnlineSecurity="No",
        OnlineBackup="No",
        DeviceProtection="No",
        TechSupport="No",
        StreamingTV="Yes",
        StreamingMovies="Yes",
        Contract="Month-to-month",
        PaperlessBilling="Yes",
        PaymentMethod="Electronic check",
        MonthlyCharges=95.0,
        TotalCharges=285.0,
    )


def test_health_endpoint():
    init_db()
    registry.load()
    body = health_check()
    assert body["status"] == "ok"
    assert body["preprocessor_loaded"] is True
    assert set(body["models_loaded"]) == {"pytorch", "logistic_regression", "random_forest"}


def test_predict_and_history_endpoints():
    init_db()
    registry.load()
    req = PredictionRequest(customer=_sample_customer("API-TEST-001"), model_name="pytorch")
    res = predict_single(req)
    assert 0.0 <= res.churn_probability <= 1.0
    assert res.churn_label in {"Yes", "No"}
    assert res.risk_level in {"Low", "Medium", "High"}

    batch_req = BatchPredictionRequest(
        customers=[_sample_customer("API-BATCH-1"), _sample_customer("API-BATCH-2")],
        model_name="random_forest",
    )
    batch_res = predict_batch(batch_req)
    assert batch_res.count == 2
    assert len(batch_res.predictions) == 2

    hist = prediction_history(limit=5)
    assert hist["stats"]["total_predictions"] >= 3
    assert len(hist["records"]) >= 3

    metrics = model_metrics()
    assert "PyTorch ChurnMLP" in metrics["models"]
