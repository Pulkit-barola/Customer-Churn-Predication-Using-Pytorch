"""Unit tests for PyTorch ChurnMLP, Dataset, and SQLite store."""

import numpy as np
import pandas as pd
import torch

from src.db.sqlite_store import get_prediction_stats, get_recent_predictions, init_db, log_prediction
from src.models.auto_trainer import train_on_custom_dataframe
from src.models.churn_net import ChurnMLP
from src.models.dataset import ChurnTabularDataset


def test_churn_mlp_forward_and_predict_proba():
    model = ChurnMLP(input_dim=20, hidden_dims=(32, 16), dropout_rate=0.2)
    x = torch.randn(8, 20)
    logits = model(x)
    assert logits.shape == (8, 1)

    probs = model.predict_proba(x)
    assert probs.shape == (8, 1)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))


def test_churn_tabular_dataset():
    X = np.random.randn(10, 5).astype(np.float32)
    y = np.array([0, 1] * 5, dtype=np.float32)
    ds = ChurnTabularDataset(X, y)
    assert len(ds) == 10
    feat, label = ds[0]
    assert feat.shape == (5,)
    assert label.shape == (1,)


def test_sqlite_store_roundtrip(tmp_path):
    db_file = tmp_path / "test_churn.db"
    init_db(db_file)
    row_id = log_prediction(
        customer_id="TEST-1",
        model_name="pytorch",
        churn_probability=0.8123,
        churn_prediction=1,
        risk_level="High",
        payload={"tenure": 2},
        db_path=db_file,
    )
    assert row_id == 1
    records = get_recent_predictions(limit=10, db_path=db_file)
    assert len(records) == 1
    assert records[0]["customer_id"] == "TEST-1"
    stats = get_prediction_stats(db_path=db_file)
    assert stats["total_predictions"] == 1
    assert stats["predicted_churners"] == 1


def test_auto_trainer_on_custom_csv():
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame(
        {
            "id": [f"ID-{i}" for i in range(n)],
            "age": rng.integers(20, 70, size=n),
            "balance": rng.uniform(100.0, 5000.0, size=n),
            "plan": rng.choice(["Basic", "Pro"], size=n),
            "target": rng.choice(["Yes", "No"], size=n, p=[0.35, 0.65]),
        }
    )
    res = train_on_custom_dataframe(df, target_col="target", drop_cols=["id"], epochs=5)
    assert "PyTorch ChurnMLP" in res.metrics
    assert "Logistic Regression" in res.metrics
    assert "Random Forest" in res.metrics
    assert len(res.train_losses) == 5
