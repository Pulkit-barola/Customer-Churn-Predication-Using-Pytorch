"""Unit tests for data cleaning and feature engineering."""

import pandas as pd

from src.data.preprocess import build_preprocessor, clean_and_engineer_features


def _sample_row(total_charges="100.5", tenure=2, payment="Electronic check"):
    return {
        "customerID": "0001-TEST",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": payment,
        "MonthlyCharges": 70.0,
        "TotalCharges": total_charges,
    }


def test_clean_and_engineer_handles_blank_total_charges():
    df = pd.DataFrame([_sample_row(total_charges=" ", tenure=0)])
    out = clean_and_engineer_features(df)
    assert "customerID" not in out.columns
    assert pd.isna(out.loc[0, "TotalCharges"])
    assert out.loc[0, "avg_monthly_spend"] == 70.0
    assert out.loc[0, "num_services"] == 3  # PhoneService, OnlineBackup, StreamingTV
    assert out.loc[0, "has_auto_pay"] == "No"


def test_preprocessor_output_has_no_nans():
    df = pd.DataFrame(
        [
            _sample_row(total_charges=" ", tenure=0),
            _sample_row(total_charges="1400.0", tenure=20, payment="Credit card (automatic)"),
        ]
    )
    engineered = clean_and_engineer_features(df)
    preprocessor = build_preprocessor()
    X = preprocessor.fit_transform(engineered)
    assert X.shape[0] == 2
    assert not pd.isna(X).any()
