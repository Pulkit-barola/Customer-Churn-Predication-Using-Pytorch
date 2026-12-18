# FastAPI Prediction Service Documentation

Start the API server:
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive OpenAPI (Swagger) UI is available at `http://localhost:8000/docs`.

---

## Endpoints

### 1. `GET /health`
Returns service health and loaded model status.

**Example Response:**
```json
{
  "status": "ok",
  "preprocessor_loaded": true,
  "models_loaded": ["pytorch", "logistic_regression", "random_forest"]
}
```

---

### 2. `POST /predict`
Predicts churn probability for a single customer and logs the result to SQLite (`artifacts/churn_predictions.db`).

**Request Body:**
```json
{
  "customer": {
    "customerID": "CUST-1001",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 6,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 513.0
  },
  "model_name": "pytorch",
  "threshold": 0.5
}
```

**Example Response:**
```json
{
  "prediction_id": 1,
  "customer_id": "CUST-1001",
  "model_name": "pytorch",
  "churn_probability": 0.7842,
  "churn_prediction": 1,
  "churn_label": "Yes",
  "risk_level": "High"
}
```

---

### 3. `POST /predict/batch`
Predicts churn probabilities for up to 1,000 customers in a single request and logs each prediction to SQLite.

**Request Body:**
```json
{
  "customers": [ { ... }, { ... } ],
  "model_name": "pytorch",
  "threshold": 0.5
}
```

---

### 4. `GET /history?limit=50`
Fetches aggregate prediction statistics and recent prediction logs from SQLite.

---

### 5. `GET /metrics`
Returns the latest test-set evaluation metrics (`artifacts/reports/evaluation_metrics.json`) comparing PyTorch `ChurnMLP`, Logistic Regression, and Random Forest.
