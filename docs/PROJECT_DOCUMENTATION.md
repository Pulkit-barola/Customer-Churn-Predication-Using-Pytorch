# Customer Churn Prediction System — Complete Technical & User Documentation

**Repository:** https://github.com/Pulkit-barola/Customer-Churn-Predication-Using-Pytorch

---

## 1. Executive Summary & Business Objective

Customer acquisition costs 5–7× more than customer retention. This system predicts which customers are likely to churn, quantifies their risk level (`Low`, `Medium`, `High`), explains the key risk drivers, simulates retention interventions (*What-If Simulator*), and logs every prediction to SQLite for auditability.

In addition to the pre-trained **IBM Telco Customer Churn** pipeline, the platform includes a **Universal Auto-PyTorch Trainer** (`src/models/auto_trainer.py`) capable of ingesting any binary classification `.csv`, `.xlsx`, or `.xls` dataset and training **PyTorch `ChurnMLP`**, **Logistic Regression**, and **Random Forest** models on the fly.

---

## 2. Technology Stack

| Layer | Technology |
| --- | --- |
| Deep Learning | PyTorch (`nn.Module`, `Dataset`, `DataLoader`, `BCEWithLogitsLoss`, `AdamW`) |
| Classical ML & Preprocessing | Scikit-learn (`ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `LogisticRegression`, `RandomForestClassifier`) |
| Data & Numerics | Pandas, NumPy, `openpyxl`, `python-calamine`, `xlrd` |
| Visualization | Matplotlib, Seaborn |
| REST API | FastAPI, Pydantic v2, Uvicorn |
| Interactive Dashboard | Streamlit |
| Persistence | SQLite (`artifacts/churn_predictions.db`) |
| Testing | Pytest (`8` automated unit & integration tests) |

---

## 3. System Architecture

See [docs/architecture.md](architecture.md) for the full Mermaid flowchart.

### Module Breakdown
- [src/config.py](file:///e:/PW/src/config.py) — Centralizes all file paths, `TrainingConfig` hyperparameters, and directory creation.
- [src/logger.py](file:///e:/PW/src/logger.py) — Rotating file handler (`logs/churn_system.log`, 5 MB × 3 backups) + console logging.
- [src/exceptions.py](file:///e:/PW/src/exceptions.py) — Domain exceptions: `ChurnSystemError`, `DataIngestionError`, `PreprocessingError`, `ModelTrainingError`, `PredictionError`, `DatabaseError`.
- [src/data/download.py](file:///e:/PW/src/data/download.py) — Downloads IBM Telco Customer Churn CSV and validates all 21 expected columns.
- [src/data/eda.py](file:///e:/PW/src/data/eda.py) — Computes summary statistics (`artifacts/reports/eda_summary.json`) and generates 4 EDA plots.
- [src/data/preprocess.py](file:///e:/PW/src/data/preprocess.py) — Cleans blank `TotalCharges`, engineers 5 domain features, performs stratified train/val/test split, fits `ColumnTransformer` strictly on `X_train`, and computes `pos_weight`.
- [src/models/dataset.py](file:///e:/PW/src/models/dataset.py) — `ChurnTabularDataset` & `create_dataloaders`.
- [src/models/churn_net.py](file:///e:/PW/src/models/churn_net.py) — `ChurnMLP` (`Linear -> BatchNorm1d -> ReLU -> Dropout` × 3 + `Linear(32, 1)`).
- [src/models/train.py](file:///e:/PW/src/models/train.py) — Trains `ChurnMLP` (with `BCEWithLogitsLoss(pos_weight)`, `AdamW`, `ReduceLROnPlateau`, gradient clipping, early stopping) + Logistic Regression + Random Forest.
- [src/models/evaluate.py](file:///e:/PW/src/models/evaluate.py) — Evaluates all 3 models on the held-out test set (`n = 1,409`), exports `evaluation_metrics.json`, ROC curves, confusion matrices, and comparison bar chart.
- [src/models/auto_trainer.py](file:///e:/PW/src/models/auto_trainer.py) — Universal Auto-PyTorch pipeline for arbitrary binary `.csv`/`.xlsx`/`.xls` files.
- [src/db/sqlite_store.py](file:///e:/PW/src/db/sqlite_store.py) — SQLite `predictions` table initialization, logging, recent history query, and aggregate statistics.
- [src/api/main.py](file:///e:/PW/src/api/main.py) & [src/api/schemas.py](file:///e:/PW/src/api/schemas.py) — FastAPI service (`/health`, `/predict`, `/predict/batch`, `/history`, `/metrics`).
- [src/dashboard/app.py](file:///e:/PW/src/dashboard/app.py) — 5-tab Streamlit Command Center.

---

## 4. Dataset & Exploratory Data Analysis (EDA)

- **Source:** IBM Telco Customer Churn (`7,043` rows, `21` columns, `0` duplicate rows).
- **Missing/Dirty Values:** `11` rows had whitespace `" "` in `TotalCharges` (all new customers with `tenure = 0`), coerced to `NaN` and median-imputed inside the training pipeline.
- **Class Imbalance:** `5,174` Non-Churn (`73.46%`) vs. `1,869` Churn (`26.54%`).
- **Observed Churn Rates by Segment:**
  - **Contract:** Month-to-month (`42.71%`), One year (`11.27%`), Two year (`2.83%`).
  - **Internet Service:** Fiber optic (`41.89%`), DSL (`18.96%`), No internet (`7.40%`).
  - **Payment Method:** Electronic check (`45.29%`), Mailed check (`19.11%`), Bank transfer auto (`16.71%`), Credit card auto (`15.24%`).
  - **Paperless Billing:** Yes (`33.57%`) vs. No (`16.33%`).

---

## 5. Feature Engineering & Leakage Prevention

1. `avg_monthly_spend` — `TotalCharges / tenure` (falls back to `MonthlyCharges` when `tenure == 0`).
2. `num_services` — Total active add-on services across 8 telecom service columns.
3. `charge_to_tenure_ratio` — `MonthlyCharges / (tenure + 1.0)` capturing high-bill / early-tenure risk.
4. `tenure_group` — Lifecycle bucket (`0-6m`, `6-12m`, `12-24m`, `24-48m`, `48-72m`, `72m+`).
5. `has_auto_pay` — Binary indicator for automatic bank/credit card payment.

After stratified splitting (`4,788` train / `846` validation / `1,409` test), `ColumnTransformer` produces `56` scaled numeric + one-hot encoded features.

---

## 6. PyTorch Model & Training Results

See [docs/pytorch_mentor_guide.md](pytorch_mentor_guide.md) for the step-by-step deep learning walkthrough.

- **Architecture:** `56 -> 128 -> 64 -> 32 -> 1` (each hidden layer uses `Linear`, `BatchNorm1d`, `ReLU`, `Dropout(0.30)`, and Kaiming normal initialization).
- **Imbalance Weighting:** `pos_weight = 2.767` in `BCEWithLogitsLoss`.
- **Early Stopping:** Triggered at epoch `16` with best validation ROC-AUC `0.8452`.

### Held-Out Test Set Metrics (`n = 1,409`, threshold = `0.50`)

| Model | Precision | Recall | F1-Score | Accuracy | ROC-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **PyTorch ChurnMLP** | 0.5000 | **0.8342** | 0.6253 | 0.7346 | **0.8465** | `[[723, 312], [62, 312]]` |
| **Logistic Regression** | 0.5068 | 0.7968 | 0.6195 | 0.7402 | 0.8462 | `[[745, 290], [76, 298]]` |
| **Random Forest** | **0.5337** | 0.7834 | **0.6349** | **0.7608** | 0.8439 | `[[779, 256], [81, 293]]` |

---

## 7. Streamlit Dashboard User Guide (`src/dashboard/app.py`)

1. **🎯 Live Predictor & What-If Simulator:**
   - Sample real customers from the Telco dataset (or edit any feature manually), compare all 3 models live, inspect the risk gauge + retention playbook, test interventions in the What-If Simulator, and save predictions to SQLite.
2. **📦 Batch CSV & Excel Scoring:**
   - Upload `.csv`, `.xlsx`, or `.xls` files. Telco-format files are scored immediately; custom-schema files automatically offer **Auto-Train & Score with PyTorch**.
3. **🧠 Train on Any CSV:**
   - Dedicated universal trainer for any binary classification `.csv`/`.xlsx`/`.xls` dataset with training loss curve, 3-model comparison, and scored CSV download.
4. **📊 Model Arena & Feature Drivers:**
   - Displays test-set metrics, live **Top 12 Random Forest Feature Importances**, and all 8 EDA/evaluation plots.
5. **🗄️ SQLite Audit Log:**
   - Displays total audited predictions, average churn risk, and recent prediction records.

---

## 8. FastAPI & SQLite Reference

See [docs/api_documentation.md](api_documentation.md) for full request/response JSON schemas.

### SQLite `predictions` Table Schema
```sql
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    customer_id TEXT,
    model_name TEXT NOT NULL,
    churn_probability REAL NOT NULL,
    churn_prediction INTEGER NOT NULL,
    risk_level TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
```

---

## 9. Testing & Deployment

### Run Automated Tests
```bash
pytest tests -v
```
All **8 tests** verify preprocessing, `ChurnMLP`, `ChurnTabularDataset`, SQLite roundtrip, `train_on_custom_dataframe`, and FastAPI handlers.

### Deploy
- **Streamlit Community Cloud:** Point Main file path to `src/dashboard/app.py` on `Pulkit-barola/Customer-Churn-Predication-Using-Pytorch` (`main` branch).
- **Render (FastAPI):** Build `pip install -r requirements.txt`, Start `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`.
