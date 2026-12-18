# Customer Churn Prediction System (PyTorch + FastAPI + Streamlit + SQLite)

An industry-level, modular end-to-end Machine Learning & Deep Learning system that predicts customer churn using a custom **PyTorch Multi-Layer Perceptron (`ChurnMLP`)**, benchmarked against **Logistic Regression** and **Random Forest**, served via **FastAPI** and **Streamlit**, and audited in **SQLite**.

---

## Key Features
- **Real Benchmark Dataset:** Automated ingestion & schema validation of the IBM Telco Customer Churn dataset (`7,043` rows, `21` columns).
- **Complete EDA:** Automated summary statistics (`eda_summary.json`) and Matplotlib/Seaborn visualizations.
- **Leakage-Free Preprocessing:** Stratified train/val/test split, blank `TotalCharges` imputation, 5 engineered domain features, `ColumnTransformer` fit strictly on training data, and `pos_weight` class-imbalance handling.
- **PyTorch Deep Learning from Scratch:** Custom `Dataset`, `DataLoader`, `ChurnMLP` (`Linear -> BatchNorm1d -> ReLU -> Dropout`), Kaiming initialization, `BCEWithLogitsLoss(pos_weight)`, `AdamW`, `ReduceLROnPlateau`, gradient clipping, and early stopping.
- **Baseline Benchmarking:** Side-by-side comparison with Logistic Regression and Random Forest using Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices.
- **Production Serving & Audit Trail:** FastAPI REST API + 4-tab Streamlit Dashboard + SQLite prediction logging.

---

## Project Structure

```text
├── docs/
│   ├── architecture.md             # Mermaid system architecture & component table
│   ├── pytorch_mentor_guide.md     # Step-by-step PyTorch learning guide
│   ├── model_evaluation_report.md  # Test-set metrics, confusion matrices, & insights
│   ├── api_documentation.md        # FastAPI endpoints & sample payloads
│   └── interview_qa.md             # Senior ML Engineer interview Q&A
├── src/
│   ├── config.py                   # Central paths & TrainingConfig
│   ├── logger.py                   # Rotating file + console logger
│   ├── exceptions.py               # Domain exception hierarchy
│   ├── data/                       # download.py, eda.py, preprocess.py
│   ├── models/                     # dataset.py, churn_net.py, train.py, evaluate.py
│   ├── db/                         # sqlite_store.py
│   ├── api/                        # schemas.py, main.py (FastAPI)
│   └── dashboard/                  # app.py (Streamlit)
├── tests/                          # Unit & integration tests (pytest)
├── artifacts/                      # Generated models, plots, reports, SQLite DB
└── requirements.txt
```

---

## Quickstart

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Data Ingestion, EDA, Training & Evaluation
```bash
python -m src.data.download
python -m src.data.eda
python -m src.models.train
python -m src.models.evaluate
```

### 3. Run Automated Tests
```bash
pytest tests -v
```

### 4. Start the FastAPI Prediction Service
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
Open Swagger docs at `http://localhost:8000/docs`.

### 5. Launch the Streamlit Dashboard
```bash
streamlit run src/dashboard/app.py
```

---

## Documentation
- [System Architecture](docs/architecture.md)
- [PyTorch Step-by-Step Mentor Guide](docs/pytorch_mentor_guide.md)
- [Model Evaluation Report](docs/model_evaluation_report.md)
- [API Documentation](docs/api_documentation.md)
- [ML Engineer Interview Q&A](docs/interview_qa.md)
