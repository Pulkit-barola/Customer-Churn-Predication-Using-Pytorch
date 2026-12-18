# Customer Churn Prediction System (PyTorch + FastAPI + Streamlit + SQLite)

An industry-level, modular end-to-end Machine Learning & Deep Learning system that predicts customer churn using a custom **PyTorch Multi-Layer Perceptron (`ChurnMLP`)**, benchmarked against **Logistic Regression** and **Random Forest**, served via **FastAPI** and an interactive 5-tab **Streamlit Command Center**, and audited in **SQLite**.

---

## Highlights & Observed Results
- **Dataset:** IBM Telco Customer Churn (`7,043` rows, `21` columns, `26.54%` churn rate).
- **PyTorch `ChurnMLP` (Test Set, `n = 1,409`):** **ROC-AUC `0.8465`** | **Recall `83.42%`** | F1 `0.6253` | Precision `0.5000`.
- **Baselines:** Logistic Regression (ROC-AUC `0.8462`, Recall `79.68%`) and Random Forest (ROC-AUC `0.8439`, F1 `0.6349`).
- **Universal Auto-PyTorch Engine:** Upload **any** binary classification `.csv`, `.xlsx`, or `.xls` file in the dashboard to auto-preprocess, train `ChurnMLP` + baselines live, and download scored predictions.

---

## Project Structure

```text
├── docs/
│   ├── PROJECT_DOCUMENTATION.md    # Complete technical & user documentation
│   ├── architecture.md             # Mermaid system architecture & component table
│   ├── pytorch_mentor_guide.md     # Step-by-step PyTorch learning guide
│   ├── model_evaluation_report.md  # Test-set metrics, confusion matrices & insights
│   ├── api_documentation.md        # FastAPI endpoints & sample payloads
│   └── interview_qa.md             # Senior ML Engineer interview Q&A
├── src/
│   ├── config.py                   # Central paths & TrainingConfig
│   ├── logger.py                   # Rotating file + console logger
│   ├── exceptions.py               # Domain exception hierarchy
│   ├── data/                       # download.py, eda.py, preprocess.py
│   ├── models/                     # dataset.py, churn_net.py, train.py, evaluate.py, auto_trainer.py
│   ├── db/                         # sqlite_store.py
│   ├── api/                        # schemas.py, main.py (FastAPI)
│   └── dashboard/                  # app.py (5-tab Streamlit Command Center)
├── tests/                          # 8 automated unit & integration tests (pytest)
├── artifacts/                      # Trained models, plots, reports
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

## Documentation Index
- [Complete Project Documentation](docs/PROJECT_DOCUMENTATION.md)
- [System Architecture](docs/architecture.md)
- [PyTorch Step-by-Step Mentor Guide](docs/pytorch_mentor_guide.md)
- [Model Evaluation Report](docs/model_evaluation_report.md)
- [API Documentation](docs/api_documentation.md)
- [ML Engineer Interview Q&A](docs/interview_qa.md)
