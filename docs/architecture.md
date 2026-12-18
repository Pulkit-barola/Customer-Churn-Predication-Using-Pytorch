# System Architecture — Customer Churn Prediction System

## End-to-End Architecture Diagram

```mermaid
flowchart TD
    A["IBM Telco Churn Dataset (CSV)"] --> B["Data Ingestion & Schema Validation\nsrc/data/download.py"]
    B --> C["Exploratory Data Analysis\nsrc/data/eda.py"]
    C --> C1["EDA Plots & Summary JSON\nartifacts/plots/ & artifacts/reports/"]
    B --> D["Feature Engineering & Preprocessing\nsrc/data/preprocess.py"]
    D --> D1["Fitted ColumnTransformer\nartifacts/models/preprocessor.joblib"]
    D --> E["PyTorch Dataset & DataLoader\nsrc/models/dataset.py"]
    E --> F["ChurnMLP Neural Network\nsrc/models/churn_net.py"]
    F --> G["Training Loop + Early Stopping\nsrc/models/train.py"]
    D --> H["Baselines: Logistic Regression & Random Forest\nsrc/models/train.py"]
    G --> I["Evaluation & Model Comparison\nsrc/models/evaluate.py"]
    H --> I
    I --> I1["Metrics JSON & ROC/CM Plots\nartifacts/reports/ & artifacts/plots/"]
    D1 --> J["FastAPI Prediction Service\nsrc/api/main.py"]
    G --> J
    H --> J
    J <--> K["SQLite Audit Store\nsrc/db/sqlite_store.py"]
    D1 --> L["Streamlit Interactive Dashboard\nsrc/dashboard/app.py"]
    G --> L
    K <--> L
```

## Component Responsibilities

| Layer | Module | Responsibility |
| --- | --- | --- |
| Configuration | `src/config.py` | Centralizes paths, hyperparameters, and directory creation. |
| Observability | `src/logger.py`, `src/exceptions.py` | Rotating file + console logging and domain-specific exception hierarchy. |
| Data Ingestion | `src/data/download.py` | Downloads the IBM Telco Customer Churn CSV and validates required columns. |
| EDA | `src/data/eda.py` | Computes summary statistics and generates distribution, churn-rate, and correlation plots. |
| Preprocessing | `src/data/preprocess.py` | Cleans `TotalCharges`, engineers 5 domain features, performs stratified train/val/test split, fits `ColumnTransformer` on train only, and computes `pos_weight`. |
| PyTorch Model | `src/models/dataset.py`, `src/models/churn_net.py` | Wraps tabular arrays into PyTorch `Dataset`/`DataLoader` and defines `ChurnMLP` (`Linear -> BatchNorm1d -> ReLU -> Dropout`). |
| Training & Eval | `src/models/train.py`, `src/models/evaluate.py` | Trains `ChurnMLP`, Logistic Regression, and Random Forest; evaluates Precision, Recall, F1, ROC-AUC, and Confusion Matrix. |
| Persistence | `src/db/sqlite_store.py` | Logs every single/batch prediction and payload to SQLite for auditability and dashboard analytics. |
| Serving | `src/api/main.py`, `src/dashboard/app.py` | Exposes REST endpoints via FastAPI and an interactive 4-tab UI via Streamlit. |
