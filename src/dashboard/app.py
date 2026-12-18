"""Executive Streamlit Dashboard for the Customer Churn Prediction System."""

import json
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when launched via `streamlit run`
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.config import (
    EDA_SUMMARY_PATH,
    EVALUATION_METRICS_PATH,
    LOGREG_MODEL_PATH,
    PLOTS_DIR,
    PREPROCESSOR_PATH,
    PYTORCH_MODEL_PATH,
    RAW_CSV_PATH,
    RF_MODEL_PATH,
)
from src.data.preprocess import transform_single_or_batch
from src.db.sqlite_store import (
    get_prediction_stats,
    get_recent_predictions,
    init_db,
    log_prediction,
)
from src.models.auto_trainer import train_on_custom_dataframe
from src.models.evaluate import load_pytorch_model

st.set_page_config(
    page_title="ChurnGuard AI — Customer Retention Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #131c31 0%, #0b1120 55%, #070b14 100%);
        color: #e2e8f0;
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.18), rgba(139, 92, 246, 0.16));
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.25rem;
        backdrop-filter: blur(10px);
    }
    .hero-title {
        font-size: 2.0rem;
        font-weight: 800;
        background: linear-gradient(90deg, #60a5fa, #c084fc, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.98rem;
        margin-top: 0.35rem;
        margin-bottom: 0.75rem;
    }
    .pill {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.45rem;
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(96, 165, 250, 0.35);
        color: #93c5fd;
    }
    .glass-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .risk-badge-high {
        display: inline-block;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.88rem;
        background: rgba(239, 68, 68, 0.18);
        border: 1px solid rgba(239, 68, 68, 0.55);
        color: #fca5a5;
    }
    .risk-badge-medium {
        display: inline-block;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.88rem;
        background: rgba(245, 158, 11, 0.18);
        border: 1px solid rgba(245, 158, 11, 0.55);
        color: #fcd34d;
    }
    .risk-badge-low {
        display: inline-block;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.88rem;
        background: rgba(16, 185, 129, 0.18);
        border: 1px solid rgba(16, 185, 129, 0.55);
        color: #6ee7b7;
    }
    .driver-item {
        padding: 0.5rem 0.75rem;
        border-left: 3px solid #60a5fa;
        background: rgba(30, 41, 59, 0.55);
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.45rem;
        font-size: 0.9rem;
    }
</style>
"""


@st.cache_resource
def load_artifacts():
    """Load fitted preprocessor and trained models into Streamlit cache."""
    preprocessor = joblib.load(PREPROCESSOR_PATH) if PREPROCESSOR_PATH.exists() else None
    pytorch_model = load_pytorch_model(PYTORCH_MODEL_PATH) if PYTORCH_MODEL_PATH.exists() else None
    logreg_model = joblib.load(LOGREG_MODEL_PATH) if LOGREG_MODEL_PATH.exists() else None
    rf_model = joblib.load(RF_MODEL_PATH) if RF_MODEL_PATH.exists() else None
    return preprocessor, pytorch_model, logreg_model, rf_model


@st.cache_data
def load_raw_dataset() -> pd.DataFrame | None:
    """Load raw Telco dataset for live customer sampling."""
    if RAW_CSV_PATH.exists():
        return pd.read_csv(RAW_CSV_PATH)
    return None


def load_json_safe(path: Path) -> dict[str, Any]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _read_tabular_file(uploaded_file) -> pd.DataFrame:
    """Read CSV or Excel (.xlsx/.xls) uploaded file into a DataFrame."""
    name = uploaded_file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        try:
            return pd.read_excel(uploaded_file)
        except Exception:
            uploaded_file.seek(0)
            return pd.read_excel(uploaded_file, engine="xlrd")
    return pd.read_csv(uploaded_file)


def classify_risk(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


def predict_probs(records: list[dict], model_name: str, artifacts) -> list[float]:
    preprocessor, pytorch_model, logreg_model, rf_model = artifacts
    X = transform_single_or_batch(records, preprocessor)
    if model_name == "pytorch":
        with torch.no_grad():
            return pytorch_model.predict_proba(torch.tensor(X, dtype=torch.float32)).numpy().ravel().tolist()
    if model_name == "logistic_regression":
        return logreg_model.predict_proba(X)[:, 1].tolist()
    if model_name == "random_forest":
        return rf_model.predict_proba(X)[:, 1].tolist()
    raise ValueError(f"Unknown model: {model_name}")


def render_risk_gauge(prob: float, threshold: float) -> plt.Figure:
    """Render a dark-themed horizontal probability meter with threshold marker."""
    fig, ax = plt.subplots(figsize=(6.5, 1.35))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    ax.barh([0], [0.40], left=0.0, height=0.45, color="#10b981", alpha=0.25)
    ax.barh([0], [0.30], left=0.40, height=0.45, color="#f59e0b", alpha=0.25)
    ax.barh([0], [0.30], left=0.70, height=0.45, color="#ef4444", alpha=0.25)

    bar_color = "#ef4444" if prob >= 0.70 else ("#f59e0b" if prob >= 0.40 else "#10b981")
    ax.barh([0], [prob], left=0.0, height=0.24, color=bar_color)
    ax.axvline(threshold, color="#e2e8f0", linestyle="--", linewidth=1.6)
    ax.text(threshold, 0.31, f"Threshold ({threshold:.0%})", color="#e2e8f0", fontsize=8.5, ha="center")

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.35, 0.48)
    ax.set_yticks([])
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color="#94a3b8", fontsize=8.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.3)
    return fig


def render_feature_importance_chart(preprocessor, rf_model) -> plt.Figure:
    """Render top 12 feature importances dynamically from the trained Random Forest."""
    names = list(preprocessor.get_feature_names_out())
    importances = rf_model.feature_importances_
    top_idx = np.argsort(importances)[-12:]
    top_names = [names[i].replace("num__", "").replace("cat__", "") for i in top_idx]
    top_vals = importances[top_idx]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.barh(top_names, top_vals, color="#60a5fa", alpha=0.9)
    ax.set_title("Top 12 Live Churn Drivers (Random Forest Feature Importance)", color="#e2e8f0")
    ax.set_xlabel("Importance Score", color="#94a3b8")
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#334155")
    fig.tight_layout()
    return fig


def get_retention_playbook(payload: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Generate risk drivers and retention actions for a customer."""
    drivers: list[str] = []
    actions: list[str] = []

    if payload["Contract"] == "Month-to-month":
        drivers.append("Month-to-month contract (elevated churn segment)")
        actions.append("Offer a 15% loyalty discount for upgrading to a 1-year or 2-year contract.")
    if payload["InternetService"] == "Fiber optic":
        drivers.append("Fiber optic tier (high price sensitivity & competitive switching)")
        actions.append("Run proactive line-quality check and offer a 3-month Fiber rate lock.")
    if payload["PaymentMethod"] == "Electronic check":
        drivers.append("Manual Electronic check payment")
        actions.append("Incentivize switching to Automatic Bank/Card billing with a $10 bill credit.")
    if payload["tenure"] <= 6:
        drivers.append(f"Early lifecycle customer ({payload['tenure']} months tenure)")
        actions.append("Trigger white-glove 30-day onboarding check-in call.")
    if payload["OnlineSecurity"] == "No" and payload["TechSupport"] == "No":
        drivers.append("No OnlineSecurity or TechSupport add-ons (low stickiness)")
        actions.append("Bundle 6 months complimentary OnlineSecurity + TechSupport.")

    if not drivers:
        drivers.append("Strong tenure and/or long-term contract stability.")
    if not actions:
        actions.append("Maintain standard VIP appreciation perks and annual plan review.")
    return drivers, actions


def _row_to_defaults(row: pd.Series) -> dict[str, Any]:
    total_val = pd.to_numeric(row.get("TotalCharges"), errors="coerce")
    monthly_val = float(row["MonthlyCharges"])
    tenure_val = int(row["tenure"])
    if pd.isna(total_val):
        total_val = round(monthly_val * max(tenure_val, 1), 2)
    return {
        "customerID": str(row["customerID"]),
        "gender": str(row["gender"]),
        "SeniorCitizen": "Yes" if str(row["SeniorCitizen"]) in {"1", "Yes"} else "No",
        "Partner": str(row["Partner"]),
        "Dependents": str(row["Dependents"]),
        "tenure": tenure_val,
        "PhoneService": str(row["PhoneService"]),
        "MultipleLines": str(row["MultipleLines"]),
        "InternetService": str(row["InternetService"]),
        "OnlineSecurity": str(row["OnlineSecurity"]),
        "OnlineBackup": str(row["OnlineBackup"]),
        "DeviceProtection": str(row["DeviceProtection"]),
        "TechSupport": str(row["TechSupport"]),
        "StreamingTV": str(row["StreamingTV"]),
        "StreamingMovies": str(row["StreamingMovies"]),
        "Contract": str(row["Contract"]),
        "PaperlessBilling": str(row["PaperlessBilling"]),
        "PaymentMethod": str(row["PaymentMethod"]),
        "MonthlyCharges": monthly_val,
        "TotalCharges": float(total_val),
        "actual_churn": str(row.get("Churn", "Unknown")),
    }


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_db()
    artifacts = load_artifacts()
    preprocessor, pytorch_model, logreg_model, rf_model = artifacts
    raw_df = load_raw_dataset()

    metrics_data = load_json_safe(EVALUATION_METRICS_PATH)
    eda_data = load_json_safe(EDA_SUMMARY_PATH)
    live_stats = get_prediction_stats()

    pt_metrics = metrics_data.get("models", {}).get("PyTorch ChurnMLP", {})
    roc_auc_str = f"{pt_metrics.get('roc_auc', 0.0):.4f}" if pt_metrics else "N/A"
    recall_str = f"{pt_metrics.get('recall', 0.0):.2%}" if pt_metrics else "N/A"
    rows_str = f"{eda_data.get('n_rows', 0):,}" if eda_data else "0"

    # Dynamic Hero Banner
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">ChurnGuard AI — Customer Retention Command Center</div>
            <div class="hero-subtitle">
                Live Deep Learning Churn Intelligence powered by PyTorch, Scikit-learn, FastAPI & SQLite
            </div>
            <span class="pill">PyTorch ROC-AUC: {roc_auc_str}</span>
            <span class="pill">PyTorch Recall: {recall_str}</span>
            <span class="pill">Dataset: {rows_str} Customers</span>
            <span class="pill">SQLite Audited: {live_stats['total_predictions']} Predictions</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if preprocessor is None or pytorch_model is None:
        st.error(
            "Model artifacts not found. Run `python -m src.models.train` and "
            "`python -m src.models.evaluate` first."
        )
        return

    # Initialize session state for dynamic customer sampling
    if "sampled_row_idx" not in st.session_state:
        st.session_state.sampled_row_idx = 0

    with st.sidebar:
        st.header("Control Panel")
        if raw_df is not None:
            filter_opt = st.selectbox("Sample Pool", ["All Customers", "Actual Churners Only", "Actual Retained Only"])
            if st.button("🎲 Pick Random Real Customer", use_container_width=True):
                if filter_opt == "Actual Churners Only":
                    pool = raw_df[raw_df["Churn"] == "Yes"]
                elif filter_opt == "Actual Retained Only":
                    pool = raw_df[raw_df["Churn"] == "No"]
                else:
                    pool = raw_df
                st.session_state.sampled_row_idx = int(pool.sample(1).index[0])

        primary_model = st.selectbox(
            "Primary Scoring Model",
            ["pytorch", "logistic_regression", "random_forest"],
            format_func=lambda m: {
                "pytorch": "PyTorch ChurnMLP (Deep Learning)",
                "logistic_regression": "Logistic Regression (Baseline)",
                "random_forest": "Random Forest (Ensemble)",
            }[m],
        )
        threshold = st.slider("Decision Threshold", 0.10, 0.90, 0.50, 0.05)

        st.divider()
        st.metric("Predictions Audited (SQLite)", live_stats["total_predictions"])
        st.metric("Avg Logged Churn Risk", f"{live_stats['avg_probability']:.1%}")

    defaults = (
        _row_to_defaults(raw_df.iloc[st.session_state.sampled_row_idx])
        if raw_df is not None
        else {
            "customerID": "CUST-001", "gender": "Female", "SeniorCitizen": "No",
            "Partner": "Yes", "Dependents": "No", "tenure": 6, "PhoneService": "Yes",
            "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
            "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
            "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
            "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
            "MonthlyCharges": 85.0, "TotalCharges": 510.0, "actual_churn": "Unknown",
        }
    )

    tab_predict, tab_batch, tab_auto, tab_eval, tab_history = st.tabs(
        [
            "🎯 Live Predictor & What-If Simulator",
            "📦 Batch CSV Scoring",
            "🧠 Train on Any CSV",
            "📊 Model Arena & Feature Drivers",
            "🗄️ SQLite Audit Log",
        ]
    )

    with tab_predict:
        col_form, col_result = st.columns([1.2, 1.0], gap="large")

        with col_form:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            header_col, gt_col = st.columns([2, 1])
            header_col.subheader("Customer Profile")
            if defaults["actual_churn"] != "Unknown":
                gt_col.info(f"Ground Truth: **{defaults['actual_churn']}**")

            c1, c2, c3 = st.columns(3)
            with c1:
                customer_id = st.text_input("Customer ID", value=defaults["customerID"])
                gender = st.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(defaults["gender"]))
                senior = st.selectbox("Senior Citizen", ["No", "Yes"], index=["No", "Yes"].index(defaults["SeniorCitizen"]))
                partner = st.selectbox("Partner", ["Yes", "No"], index=["Yes", "No"].index(defaults["Partner"]))
                dependents = st.selectbox("Dependents", ["No", "Yes"], index=["No", "Yes"].index(defaults["Dependents"]))
                tenure = st.slider("Tenure (months)", 0, 72, int(defaults["tenure"]))
            with c2:
                phone_service = st.selectbox("Phone Service", ["Yes", "No"], index=["Yes", "No"].index(defaults["PhoneService"]))
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"], index=["No", "Yes", "No phone service"].index(defaults["MultipleLines"]))
                internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], index=["Fiber optic", "DSL", "No"].index(defaults["InternetService"]))
                online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(defaults["OnlineSecurity"]))
                online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(defaults["OnlineBackup"]))
                device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(defaults["DeviceProtection"]))
            with c3:
                tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(defaults["TechSupport"]))
                streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"], index=["Yes", "No", "No internet service"].index(defaults["StreamingTV"]))
                streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"], index=["Yes", "No", "No internet service"].index(defaults["StreamingMovies"]))
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(defaults["Contract"]))
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"], index=["Yes", "No"].index(defaults["PaperlessBilling"]))
                payment_method = st.selectbox(
                    "Payment Method",
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                    index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(defaults["PaymentMethod"]),
                )

            m1, m2 = st.columns(2)
            with m1:
                monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 300.0, float(defaults["MonthlyCharges"]), step=0.5)
            with m2:
                total_charges = st.number_input("Total Charges ($)", 0.0, 20000.0, float(defaults["TotalCharges"]), step=10.0)

            predict_clicked = st.button("🚀 Save Prediction to SQLite Audit Log", type="primary", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        payload = {
            "customerID": customer_id,
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        with col_result:
            pt_prob = predict_probs([payload], "pytorch", artifacts)[0]
            lr_prob = predict_probs([payload], "logistic_regression", artifacts)[0]
            rf_prob = predict_probs([payload], "random_forest", artifacts)[0]

            selected_prob = {
                "pytorch": pt_prob,
                "logistic_regression": lr_prob,
                "random_forest": rf_prob,
            }[primary_model]
            pred = int(selected_prob >= threshold)
            risk = classify_risk(selected_prob)

            if predict_clicked:
                pred_id = log_prediction(
                    customer_id=customer_id,
                    model_name=primary_model,
                    churn_probability=round(selected_prob, 4),
                    churn_prediction=pred,
                    risk_level=risk,
                    payload=payload,
                )
                st.toast(f"Logged prediction #{pred_id} to SQLite", icon="✅")

            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            badge_cls = f"risk-badge-{risk.lower()}"
            st.markdown(
                f"### Live Risk Assessment &nbsp; <span class='{badge_cls}'>{risk.upper()} RISK</span>",
                unsafe_allow_html=True,
            )

            k1, k2 = st.columns(2)
            k1.metric("Churn Probability", f"{selected_prob:.1%}")
            k2.metric("Decision", "Likely to Churn" if pred == 1 else "Likely to Retain")
            st.pyplot(render_risk_gauge(selected_prob, threshold), use_container_width=True)

            st.markdown("**3-Model Live Consensus**")
            c_df = pd.DataFrame(
                {
                    "Model": ["PyTorch ChurnMLP", "Logistic Regression", "Random Forest"],
                    "Probability": [f"{pt_prob:.1%}", f"{lr_prob:.1%}", f"{rf_prob:.1%}"],
                    "Call": [
                        "Churn" if pt_prob >= threshold else "Retain",
                        "Churn" if lr_prob >= threshold else "Retain",
                        "Churn" if rf_prob >= threshold else "Retain",
                    ],
                }
            )
            st.dataframe(c_df, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Interactive What-If Retention Simulator
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("### 🧪 What-If Retention Simulator")
            sim_contract = st.checkbox("Simulate 1-Year Contract Upgrade")
            sim_autopay = st.checkbox("Simulate Switch to Automatic Payment")
            sim_addons = st.checkbox("Simulate Bundle OnlineSecurity + TechSupport")

            sim_payload = dict(payload)
            if sim_contract:
                sim_payload["Contract"] = "One year"
            if sim_autopay:
                sim_payload["PaymentMethod"] = "Credit card (automatic)"
            if sim_addons and sim_payload["InternetService"] != "No":
                sim_payload["OnlineSecurity"] = "Yes"
                sim_payload["TechSupport"] = "Yes"

            sim_prob = predict_probs([sim_payload], primary_model, artifacts)[0]
            delta = sim_prob - selected_prob
            s1, s2 = st.columns(2)
            s1.metric("Simulated Churn Risk", f"{sim_prob:.1%}", delta=f"{delta:+.1%}", delta_color="inverse")
            s2.metric("New Risk Tier", classify_risk(sim_prob))
            st.markdown("</div>", unsafe_allow_html=True)

            drivers, actions = get_retention_playbook(payload)
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("**Key Risk Drivers & Retention Playbook**")
            for d in drivers:
                st.markdown(f"<div class='driver-item'>⚠️ {d}</div>", unsafe_allow_html=True)
            for a in actions:
                st.markdown(f"<div class='driver-item' style='border-left-color:#34d399;'>💡 {a}</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

    with tab_batch:
        st.subheader("Batch CSV & Excel Scoring & Risk Segmentation")
        bc1, bc2 = st.columns([2, 1])
        with bc1:
            uploaded = st.file_uploader(
                "Upload ANY CSV or Excel file (.csv, .xlsx, .xls)",
                type=["csv", "xlsx", "xls"],
            )
        with bc2:
            st.write("")
            st.write("")
            use_sample = st.button("⚡ Score 200 Real Telco Customers", use_container_width=True)
            if raw_df is not None:
                sample_csv = raw_df.drop(columns=["Churn"]).head(20).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Download Sample Telco CSV (20 Rows)",
                    data=sample_csv,
                    file_name="sample_telco_customers.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        df_in = (
            _read_tabular_file(uploaded)
            if uploaded is not None
            else (raw_df.sample(200, random_state=42) if use_sample and raw_df is not None else None)
        )
        if df_in is not None:
            required_cols = {
                "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
                "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
                "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
                "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
                "MonthlyCharges", "TotalCharges",
            }
            missing_cols = sorted(required_cols - set(df_in.columns))
            if not missing_cols:
                records = df_in.drop(columns=["Churn"], errors="ignore").to_dict(orient="records")
                probs = predict_probs(records, primary_model, artifacts)
                df_out = df_in.copy()
                df_out["churn_probability"] = [round(p, 4) for p in probs]
                df_out["churn_prediction"] = ["Yes" if p >= threshold else "No" for p in probs]
                df_out["risk_level"] = [classify_risk(p) for p in probs]

                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Customers Scored", len(df_out))
                b2.metric("High Risk (>=70%)", int((df_out["risk_level"] == "High").sum()))
                b3.metric("Medium Risk (40-70%)", int((df_out["risk_level"] == "Medium").sum()))
                b4.metric("Low Risk (<40%)", int((df_out["risk_level"] == "Low").sum()))

                st.dataframe(df_out.head(100), use_container_width=True)
                st.download_button(
                    "⬇️ Download Scored CSV",
                    data=df_out.to_csv(index=False).encode("utf-8"),
                    file_name="scored_churn_predictions.csv",
                    mime="text/csv",
                )
            else:
                st.info(
                    f"Custom schema detected (`{df_in.shape[0]:,}` rows × `{df_in.shape[1]}` columns). "
                    "Select your binary target column below to **Auto-Train & Score** this file with PyTorch!"
                )
                binary_candidates = [c for c in df_in.columns if df_in[c].nunique(dropna=True) == 2]
                if not binary_candidates:
                    col_summary = ", ".join(f"`{c}` ({df_in[c].nunique(dropna=True)} unique)" for c in df_in.columns)
                    st.warning(
                        f"No binary (2-class) target column detected in this file. "
                        f"Found columns: {col_summary}. "
                        "A binary classification model needs a 2-value target column (e.g., `Yes/No` or `0/1`)."
                    )
                    st.dataframe(df_in.head(5), use_container_width=True)
                else:
                    sc1, sc2 = st.columns(2)
                    with sc1:
                        b_target = st.selectbox("Target Column to Predict", binary_candidates, key="batch_target")
                    with sc2:
                        b_drops = st.multiselect(
                            "Exclude ID Columns (Optional)",
                            [c for c in df_in.columns if c != b_target],
                            key="batch_drops",
                        )
                    if st.button("⚡ Auto-Train & Score This File with PyTorch", type="primary"):
                        with st.spinner("Training PyTorch ChurnMLP on your file and scoring all rows..."):
                            b_res = train_on_custom_dataframe(
                                df_in, target_col=b_target, drop_cols=b_drops, epochs=20
                            )
                        X_all = b_res.preprocessor.transform(df_in[b_res.feature_columns]).astype("float32")
                        with torch.no_grad():
                            b_probs = b_res.pytorch_model.predict_proba(torch.tensor(X_all)).numpy().ravel()
                        df_out = df_in.copy()
                        df_out["pytorch_probability"] = [round(float(p), 4) for p in b_probs]
                        df_out["pytorch_prediction"] = [
                            b_res.positive_label if p >= threshold else b_res.negative_label for p in b_probs
                        ]
                        df_out["risk_level"] = [classify_risk(float(p)) for p in b_probs]

                        pt_m = b_res.metrics["PyTorch ChurnMLP"]
                        b1, b2, b3, b4 = st.columns(4)
                        b1.metric("Rows Scored", len(df_out))
                        b2.metric("PyTorch ROC-AUC", f"{pt_m['roc_auc']:.4f}")
                        b3.metric("High Risk (>=70%)", int((df_out["risk_level"] == "High").sum()))
                        b4.metric("Low Risk (<40%)", int((df_out["risk_level"] == "Low").sum()))

                        st.dataframe(df_out.head(100), use_container_width=True)
                        st.download_button(
                            "⬇️ Download Scored CSV",
                            data=df_out.to_csv(index=False).encode("utf-8"),
                            file_name="auto_scored_predictions.csv",
                            mime="text/csv",
                        )

    with tab_eval:
        st.subheader("Model Arena, Live Feature Drivers & EDA")
        if metrics_data:
            rows = [
                {
                    "Model": model_name,
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1-Score": m["f1_score"],
                    "Accuracy": m["accuracy"],
                    "ROC-AUC": m["roc_auc"],
                }
                for model_name, m in metrics_data["models"].items()
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        if rf_model is not None:
            st.pyplot(render_feature_importance_chart(preprocessor, rf_model), use_container_width=True)

        plot_files = [
            ("Model Comparison", "model_comparison_bar.png"),
            ("ROC Curves", "model_roc_curves.png"),
            ("Confusion Matrices", "model_confusion_matrices.png"),
            ("PyTorch Training Curves", "pytorch_training_curves.png"),
            ("Churn Class Distribution", "eda_churn_distribution.png"),
            ("Categorical Churn Rates", "eda_categorical_churn_rates.png"),
            ("Numeric Distributions", "eda_numeric_distributions.png"),
            ("Correlation Heatmap", "eda_correlation_heatmap.png"),
        ]
        for idx in range(0, len(plot_files), 2):
            c_left, c_right = st.columns(2)
            for col_widget, (title, fname) in zip([c_left, c_right], plot_files[idx : idx + 2]):
                fpath = PLOTS_DIR / fname
                if fpath.exists():
                    col_widget.image(str(fpath), caption=title, use_container_width=True)

    with tab_auto:
        st.subheader("Universal Auto-PyTorch Trainer (Train on Any Binary CSV)")
        st.caption(
            "Upload any tabular binary classification CSV (e.g., Disease.csv, Bank Churn, HR Attrition). "
            "The pipeline automatically infers numeric/categorical features, handles class imbalance, and trains PyTorch ChurnMLP + Baselines live."
        )
        custom_file = st.file_uploader("Upload Any CSV or Excel File", type=["csv", "xlsx", "xls"], key="auto_csv")
        if custom_file is not None:
            custom_df = _read_tabular_file(custom_file)
            st.write(f"**Loaded:** `{custom_df.shape[0]:,}` rows × `{custom_df.shape[1]}` columns")
            st.dataframe(custom_df.head(8), use_container_width=True)

            ac1, ac2, ac3 = st.columns(3)
            with ac1:
                binary_candidates = [c for c in custom_df.columns if custom_df[c].nunique(dropna=True) == 2]
                default_idx = custom_df.columns.get_loc(binary_candidates[-1]) if binary_candidates else len(custom_df.columns) - 1
                target_col = st.selectbox("Target Column (Binary)", list(custom_df.columns), index=int(default_idx))
            with ac2:
                remaining_cols = [c for c in custom_df.columns if c != target_col]
                drop_cols = st.multiselect("Exclude ID / Non-Feature Columns", remaining_cols)
            with ac3:
                epochs_val = st.slider("PyTorch Epochs", min_value=10, max_value=60, value=25, step=5)

            if st.button("🚀 Train PyTorch ChurnMLP & Baselines on This CSV", type="primary"):
                try:
                    with st.spinner("Preprocessing features and training PyTorch, Logistic Regression, and Random Forest..."):
                        res = train_on_custom_dataframe(
                            custom_df,
                            target_col=target_col,
                            drop_cols=drop_cols,
                            epochs=epochs_val,
                        )
                    st.session_state["auto_train_result"] = res
                    st.session_state["auto_train_df"] = custom_df
                    st.success(
                        f"Training complete! Train={res.n_train}, Test={res.n_test} | "
                        f"Positive Class='{res.positive_label}', Negative Class='{res.negative_label}'"
                    )
                except Exception as exc:
                    st.error(f"Could not train on this CSV: {exc}")

            if "auto_train_result" in st.session_state:
                res = st.session_state["auto_train_result"]
                m_rows = [
                    {
                        "Model": m_name,
                        "Precision": m["precision"],
                        "Recall": m["recall"],
                        "F1-Score": m["f1_score"],
                        "Accuracy": m["accuracy"],
                        "ROC-AUC": m["roc_auc"],
                    }
                    for m_name, m in res.metrics.items()
                ]
                st.dataframe(pd.DataFrame(m_rows), use_container_width=True, hide_index=True)

                fig_loss, ax_loss = plt.subplots(figsize=(7, 3.0))
                fig_loss.patch.set_facecolor("#0f172a")
                ax_loss.set_facecolor("#0f172a")
                ax_loss.plot(range(1, len(res.train_losses) + 1), res.train_losses, color="#60a5fa", lw=2)
                ax_loss.set_title("Custom PyTorch Training Loss", color="#e2e8f0")
                ax_loss.set_xlabel("Epoch", color="#94a3b8")
                ax_loss.set_ylabel("BCEWithLogitsLoss", color="#94a3b8")
                ax_loss.tick_params(colors="#cbd5e1")
                fig_loss.tight_layout()
                st.pyplot(fig_loss, use_container_width=True)

                # Score dataset with the newly trained PyTorch model
                score_df = st.session_state["auto_train_df"]
                X_all = res.preprocessor.transform(score_df[res.feature_columns]).astype("float32")
                with torch.no_grad():
                    all_probs = res.pytorch_model.predict_proba(torch.tensor(X_all)).numpy().ravel()
                scored_out = score_df.copy()
                scored_out["pytorch_probability"] = [round(float(p), 4) for p in all_probs]
                scored_out["pytorch_prediction"] = [
                    res.positive_label if p >= 0.5 else res.negative_label for p in all_probs
                ]
                st.download_button(
                    "⬇️ Download Scored Custom CSV (PyTorch Predictions)",
                    data=scored_out.to_csv(index=False).encode("utf-8"),
                    file_name="custom_pytorch_scored.csv",
                    mime="text/csv",
                )

    with tab_history:
        st.subheader("SQLite Prediction Audit Log")
        stats = get_prediction_stats()
        s1, s2, s3 = st.columns(3)
        s1.metric("Total Predictions Logged", stats["total_predictions"])
        s2.metric("Average Churn Probability", f"{stats['avg_probability']:.1%}")
        s3.metric("Predicted Churners", stats["predicted_churners"])

        records = get_recent_predictions(limit=100)
        if records:
            df_hist = pd.DataFrame(records).drop(columns=["payload_json"])
            st.dataframe(df_hist, use_container_width=True, hide_index=True)
        else:
            st.info("No predictions logged yet. Click 'Save Prediction to SQLite Audit Log' in the first tab!")


if __name__ == "__main__":
    main()
