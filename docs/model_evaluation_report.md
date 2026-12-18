# Model Evaluation Report — Customer Churn Prediction

## 1. Dataset & Split Summary
- **Dataset:** IBM Telco Customer Churn (`7,043` rows, `21` columns, `0` duplicate rows)
- **Data Cleaning:** `11` rows with blank `TotalCharges` (`" "`) coerced to `NaN` and median-imputed inside the training-only `ColumnTransformer`.
- **Class Imbalance:** `5,174` Non-Churn (`73.46%`) vs. `1,869` Churn (`26.54%`).
- **Stratified Split:**
  - Train: `4,788` samples (`56` engineered + encoded features, `pos_weight = 2.767`)
  - Validation: `846` samples
  - Test (Held-Out): `1,409` samples (`26.54%` positive rate)

---

## 2. Exploratory Data Analysis Highlights
- **Contract Type:** Month-to-month customers churn at **42.71%**, compared to **11.27%** for One-year and **2.83%** for Two-year contracts.
- **Internet Service:** Fiber optic customers churn at **41.89%**, compared to **18.96%** for DSL and **7.40%** for no internet service.
- **Payment Method:** Electronic check users churn at **45.29%**, whereas automatic bank transfer (**16.71%**) and automatic credit card (**15.24%**) have much lower churn.
- **Paperless Billing:** Paperless billing customers churn at **33.57%** vs. **16.33%** for paper billing.

---

## 3. Test Set Model Comparison (`n = 1,409`, threshold = `0.50`)

| Model | Precision | Recall | F1-Score | Accuracy | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **PyTorch ChurnMLP** | 0.5000 | **0.8342** | 0.6253 | 0.7346 | **0.8465** |
| **Logistic Regression** | 0.5068 | 0.7968 | 0.6195 | 0.7402 | 0.8462 |
| **Random Forest** | **0.5337** | 0.7834 | **0.6349** | **0.7608** | 0.8439 |

---

## 4. Confusion Matrices (Test Set)

- **PyTorch ChurnMLP:** `[[723, 312], [62, 312]]` (TN=723, FP=312, FN=62, TP=312)
- **Logistic Regression:** `[[745, 290], [76, 298]]` (TN=745, FP=290, FN=76, TP=298)
- **Random Forest:** `[[779, 256], [81, 293]]` (TN=779, FP=256, FN=81, TP=293)

---

## 5. Key Takeaways
1. **PyTorch `ChurnMLP`** achieved the highest **ROC-AUC (0.8465)** and highest **Recall (83.42%)**, identifying 312 out of 374 actual churners on the held-out test set.
2. **Random Forest** achieved the highest **Precision (53.37%)** and **F1-Score (0.6349)** at the default 0.50 threshold.
3. **Production Recommendation:** Use `ChurnMLP` for churn-risk ranking and high-recall retention campaigns; tune the decision threshold via the FastAPI `/predict` `threshold` parameter or Streamlit slider to match retention outreach capacity.

Generated plots are saved in `artifacts/plots/`:
- `eda_churn_distribution.png`
- `eda_numeric_distributions.png`
- `eda_categorical_churn_rates.png`
- `eda_correlation_heatmap.png`
- `pytorch_training_curves.png`
- `model_roc_curves.png`
- `model_confusion_matrices.png`
- `model_comparison_bar.png`
