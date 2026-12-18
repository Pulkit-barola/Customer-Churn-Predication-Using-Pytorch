# Senior ML Engineer Interview Questions & Answers

### 1. Why did you use `BCEWithLogitsLoss` instead of adding `nn.Sigmoid()` to the model and using `BCELoss`?
**Answer:** `BCEWithLogitsLoss` fuses the sigmoid activation and binary cross-entropy into a single numerically stable operation using the log-sum-exp trick. When logits are very large or very negative, computing `sigmoid(z)` followed by `log(p)` can underflow to `log(0) = -inf`, causing `NaN` gradients. Fusing them avoids this instability and also lets us pass `pos_weight` cleanly.

### 2. How did you handle class imbalance in this churn dataset?
**Answer:** The Telco dataset has ~26.5% churners and ~73.5% non-churners. Instead of naive accuracy, we:
1. Used **stratified** train/validation/test splits so every split preserves the ~26.5% positive rate.
2. Passed `pos_weight = n_negative / n_positive` (~2.77) to `BCEWithLogitsLoss` in PyTorch, and `class_weight="balanced"` to Logistic Regression and Random Forest.
3. Evaluated using **ROC-AUC, Recall, Precision, F1-score, and Confusion Matrix** rather than accuracy alone.

### 3. Why is fitting the `ColumnTransformer` (imputer, scaler, encoder) on the full dataset before splitting a critical bug?
**Answer:** That causes **data leakage**. If `StandardScaler` or `SimpleImputer` sees validation or test rows during `fit()`, test set mean/variance/median leak into the training pipeline, producing optimistically biased evaluation metrics. In `src/data/preprocess.py`, we split first and call `fit_transform()` **only** on `X_train`, then `transform()` on `X_val` and `X_test`.

### 4. What is the difference between `model.train()` and `model.eval()` in PyTorch?
**Answer:** `model.train()` enables `Dropout` (randomly zeroing activations) and updates `BatchNorm1d` running mean/variance using the current mini-batch. `model.eval()` disables `Dropout` and freezes `BatchNorm1d` to use the learned population running statistics, ensuring deterministic predictions.

### 5. Why do we call `optimizer.zero_grad()` before `loss.backward()`?
**Answer:** PyTorch accumulates gradients into `.grad` buffers by default (useful for gradient accumulation across micro-batches). If we do not zero them at the start of each step, gradients from previous batches add onto the current batch's gradients and corrupt optimization.

### 6. Why compare a Deep Learning MLP against Logistic Regression and Random Forest on tabular data?
**Answer:** On medium-sized tabular datasets (~7,000 rows), well-regularized linear models and tree ensembles are very strong baselines and often match or rival neural networks. Benchmarking against them validates whether the neural network's added complexity is justified, establishes a performance floor, and gives stakeholders interpretable alternatives.

### 7. In customer churn, which metric matters more: Precision or Recall?
**Answer:** It depends on the business cost of retention offers vs. losing a customer. Usually, losing a customer (False Negative) is much more expensive than sending a targeted retention discount (False Positive), so **Recall** on the churn class and **ROC-AUC** (for ranking customers by risk) are prioritized, with the decision threshold tuned to match the retention budget.

### 8. How does `ReduceLROnPlateau` paired with Early Stopping improve training?
**Answer:** `ReduceLROnPlateau` lowers the learning rate when validation ROC-AUC stops improving, allowing the optimizer to settle into sharper minima. If validation ROC-AUC still does not improve after `patience=10` epochs, early stopping halts training and we retain the checkpoint with the highest validation ROC-AUC.
