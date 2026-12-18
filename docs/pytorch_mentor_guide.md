# PyTorch Step-by-Step Mentor Guide

This guide explains every PyTorch concept used in our Customer Churn Prediction System (`src/models/dataset.py`, `src/models/churn_net.py`, and `src/models/train.py`).

---

## 1. Tensors: The Fundamental Data Structure

A `torch.Tensor` is a multi-dimensional array similar to a NumPy `ndarray`, with two key superpowers:
1. It can run on GPUs (`tensor.to("cuda")`) as well as CPUs.
2. It tracks operations for automatic differentiation (`autograd`).

In tabular churn prediction:
- **Feature matrix `X`** has shape `(N, D)` where `N` is the number of customers and `D` is the number of preprocessed features, with `dtype=torch.float32`.
- **Target vector `y`** has shape `(N, 1)` (`unsqueeze(1)` converts `(N,)` into `(N, 1)` so it matches the model's `(batch_size, 1)` output).

---

## 2. `Dataset` and `DataLoader` (`src/models/dataset.py`)

PyTorch separates **how data is indexed** (`Dataset`) from **how data is batched and shuffled** (`DataLoader`):

- **`ChurnTabularDataset(Dataset)`**:
  - `__len__(self)` returns total number of rows.
  - `__getitem__(self, idx)` returns one `(features_row, label)` tuple.
- **`DataLoader`**:
  - Groups individual samples into mini-batches (e.g. `batch_size=64`).
  - `shuffle=True` for training so each epoch sees batches in a different random order (preventing the model from memorizing row order).
  - `shuffle=False` for validation and test so evaluation is deterministic.

---

## 3. Building the Neural Network (`src/models/churn_net.py`)

Our `ChurnMLP` subclasses `nn.Module` and stacks hidden blocks:

```text
Input (D) -> [Linear -> BatchNorm1d -> ReLU -> Dropout] x 3 -> Linear(32 -> 1) -> Raw Logit
```

### Why each layer?
- **`nn.Linear(in_features, out_features)`**: Computes $y = xW^T + b$, learning linear combinations of input features. We initialize weights with **Kaiming (He) normal initialization**, which is mathematically matched to ReLU activations to keep signal variance stable across layers.
- **`nn.BatchNorm1d(hidden_dim)`**: Normalizes each mini-batch's activations to zero mean and unit variance, then applies learned scale ($\gamma$) and shift ($\beta$). This stabilizes and speeds up training.
- **`nn.ReLU()`**: Rectified Linear Unit $\max(0, z)$. Introduces non-linearity so the network can learn complex interactions (e.g., high monthly charges *only* causing churn when tenure is low).
- **`nn.Dropout(p=0.30)`**: During training (`model.train()`), randomly zeroes 30% of activations to prevent co-adaptation and overfitting. Automatically disabled during `model.eval()`.
- **Output `nn.Linear(32, 1)` (No Sigmoid inside `forward`)**: Outputs a raw **logit** $z \in (-\infty, +\infty)$. We apply `torch.sigmoid(logits)` only during inference (`predict_proba`).

---

## 4. Loss Function & Class Imbalance (`BCEWithLogitsLoss`)

Customer churn is imbalanced (~26.5% churn, ~73.5% non-churn). If a model predicts "No Churn" for everyone, it gets 73.5% accuracy while missing 100% of churners!

We solve this using **`nn.BCEWithLogitsLoss(pos_weight=...)`**:
1. **Numerical Stability**: Combining `Sigmoid + Binary Cross-Entropy` into one operation uses the log-sum-exp trick, avoiding floating-point underflow/overflow.
2. **Class Imbalance**: Setting `pos_weight = n_neg / n_pos` (~2.77) multiplies the loss on positive (churn) examples by ~2.77, penalizing false negatives proportionally more than false positives.

---

## 5. Backpropagation & Optimizer (`AdamW` + `ReduceLROnPlateau`)

Inside each training step:
1. `optimizer.zero_grad()` — Clears gradients from the previous batch (PyTorch accumulates gradients by default).
2. `logits = model(X_batch)` — **Forward pass**: computes predictions.
3. `loss = criterion(logits, y_batch)` — Computes scalar loss.
4. `loss.backward()` — **Backpropagation**: PyTorch's `autograd` walks the computation graph backward using the chain rule and populates `.grad` on every parameter.
5. `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)` — Prevents exploding gradients.
6. `optimizer.step()` — Updates weights using **AdamW** (Adam with decoupled weight decay `1e-4` for L2 regularization).
7. `scheduler.step(val_auc)` — Halves the learning rate if validation ROC-AUC plateaus for 4 epochs.

---

## 6. Training Loop, `eval()` Mode, and Checkpointing

- **`model.train()`**: Enables `Dropout` and updates `BatchNorm1d` running statistics.
- **`model.eval()` + `with torch.no_grad():`**: Disables `Dropout`, freezes `BatchNorm1d` running stats, and disables gradient tracking (saving memory and compute during validation/inference).
- **Early Stopping & Checkpointing**: Whenever `val_auc` improves, we save `model.state_dict()` plus architecture metadata to `artifacts/models/churn_mlp.pt`. If `val_auc` does not improve for 10 consecutive epochs, training stops early to prevent overfitting.
