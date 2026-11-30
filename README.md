# Stock Closing Price Forecasting Using Vanilla RNN and LSTM (`BBCA.JK`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1mn9-45y6VTLEIQ5HI9UqYTi2ohOeT7aW?usp=sharing)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-RNN%20%7C%20LSTM-ee4c2c)

Structured project documentation for comparing **Vanilla RNN** and **Long Short-Term Memory (LSTM)** networks in PyTorch for next-day stock closing price forecasting on Indonesian blue-chip equity data (`BBCA.JK`).

## Table of Contents
1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)

---

## 1. Introduction

Recurrent Neural Networks (RNNs) and Long Short-Term Memory (LSTM) networks are deep learning architectures designed to model sequential and time-dependent data. While a **Vanilla RNN** propagates a single recurrent hidden state across time steps—making it susceptible to vanishing gradients over longer sequences—an **LSTM** introduces gated memory cells (input, forget, and output gates) that regulate information retention and capture longer-term temporal patterns.

This project implements and benchmarks a **2-layer Vanilla RNN** against a **2-layer LSTM** in PyTorch using historical adjusted closing prices of **PT Bank Central Asia Tbk (`BBCA.JK`)**. Both models share identical preprocessing, hyperparameters, loss functions, and random seeds to provide a controlled comparison of training convergence and out-of-sample forecasting accuracy.

### Key Objectives
- Construct an end-to-end univariate time-series forecasting pipeline using a 60-trading-day sliding window.
- Prevent temporal data leakage through chronological splitting and training-only feature scaling.
- Compare **Vanilla RNN** and **LSTM** generalization on unseen test data using **RMSE** and **MAE**.
- Produce a next-trading-day closing price forecast from the latest 60-day window.

---

## 2. Case Description

### Problem Formulation
Given a lookback window of $T = 60$ consecutive historical daily adjusted closing prices $[p_{t-59}, p_{t-58}, \dots, p_t]$, the objective is to predict the next trading day's adjusted closing price $\hat{p}_{t+1}$:

$$\hat{p}_{t+1} = f_{\theta}\big(p_{t-59}, p_{t-58}, \dots, p_t\big)$$

### Architecture & Training Setup
- **Task Type:** Univariate many-to-one sequence regression.
- **Target Ticker:** `BBCA.JK` (selected via `PREFERRED_STOCK = "BBCA"`).
- **Model (`StockForecaster`):**
  - **Recurrent Backbone:** Configurable `nn.RNN` or `nn.LSTM` (`input_size=1`, `hidden_size=64`, `num_layers=2`, `dropout=0.2`, `batch_first=True`).
  - **Regression Head:** `nn.Linear(64, 1)` applied to the last time step hidden state (`out[:, -1, :]`).
- **Optimization & Reproducibility:**
  - Loss Function: `nn.MSELoss()`
  - Optimizer: `torch.optim.Adam(..., lr=1e-3)`
  - Gradient Clipping: `torch.nn.utils.clip_grad_norm_(..., max_norm=1.0)`
  - Epochs: `30` | Batch Size: `32` | Random Seed: `42` | Execution Device: `cpu`

---

## 3. Data Description

### Dataset Source
The notebook downloads the Kaggle dataset **`rischan/indonesia-popular-stocks`** via `kagglehub`, containing 10 CSV files under `10_popular_indonesian_stock/`:
- `ASII.JK.csv`, `BBCA.JK.csv`, `BBNI.JK.csv`, `BBRI.JK.csv`, `BMRI.JK.csv`, `ICBP.JK.csv`, `INDF.JK.csv`, `TLKM.JK.csv`, `UNTR.JK.csv`, `UNVR.JK.csv`

### Selected Series Summary (`BBCA.JK`)

| Attribute | Value |
| :--- | :--- |
| **Selected Stock** | `BBCA.JK` |
| **Columns Used** | `Date` (datetime), `Adj Close` (float32, IDR) |
| **Total Rows** | `3,991` trading days |
| **Date Range** | `2004-06-08` to `2020-07-03` |
| **Data Cleaning** | `dropna(subset=[date_col, price_col])` sorted ascending by `Date` |
| **Window Length (`SEQ_LEN`)** | `60` days |

### Sample Records (First 5 Rows)

| Index | Date | Adj Close (IDR) |
| :---: | :--- | ---: |
| 0 | `2004-06-08` | `438.253326` |
| 1 | `2004-06-09` | `444.425873` |
| 2 | `2004-06-10` | `444.425873` |
| 3 | `2004-06-11` | `444.425873` |
| 4 | `2004-06-14` | `438.253326` |

### Train / Test Split & Scaling
- **Chronological Split (80% / 20%):** `split_idx = int(len(prices) * 0.8)` produces `3,192` training rows and `799` test target dates.
- **Window Continuity:** `test_raw = prices[split_idx - SEQ_LEN:]` prepends the final 60 days of the training range so the first test prediction starts seamlessly at `split_idx`.
- **Leakage-Free Scaling:** `MinMaxScaler(feature_range=(0, 1))` is fit only on `train_raw` and applied to `test_raw` via `transform()`.
- **Sequence Counts:**
  - Training sequences: `3,132` (`shuffle=True`)
  - Test sequences: `799` (`shuffle=False`)

---

## 4. Performance Analysis

### Training Loss Progression (Scaled MSE)

| Epoch | Vanilla RNN Train MSE | LSTM Train MSE |
| :---: | :---: | :---: |
| `01 / 30` | `0.018833` | `0.035793` |
| `10 / 30` | `0.000306` | `0.000394` |
| `20 / 30` | `0.000259` | `0.000281` |
| `30 / 30` | `0.000209` | `0.000267` |

Both models experience a sharp drop in MSE between Epoch 1 and Epoch 2 before stabilizing near zero through Epoch 30. Although Vanilla RNN achieves a slightly lower final training MSE (`0.000209` vs. `0.000267`), LSTM generalizes substantially better on unseen test data.

### Test Set Evaluation (Inverse-Transformed to IDR)

| Model | Test RMSE (IDR) | Test MAE (IDR) |
| :--- | ---: | ---: |
| **Vanilla RNN** | `3,169.92` | `2,554.05` |
| **LSTM** | `2,031.37` | `1,609.72` |

- **Relative Improvement:** Switching from Vanilla RNN to LSTM reduces **RMSE by ~35.9%** and **MAE by ~37.0%**.

### Visual Comparison

![Training Loss and BBCA.JK Next-Day Forecast Comparison](assets/performance_comparison.png)

### Key Analytical Findings
1. **Stronger Trend & Shock Tracking (LSTM):** Across the test period (`~2017-05` to `2020-07`), LSTM tracks upward momentum and the sharp early-2020 market sell-off/rebound noticeably closer to actual prices than Vanilla RNN.
2. **Out-of-Range Scaling Underestimation:** Both models follow actual prices closely around Rp 17,000–20,000 in 2017, then systematically underpredict as `BBCA.JK` rallies toward ~Rp 34,000 in 2019–early 2020. Because `MinMaxScaler` was fit exclusively on 2004–2017 prices, test values exceed `1.0` in scaled space, where bounded recurrent activations (`tanh`/`sigmoid`) struggle to extrapolate linearly beyond the training ceiling.
3. **Next-Day Forecast (`2020-07-03`):**
   - **Last Actual Close (`2020-07-03`):** `Rp 29,350.00`
   - **LSTM Predicted Next Trading Day Close:** `Rp 26,300.10`

---

## 5. Coding

### Repository Structure
```text
lstm-stock-forecasting/
├── assets/
│   └── performance_comparison.png
├── LSTM_Stock.ipynb
├── requirements.txt
└── README.md
```

### Environment Setup
```bash
pip install -r requirements.txt
```

### Notebook Pipeline (`LSTM_Stock.ipynb`)

#### Cell 1 — Imports, Seed & Device Configuration
```python
!pip install -q kagglehub

import os
import glob
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
```

#### Cell 2 — Dataset Download & Stock Selection
```python
path = kagglehub.dataset_download("rischan/indonesia-popular-stocks")
csv_files = sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True))

print("File CSV ditemukan:")
for f in csv_files:
    print(" -", os.path.relpath(f, path))

PREFERRED_STOCK = "BBCA"
target_file = next((f for f in csv_files if PREFERRED_STOCK.lower() in os.path.basename(f).lower()), csv_files[0])
df = pd.read_csv(target_file)

ticker_col = next((c for c in df.columns if c.lower() in {"ticker", "symbol", "stock", "code", "emiten"}), None)
if ticker_col:
    available = df[ticker_col].dropna().unique()
    chosen_ticker = next((t for t in available if PREFERRED_STOCK.lower() in str(t).lower()), available[0])
    df = df[df[ticker_col] == chosen_ticker].copy()
    stock_name = str(chosen_ticker)
else:
    stock_name = os.path.splitext(os.path.basename(target_file))[0]

date_col = next(c for c in df.columns if "date" in c.lower() or "time" in c.lower())
price_col = next(
    (c for c in df.columns if c.lower() in {"adj close", "adj_close", "adjusted close"}),
    next(c for c in df.columns if "close" in c.lower())
)

df[date_col] = pd.to_datetime(df[date_col])
df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
df = df.dropna(subset=[date_col, price_col]).sort_values(date_col).reset_index(drop=True)

print(f"\nSelected Stock : {stock_name}")
print(f"Columns Used   : Date='{date_col}', Price='{price_col}'")
print(f"Total Rows     : {len(df)}")
print(f"Date Range     : {df[date_col].min().date()} to {df[date_col].max().date()}")
df[[date_col, price_col]].head()
```

#### Cell 3 — Sliding Window Preprocessing & DataLoaders
```python
SEQ_LEN = 60
BATCH_SIZE = 32

prices = df[price_col].values.reshape(-1, 1).astype(np.float32)
split_idx = int(len(prices) * 0.8)

train_raw = prices[:split_idx]
test_raw = prices[split_idx - SEQ_LEN:]
test_dates = df[date_col].iloc[split_idx:].values

scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_raw).squeeze(-1)
test_scaled = scaler.transform(test_raw).squeeze(-1)

class SequenceDataset(Dataset):
    def __init__(self, series, seq_len):
        self.data = torch.tensor(series, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len].unsqueeze(-1)
        y = self.data[idx + self.seq_len].unsqueeze(-1)
        return x, y

train_loader = DataLoader(SequenceDataset(train_scaled, SEQ_LEN), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(SequenceDataset(test_scaled, SEQ_LEN), batch_size=BATCH_SIZE, shuffle=False)

print(f"Train sequences: {len(train_loader.dataset)} | Test sequences: {len(test_loader.dataset)}")
```

#### Cell 4 — Model Architecture, Training & Evaluation
```python
class StockForecaster(nn.Module):
    def __init__(self, cell_type="LSTM", input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        rnn_cls = nn.LSTM if cell_type == "LSTM" else nn.RNN
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        last_hidden = out[:, -1, :]
        return self.fc(last_hidden)

def train_and_evaluate(cell_type, epochs=30, lr=1e-3):
    torch.manual_seed(SEED)
    model = StockForecaster(cell_type=cell_type).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loss_history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            preds = model(x_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * x_batch.size(0)

        avg_loss = total_loss / len(train_loader.dataset)
        loss_history.append(avg_loss)
        if epoch == 1 or epoch % 10 == 0:
            print(f"[{cell_type}] Epoch {epoch:02d}/{epochs} | Train MSE: {avg_loss:.6f}")

    model.eval()
    preds_scaled, actuals_scaled = [], []
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            preds_scaled.append(model(x_batch.to(device)).cpu().numpy())
            actuals_scaled.append(y_batch.numpy())

    preds = scaler.inverse_transform(np.vstack(preds_scaled))
    actuals = scaler.inverse_transform(np.vstack(actuals_scaled))
    rmse = np.sqrt(mean_squared_error(actuals, preds))
    mae = mean_absolute_error(actuals, preds)

    return model, loss_history, preds, actuals, rmse, mae

EPOCHS = 30
rnn_model, rnn_losses, rnn_preds, actuals, rnn_rmse, rnn_mae = train_and_evaluate("RNN", epochs=EPOCHS)
print()
lstm_model, lstm_losses, lstm_preds, _, lstm_rmse, lstm_mae = train_and_evaluate("LSTM", epochs=EPOCHS)

print("\n=== Test Set Comparison ===")
print(f"Vanilla RNN -> RMSE: {rnn_rmse:,.2f} | MAE: {rnn_mae:,.2f}")
print(f"LSTM        -> RMSE: {lstm_rmse:,.2f} | MAE: {lstm_mae:,.2f}")
```

#### Cell 5 — Visualization & Next-Day Inference
```python
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150)

epochs_range = range(1, EPOCHS + 1)
axes[0].plot(epochs_range, rnn_losses, label="Vanilla RNN", color="#888888", linestyle="--", linewidth=1.6)
axes[0].plot(epochs_range, lstm_losses, label="LSTM", color="#111111", linewidth=1.8)
axes[0].set_title("Training Loss (MSE)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE Loss")
axes[0].legend(frameon=False)
axes[0].grid(True, linestyle=":", alpha=0.5)
axes[0].spines[["top", "right"]].set_visible(False)

axes[1].plot(test_dates, actuals, label="Actual", color="#111111", linewidth=1.8)
axes[1].plot(test_dates, lstm_preds, label=f"LSTM (RMSE: {lstm_rmse:,.1f})", color="#1f77b4", linewidth=1.5)
axes[1].plot(test_dates, rnn_preds, label=f"RNN (RMSE: {rnn_rmse:,.1f})", color="#999999", linestyle="--", linewidth=1.3)
axes[1].set_title(f"{stock_name} — Next-Day Closing Price Forecast (Test Set)")
axes[1].set_xlabel("Date")
axes[1].set_ylabel("Price (IDR)")
axes[1].legend(frameon=False)
axes[1].grid(True, linestyle=":", alpha=0.5)
axes[1].spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.show()

last_window = torch.tensor(test_scaled[-SEQ_LEN:], dtype=torch.float32).view(1, SEQ_LEN, 1).to(device)
lstm_model.eval()
with torch.no_grad():
    next_day_scaled = lstm_model(last_window).cpu().numpy()
next_day_price = scaler.inverse_transform(next_day_scaled)[0, 0]

print(f"Last Actual Close ({df[date_col].iloc[-1].date()}): Rp {prices[-1, 0]:,.2f}")
print(f"LSTM Predicted Next Trading Day Close     : Rp {next_day_price:,.2f}")
```
