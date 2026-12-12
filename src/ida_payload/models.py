"""Model definitions, preprocessing helpers, and training utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from ida_payload.features import build_raw_windows, feature_columns
from ida_payload.metrics import compute_metrics


def split_by_datasets(feat_df: pd.DataFrame, train_ds: list[str], test_ds: list[str]):
    feat_cols = feature_columns()
    train = feat_df[feat_df["dataset"].isin(train_ds)].copy()
    test = feat_df[feat_df["dataset"].isin(test_ds)].copy()
    X_train = train[feat_cols].to_numpy(dtype=float)
    y_train = train["mass_g"].to_numpy(dtype=float)
    X_test = test[feat_cols].to_numpy(dtype=float)
    y_test = test["mass_g"].to_numpy(dtype=float)
    return train, test, X_train, y_train, X_test, y_test


def scale_xy(X_train, y_train, X_test):
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    Xtr = x_scaler.fit_transform(X_train)
    Xte = x_scaler.transform(X_test)
    ytr = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    return Xtr, ytr, Xte, x_scaler, y_scaler


def inverse_y(y_scaled: np.ndarray, y_scaler: StandardScaler) -> np.ndarray:
    return y_scaler.inverse_transform(y_scaled.reshape(-1, 1)).ravel()


def make_mlp(random_state: int = 42) -> MLPRegressor:
    # As specified: 2 hidden layers 512-512, ReLU, Adam, lr=1e-3, 150 epochs, MSE loss.
    return MLPRegressor(
        hidden_layer_sizes=(512, 512),
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        max_iter=150,
        random_state=random_state,
        early_stopping=False,
        tol=0.0,
        n_iter_no_change=150,
        batch_size="auto",
        shuffle=True,
    )


def make_svr(C: float = 100.0) -> SVR:
    return SVR(kernel="rbf", C=C, gamma="scale", epsilon=0.1)


def make_rf(random_state: int = 42) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=400,
        random_state=random_state,
        n_jobs=-1,
        min_samples_leaf=1,
    )


def tune_svr_c(X_train, y_train, train_datasets, feat_df, random_state: int = 42) -> float:
    """Small deterministic C search using leave-one-dataset-out on train datasets."""
    candidates = [1.0, 10.0, 100.0, 300.0]
    if len(train_datasets) < 2:
        return 100.0
    val_ds = [train_datasets[-1]]
    sub_train_ds = train_datasets[:-1]
    _, _, Xtr, ytr, Xva, yva = split_by_datasets(feat_df, sub_train_ds, val_ds)
    Xtr_s, ytr_s, Xva_s, _xsc, ysc = scale_xy(Xtr, ytr, Xva)
    best_c, best_mae = candidates[0], float("inf")
    for C in candidates:
        model = make_svr(C=C)
        model.fit(Xtr_s, ytr_s)
        pred = inverse_y(model.predict(Xva_s), ysc)
        mae = float(mean_absolute_error(yva, pred))
        print(
            f"    SVR tune C={C}: val MAE={mae:.3f} g "
            f"(val={val_ds}, subtrain={sub_train_ds})"
        )
        if mae < best_mae:
            best_mae, best_c = mae, C
    return float(best_c)


def evaluate_feature_model(
    name: str,
    model,
    feat_df: pd.DataFrame,
    train_ds: list[str],
    test_ds: list[str],
    paper_reproducing: str,
) -> dict:
    train, test, X_train, y_train, X_test, y_test = split_by_datasets(feat_df, train_ds, test_ds)
    Xtr, ytr, Xte, _xsc, ysc = scale_xy(X_train, y_train, X_test)
    model.fit(Xtr, ytr)
    pred = inverse_y(model.predict(Xte), ysc)
    res = compute_metrics(y_test, pred)
    row = {
        "paper_reproducing": paper_reproducing,
        "model": name,
        "train_datasets": "+".join(train_ds),
        "test_datasets": "+".join(test_ds),
        "n_train": len(train),
        "n_test": len(test),
        **res,
    }
    print(
        f"  {name}: MAE={res['MAE_g']:.2f}g RMSE={res['RMSE_g']:.2f}g "
        f"Acc@15={res['Accuracy_15g_pct']:.2f}% Acc@50={res['Accuracy_50g_pct']:.2f}%"
    )
    return row, y_test, pred, test


def train_lstm(
    raw_df: pd.DataFrame,
    train_ds: list[str],
    test_ds: list[str],
    n_cycles: int = 5,
    seq_len: int = 512,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    random_state: int = 42,
):
    """Train a small LSTM on raw windowed series."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    X_all, y_all, meta = build_raw_windows(raw_df, n_cycles=n_cycles, window_len=None)
    full_len = X_all.shape[1]
    if full_len >= seq_len:
        idx = np.linspace(0, full_len - 1, seq_len, dtype=int)
        X_all = X_all[:, idx, :]
    else:
        pad = np.zeros((X_all.shape[0], seq_len - full_len, X_all.shape[2]), dtype=float)
        X_all = np.concatenate([X_all, pad], axis=1)

    meta = meta.copy()
    meta["row"] = np.arange(len(meta))
    train_mask = meta["dataset"].isin(train_ds).to_numpy()
    test_mask = meta["dataset"].isin(test_ds).to_numpy()

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]

    x_mean = X_train.mean(axis=(0, 1), keepdims=True)
    x_std = X_train.std(axis=(0, 1), keepdims=True)
    x_std[x_std == 0] = 1.0
    y_mean = float(y_train.mean())
    y_std = float(y_train.std()) if float(y_train.std()) > 0 else 1.0

    Xtr = (X_train - x_mean) / x_std
    Xte = (X_test - x_mean) / x_std
    ytr = (y_train - y_mean) / y_std

    device = torch.device("cpu")
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    Xte_t = torch.tensor(Xte, dtype=torch.float32)

    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch_size, shuffle=True)

    class LSTMRegressor(nn.Module):
        def __init__(self, n_features: int = 6, hidden: int = 64, num_layers: int = 2):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=n_features,
                hidden_size=hidden,
                num_layers=num_layers,
                batch_first=True,
                dropout=0.1 if num_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(self, x):
            out, _ = self.lstm(x)
            last = out[:, -1, :]
            return self.head(last)

    model = LSTMRegressor(n_features=X_all.shape[2], hidden=64, num_layers=2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * len(xb)
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"    LSTM epoch {epoch + 1}/{epochs} train_mse={epoch_loss / len(Xtr_t):.6f}")

    model.eval()
    with torch.no_grad():
        pred_s = model(Xte_t.to(device)).cpu().numpy().ravel()
    pred = pred_s * y_std + y_mean
    return y_test, pred
