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


def make_svr(C: float = 100.0, gamma="scale", epsilon: float = 0.1) -> SVR:
    return SVR(kernel="rbf", C=C, gamma=gamma, epsilon=epsilon)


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
    raw_df: pd.DataFrame | None,
    train_ds: list[str] | None,
    test_ds: list[str] | None,
    n_cycles: int = 5,
    seq_len: int = 512,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    random_state: int = 42,
    X_all: np.ndarray | None = None,
    y_all: np.ndarray | None = None,
    train_mask: np.ndarray | None = None,
    test_mask: np.ndarray | None = None,
    device_name: str = "cpu",
):
    """Train a small LSTM on raw windowed series."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(random_state)
    torch.set_num_threads(1)
    np.random.seed(random_state)

    if X_all is None:
        X_all, y_all, meta = build_raw_windows(raw_df, n_cycles=n_cycles, window_len=909)
        train_mask = meta["dataset"].isin(train_ds).to_numpy()
        test_mask = meta["dataset"].isin(test_ds).to_numpy()
    if y_all is None or train_mask is None or test_mask is None:
        raise ValueError("Raw windows, targets, and both masks are required")
    full_len = X_all.shape[1]
    if full_len >= seq_len:
        idx = np.linspace(0, full_len - 1, seq_len, dtype=int)
        X_all = X_all[:, idx, :]
    else:
        pad = np.zeros((X_all.shape[0], seq_len - full_len, X_all.shape[2]), dtype=float)
        X_all = np.concatenate([X_all, pad], axis=1)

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

    device = torch.device(device_name)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    Xte_t = torch.tensor(Xte, dtype=torch.float32)

    generator = torch.Generator().manual_seed(random_state)
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch_size, shuffle=True,
                        generator=generator)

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

from sklearn.model_selection import GroupKFold


def _groups_for_datasets(feat_df: pd.DataFrame, train_ds: list[str]) -> np.ndarray:
    train = feat_df[feat_df["dataset"].isin(train_ds)].copy()
    # group by dataset id (D1..D8)
    return train["dataset"].to_numpy()


def tune_svr_groupkfold(
    feat_df: pd.DataFrame,
    train_ds: list[str],
    C_grid: list[float] | None = None,
    random_state: int = 42,
) -> dict:
    """Tune SVR hyperparameters with GridSearchCV + GroupKFold by dataset."""
    from sklearn.model_selection import GridSearchCV

    param_grid = {
        "C": [100, 500, 1000, 5000] if C_grid is None else C_grid,
        "epsilon": [0.001, 0.005, 0.01],
        "gamma": ["scale", 0.01, 0.001],
        "kernel": ["rbf"],
    }
    train = feat_df[feat_df["dataset"].isin(train_ds)].copy()
    feat_cols = feature_columns()
    X = train[feat_cols].to_numpy(dtype=float)
    y = train["mass_g"].to_numpy(dtype=float)
    groups = train["dataset"].to_numpy()
    n_splits = min(3, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)

    # scale on full train for CV search; each fold is evaluated by GroupKFold.
    # To avoid leakage, we use a pipeline-like manual approach via GridSearchCV on pre-scaled data
    # is acceptable here? No - scaling should be inside folds. Use Pipeline.
    from sklearn.pipeline import Pipeline
    from sklearn.compose import TransformedTargetRegressor

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVR()),
    ])
    estimator = TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())
    grid = {f"regressor__model__{k}": v for k, v in param_grid.items()}
    cv_splits = list(gkf.split(X, y, groups=groups))
    search = GridSearchCV(
        estimator,
        grid,
        cv=cv_splits,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        refit=False,
    )
    search.fit(X, y)
    best_params = {k.replace("regressor__model__", ""): v for k, v in search.best_params_.items()}
    best = {
        "params": best_params,
        "C": best_params["C"],
        "epsilon": best_params["epsilon"],
        "gamma": best_params["gamma"],
        "mae": float(-search.best_score_),
    }
    print(f"    SVR best CV MAE={best['mae']:.3f} params={best_params}")
    return best


def tune_lightgbm_groupkfold(
    feat_df: pd.DataFrame,
    train_ds: list[str],
    random_state: int = 42,
) -> dict:
    """Tune LightGBM with GroupKFold grouped by dataset on train only."""
    from lightgbm import LGBMRegressor

    train = feat_df[feat_df["dataset"].isin(train_ds)].copy()
    feat_cols = feature_columns()
    X = train[feat_cols].to_numpy(dtype=float)
    y = train["mass_g"].to_numpy(dtype=float)
    groups = train["dataset"].to_numpy()
    n_splits = min(3, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)

    grid = []
    for num_leaves in [7, 15, 31]:
        for learning_rate in [0.03, 0.05, 0.1]:
            for n_estimators in [100, 300, 500]:
                for min_child_samples in [5, 10, 20]:
                    for reg_alpha in [0.0, 0.1, 1.0]:
                        for reg_lambda in [0.0, 0.1, 1.0]:
                            grid.append(
                                dict(
                                    num_leaves=num_leaves,
                                    learning_rate=learning_rate,
                                    n_estimators=n_estimators,
                                    min_child_samples=min_child_samples,
                                    reg_alpha=reg_alpha,
                                    reg_lambda=reg_lambda,
                                )
                            )

    best = {"params": None, "mae": float("inf")}
    # Evaluate grid; LightGBM is fast on 480 rows.
    for i, params in enumerate(grid):
        maes = []
        for tr_idx, va_idx in gkf.split(X, y, groups=groups):
            Xtr, Xva = X[tr_idx], X[va_idx]
            ytr, yva = y[tr_idx], y[va_idx]
            Xtr_s, ytr_s, Xva_s, _xsc, ysc = scale_xy(Xtr, ytr, Xva)
            model = LGBMRegressor(
                random_state=random_state,
                verbosity=-1,
                n_jobs=1,
                subsample=1.0,
                colsample_bytree=1.0,
                **params,
            )
            model.fit(Xtr_s, ytr_s)
            pred = inverse_y(model.predict(Xva_s), ysc)
            maes.append(float(mean_absolute_error(yva, pred)))
        mean_mae = float(np.mean(maes))
        if mean_mae < best["mae"]:
            best = {"params": params, "mae": mean_mae}
        if (i + 1) % 200 == 0:
            print(f"    LGBM grid {i+1}/{len(grid)} best_so_far={best['mae']:.3f}")
    print(f"    LGBM best CV MAE={best['mae']:.3f} params={best['params']}")
    return best


def make_lgbm(params: dict, random_state: int = 42):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        random_state=random_state,
        verbosity=-1,
        n_jobs=1,
        subsample=1.0,
        colsample_bytree=1.0,
        **params,
    )


def train_bart(
    feat_df: pd.DataFrame | None,
    train_ds: list[str] | None,
    test_ds: list[str] | None,
    m: int = 50,
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    random_state: int = 42,
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
):
    """Train BART and return posterior mean and 95% predictive interval.

    The predictive interval includes draws of observation noise at posterior sigma.
    """
    import pymc as pm
    import pymc_bart as pmb

    if arrays is None:
        _train, test, X_train, y_train, X_test, y_test = split_by_datasets(feat_df, train_ds, test_ds)
    else:
        X_train, y_train, X_test, y_test = arrays
        test = None
    Xtr, ytr, Xte, _xsc, ysc = scale_xy(X_train, y_train, X_test)

    Xtr = Xtr.astype("float64")
    Xte = Xte.astype("float64")
    ytr = ytr.astype("float64")

    with pm.Model() as model:
        X_mut = pm.Data("X", Xtr)
        mu = pmb.BART("mu", X=X_mut, Y=ytr, m=m)
        sigma = pm.HalfNormal("sigma", 1.0)
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=ytr)
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            random_seed=random_state,
            progressbar=False,
            cores=1,
        )
        pm.set_data({"X": Xte})
        ppc = pm.sample_posterior_predictive(
            idata,
            var_names=["mu"],
            sample_vars=["mu"],
            random_seed=random_state,
            progressbar=False,
            predictions=True,
            extend_inferencedata=False,
        )

    pred_group = ppc.predictions if hasattr(ppc, "predictions") else ppc.posterior_predictive
    mu_samples = pred_group["mu"].stack(sample=("chain", "draw")).values
    # expected (n_test, n_samples)
    if mu_samples.ndim == 2 and mu_samples.shape[0] != len(Xte) and mu_samples.shape[1] == len(Xte):
        mu_samples = mu_samples.T
    mu_samples = np.asarray(mu_samples, dtype=float)
    sigma_samples = np.asarray(idata.posterior["sigma"].stack(sample=("chain", "draw")).values)
    rng = np.random.default_rng(random_state)
    y_samples = rng.normal(mu_samples, sigma_samples[np.newaxis, :])
    mu_mean_scaled = mu_samples.mean(axis=1)
    lo_scaled = np.quantile(y_samples, 0.025, axis=1)
    hi_scaled = np.quantile(y_samples, 0.975, axis=1)

    pred = inverse_y(mu_mean_scaled, ysc)
    lo = inverse_y(lo_scaled, ysc)
    hi = inverse_y(hi_scaled, ysc)
    return y_test, pred, lo, hi, test
