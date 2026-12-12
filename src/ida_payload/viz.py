"""Visualization helpers for EDA and paper_reproducing results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.neural_network import MLPRegressor

from ida_payload.features import feature_columns


def save_fig(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(path)


def df_to_md(df: pd.DataFrame, floatfmt: str = ".4g") -> str:
    """Simple markdown table without optional tabulate dependency."""
    df = df.copy()
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                if np.isnan(v):
                    cells.append("nan")
                else:
                    cells.append(format(v, floatfmt))
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def plot_pred_vs_actual(y_true, y_pred, title: str, path: Path) -> None:
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, s=18, alpha=0.6, color="#4C72B0")
    lo = min(float(np.min(y_true)), float(np.min(y_pred)))
    hi = max(float(np.max(y_true)), float(np.max(y_pred)))
    plt.plot([lo, hi], [lo, hi], "r--", linewidth=1, label="ideal")
    plt.xlabel("Actual mass (g)")
    plt.ylabel("Predicted mass (g)")
    plt.title(title)
    plt.legend()
    save_fig(path)


def plot_pred_vs_actual_by_dataset(
    test_meta: pd.DataFrame, y_true, y_pred, title: str, path: Path
) -> None:
    plt.figure(figsize=(6.5, 6))
    datasets = sorted(test_meta["dataset"].unique())
    for ds in datasets:
        mask = test_meta["dataset"].to_numpy() == ds
        plt.scatter(y_true[mask], y_pred[mask], s=18, alpha=0.7, label=ds)
    lo = min(float(np.min(y_true)), float(np.min(y_pred)))
    hi = max(float(np.max(y_true)), float(np.max(y_pred)))
    plt.plot([lo, hi], [lo, hi], "k--", linewidth=1, label="ideal")
    plt.xlabel("Actual mass (g)")
    plt.ylabel("Predicted mass (g)")
    plt.title(title)
    plt.legend()
    save_fig(path)


def plot_permutation_importance(
    model: MLPRegressor,
    X_test,
    y_test_scaled,
    path: Path,
    title: str,
    random_state: int = 42,
) -> pd.DataFrame:
    feat_cols = feature_columns()
    r = permutation_importance(
        model,
        X_test,
        y_test_scaled,
        n_repeats=10,
        random_state=random_state,
        n_jobs=-1,
        scoring="neg_mean_squared_error",
    )
    imp = pd.DataFrame(
        {
            "feature": feat_cols,
            "importance_mean": -r.importances_mean,
            "importance_std": r.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    top = imp.head(20).iloc[::-1]
    plt.figure(figsize=(8, 7))
    plt.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#55A868")
    plt.xlabel("Permutation importance (increase in MSE, scaled target)")
    plt.title(title)
    save_fig(path)
    return imp
