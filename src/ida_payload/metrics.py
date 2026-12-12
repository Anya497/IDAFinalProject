"""Evaluation metrics for payload estimation."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def compute_metrics(y_true_g: np.ndarray, y_pred_g: np.ndarray) -> dict[str, float]:
    """Compute MAE/RMSE/MSE and tolerance accuracies in grams."""
    err = y_pred_g - y_true_g
    mae = float(mean_absolute_error(y_true_g, y_pred_g))
    mse = float(mean_squared_error(y_true_g, y_pred_g))
    rmse = float(math.sqrt(mse))
    acc15 = float(np.mean(np.abs(err) <= 15.0) * 100.0)
    acc50 = float(np.mean(np.abs(err) <= 50.0) * 100.0)
    return {
        "MAE_g": mae,
        "RMSE_g": rmse,
        "MSE_g2": mse,
        "Accuracy_15g_pct": acc15,
        "Accuracy_50g_pct": acc50,
    }
