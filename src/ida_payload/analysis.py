"""Statistical comparison utilities for model predictions."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    vals = []
    idx = np.arange(n)
    for _ in range(n_boot):
        sample = rng.choice(idx, size=n, replace=True)
        vals.append(float(metric_fn(y_true[sample], y_pred[sample])))
    vals = np.array(vals)
    alpha = (1 - ci) / 2
    return {
        "mean": float(np.mean(vals)),
        "ci_low": float(np.quantile(vals, alpha)),
        "ci_high": float(np.quantile(vals, 1 - alpha)),
    }


def friedman_test(errors_by_model: dict[str, np.ndarray]) -> dict:
    """Friedman test on absolute errors (lower is better)."""
    names = list(errors_by_model.keys())
    arrays = [np.asarray(errors_by_model[n]) for n in names]
    stat, p = stats.friedmanchisquare(*arrays)
    return {"statistic": float(stat), "p_value": float(p), "models": names}


def holm_bonferroni(pairs: list[dict]) -> list[dict]:
    """Apply Holm-Bonferroni correction to pairwise test results."""
    m = len(pairs)
    ordered = sorted(pairs, key=lambda x: x["p_value"])
    adjusted = []
    for i, item in enumerate(ordered):
        adj = min((m - i) * item["p_value"], 1.0)
        adjusted.append({**item, "p_holm": adj})
    # enforce monotonicity
    prev = 0.0
    for item in adjusted:
        item["p_holm"] = max(item["p_holm"], prev)
        prev = item["p_holm"]
    # restore original order not necessary; return sorted by p
    return adjusted


def wilcoxon_pairwise(errors_by_model: dict[str, np.ndarray]) -> pd.DataFrame:
    names = list(errors_by_model.keys())
    rows = []
    for a, b in combinations(names, 2):
        x = np.asarray(errors_by_model[a])
        y = np.asarray(errors_by_model[b])
        diff = x - y
        # Wilcoxon requires non-zero differences; handle zeros
        if np.allclose(diff, 0):
            stat, p = float("nan"), 1.0
        else:
            try:
                stat, p = stats.wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
            except ValueError:
                stat, p = float("nan"), 1.0
        rows.append({"model_a": a, "model_b": b, "statistic": float(stat), "p_value": float(p)})
    rows = holm_bonferroni(rows)
    return pd.DataFrame(rows)


def diebold_mariano(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    power: int = 2,
) -> dict:
    """Diebold-Mariano test for equal predictive accuracy.

    loss differential d_t = |e_a|^power - |e_b|^power (power=1 absolute, power=2 squared).
    H0: E[d_t] = 0.
    """
    y_true = np.asarray(y_true, dtype=float)
    e_a = y_true - np.asarray(pred_a, dtype=float)
    e_b = y_true - np.asarray(pred_b, dtype=float)
    d = np.abs(e_a) ** power - np.abs(e_b) ** power
    n = len(d)
    mean_d = float(np.mean(d))
    # Newey-West variance with lag h-1 = 0 for h=1-step ahead
    var_d = float(np.var(d, ddof=1))
    if var_d <= 0:
        return {"dm_statistic": 0.0, "p_value": 1.0, "mean_loss_diff": mean_d}
    dm_stat = mean_d / math.sqrt(var_d / n)
    # Harvey-Leybourne-Newbold small-sample correction
    harvey_adj = math.sqrt((n + 1 - 2 + (1 / n)) / n)
    dm_stat_adj = dm_stat * harvey_adj
    p = float(2 * stats.t.sf(abs(dm_stat_adj), df=n - 1))
    return {"dm_statistic": float(dm_stat_adj), "p_value": p, "mean_loss_diff": mean_d}
