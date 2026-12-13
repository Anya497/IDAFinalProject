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

PRESENTATION_METRICS = (
    ('MAE_g', 'MAE (g)'), ('RMSE_g', 'RMSE (g)'), ('MSE_g2', 'MSE (g²)'),
    ('Accuracy_15g_pct', 'Accuracy ±15 g (%)'),
    ('Relative_MAE_pct', 'Relative MAE (%)'),
)


def _fourfold_bars(data: pd.DataFrame, order: list, labels: list[str],
                   colors: list[str], title: str, path: Path) -> None:
    """Show fold means with SD across the same four held-out groups."""
    fig, panels = plt.subplots(2, 3, figsize=(18, 7.5))
    for ax, (field, heading) in zip(panels.flat, PRESENTATION_METRICS):
        summary = data.groupby('model' if isinstance(order[0], str) else
                             ['train_robot', 'test_robot'])[field].agg(
                                               ['mean', 'std']).loc[order]
        lower = np.minimum(summary['mean'], summary['std'])
        upper = (np.minimum(100 - summary['mean'], summary['std'])
                 if field == 'Accuracy_15g_pct' else summary['std'])
        ax.bar(np.arange(len(order)), summary['mean'], yerr=[lower, upper],
               capsize=5, color=colors)
        ax.set_xticks(np.arange(len(order)), labels, rotation=25, ha='right')
        ax.set_title(heading, loc='left', fontweight='bold')
        ax.set_ylim(0, 105 if field == 'Accuracy_15g_pct' else None)
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
    panels[1, 2].axis('off')
    panels[1, 2].text(.03, .8, title, fontsize=14, fontweight='bold',
                      color='#102A43', va='top')
    save_fig(path)


def _fourfold_motor_bars(data: pd.DataFrame, title: str, path: Path) -> None:
    order = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'All six']
    fig, panels = plt.subplots(1, 2, figsize=(18, 5.8))
    for ax, model in zip(panels, ('RandomForest', 'RBFSVR')):
        summary = data[data.model == model].groupby('motor').MAE_g.agg(
            ['mean', 'std']).loc[order]
        ax.bar(np.arange(7), summary['mean'], yerr=summary['std'], capsize=4,
               color=['#91A7BD'] * 6 + ['#2865D6'])
        ax.set_xticks(np.arange(7), order)
        ax.set_yscale('log')
        ax.set_ylim(bottom=1)
        ax.set_title('Random Forest' if model == 'RandomForest' else 'RBF SVR')
        ax.set_ylabel('MAE (g), log scale')
        ax.grid(axis='y', alpha=.15)
    fig.suptitle(title, fontweight='bold')
    save_fig(path)


def render_presentation_charts(metrics: pd.DataFrame, predictions: pd.DataFrame,
                               motors: pd.DataFrame, output: Path) -> None:
    """Regenerate the charts embedded in the defense slides from saved predictions."""
    plt.rcParams.update({'font.size': 16, 'axes.spines.top': False,
                         'axes.spines.right': False})
    output.mkdir(parents=True, exist_ok=True)
    models = ['MLP512', 'RBFSVR', 'RandomForest', 'Ridge']
    model_labels = ['MLP-512', 'RBF SVR', 'Random Forest', 'Ridge']
    model_colors = ['#159989', '#2865D6', '#E39A35', '#102A43']
    directions = [('R1', 'R1'), ('R2', 'R2'), ('R1', 'R2'), ('R2', 'R1')]
    transfer_labels = ['R1→R1', 'R2→R2', 'R1→R2', 'R2→R1']
    transfer_colors = ['#2865D6', '#159989', '#E39A35', '#B54949']
    for experiment in ('series', 'mass'):
        within = metrics[(metrics.experiment == experiment) &
                         (metrics.train_robot == 'R1') &
                         (metrics.test_robot == 'R1')]
        transfer = metrics[(metrics.experiment == experiment) &
                           (metrics.model == 'RBFSVR')]
        motor = motors[motors.experiment == experiment]
        _fourfold_bars(within, models, model_labels, model_colors,
                       'R1, four folds\nMean ± SD',
                       output / f'{experiment}_models.png')
        _fourfold_bars(transfer, directions, transfer_labels, transfer_colors,
                       'RBF SVR, four folds\nMean ± SD',
                       output / f'{experiment}_transfer.png')
        _fourfold_motor_bars(motor, 'R1 · one motor versus all six · mean ± SD',
                             output / f'{experiment}_motors.png')
    svr = predictions[(predictions.experiment == 'series') &
                      (predictions.train_robot == 'R1') &
                      (predictions.test_robot == 'R1') &
                      (predictions.model == 'RBFSVR')]
    fig, ax = plt.subplots(figsize=(8, 7.5))
    for dataset, group in svr.groupby('dataset'):
        ax.scatter(group.mass_g, group.prediction_g, label=dataset, s=46)
    ax.plot([350, 2700], [350, 2700], '--', color='#102A43', label='ideal')
    ax.fill_between([350, 2700], [335, 2685], [365, 2715],
                    color='#C8D6EA', alpha=.45, label='±15 g')
    ax.set(xlim=(350, 2700), ylim=(350, 2700), xlabel='Actual mass (g)',
           ylabel='Predicted mass (g)', title='RBF SVR · R1 · held-out series')
    ax.legend(frameon=False, ncol=3, loc='upper left')
    save_fig(output / 'series_svr_actual_predicted.png')
