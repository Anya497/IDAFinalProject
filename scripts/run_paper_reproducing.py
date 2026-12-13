"""Reproduce baseline models and cross-robot paper_reproducing (Bátrla et al., 2026).

Run:
    uv run python scripts/run_paper_reproducing.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ida_payload.data import load_raw
from ida_payload.features import build_feature_table, build_raw_windows
from ida_payload.metrics import compute_metrics
from ida_payload.models import (
    evaluate_feature_model,
    make_mlp,
    make_rf,
    make_svr,
    split_by_datasets,
    train_lstm,
    tune_svr_c,
)
from ida_payload.viz import plot_pred_vs_actual, plot_pred_vs_actual_by_dataset, plot_permutation_importance

REPORT_DIR = Path("report")
PLOTS_DIR = REPORT_DIR / "plots"
RESULTS_PATH = REPORT_DIR / "baseline_results.csv"


def run_benchmark(feat_df: pd.DataFrame, raw_df: pd.DataFrame, random_state: int = 42) -> list[dict]:
    print("\n=== Benchmark (Table 3 style): train D1-D3,D5-D7 / test D4,D8 ===")
    train_ds = ["D1", "D2", "D3", "D5", "D6", "D7"]
    test_ds = ["D4", "D8"]
    paper_reproducing = "benchmark_mixed"
    rows = []

    row, y_true, y_pred, test_meta = evaluate_feature_model(
        "MLP_512_512", make_mlp(random_state), feat_df, train_ds, test_ds, paper_reproducing
    )
    rows.append(row)
    plot_pred_vs_actual_by_dataset(
        test_meta,
        y_true,
        y_pred,
        "Benchmark MLP(512,512): Predicted vs Actual (D4,D8)",
        PLOTS_DIR / "pred_vs_actual_benchmark_mlp.png",
    )

    print("  tuning SVR C...")
    _, _, X_train, y_train, _, _ = split_by_datasets(feat_df, train_ds, test_ds)
    best_c = tune_svr_c(X_train, y_train, train_ds, feat_df, random_state=random_state)
    print(f"  selected C={best_c}")
    row, y_true, y_pred, test_meta = evaluate_feature_model(
        f"SVR_RBF_C{best_c}", make_svr(C=best_c), feat_df, train_ds, test_ds, paper_reproducing
    )
    rows.append(row)
    plot_pred_vs_actual_by_dataset(
        test_meta,
        y_true,
        y_pred,
        f"Benchmark SVR(RBF,C={best_c}): Predicted vs Actual (D4,D8)",
        PLOTS_DIR / "pred_vs_actual_benchmark_svr.png",
    )

    row, y_true, y_pred, test_meta = evaluate_feature_model(
        "RandomForest", make_rf(random_state), feat_df, train_ds, test_ds, paper_reproducing
    )
    rows.append(row)
    plot_pred_vs_actual_by_dataset(
        test_meta,
        y_true,
        y_pred,
        "Benchmark RandomForest: Predicted vs Actual (D4,D8)",
        PLOTS_DIR / "pred_vs_actual_benchmark_rf.png",
    )

    print("  training LSTM on raw windows...")
    y_true, y_pred = train_lstm(
        raw_df,
        train_ds,
        test_ds,
        n_cycles=5,
        seq_len=512,
        epochs=60,
        batch_size=32,
        lr=1e-3,
        random_state=random_state,
    )
    res = compute_metrics(y_true, y_pred)
    row = {
        "paper_reproducing": paper_reproducing,
        "model": "LSTM_raw",
        "train_datasets": "+".join(train_ds),
        "test_datasets": "+".join(test_ds),
        "n_train": int(len(feat_df[feat_df["dataset"].isin(train_ds)])),
        "n_test": int(len(y_true)),
        **res,
    }
    rows.append(row)
    print(
        f"  LSTM_raw: MAE={res['MAE_g']:.2f}g RMSE={res['RMSE_g']:.2f}g "
        f"Acc@15={res['Accuracy_15g_pct']:.2f}% Acc@50={res['Accuracy_50g_pct']:.2f}%"
    )
    _, _, meta = build_raw_windows(raw_df, n_cycles=5, window_len=None)
    test_meta = meta[meta["dataset"].isin(test_ds)].copy().reset_index(drop=True)
    if len(test_meta) == len(y_true):
        plot_pred_vs_actual_by_dataset(
            test_meta,
            y_true,
            y_pred,
            "Benchmark LSTM (raw): Predicted vs Actual (D4,D8)",
            PLOTS_DIR / "pred_vs_actual_benchmark_lstm.png",
        )
    else:
        plot_pred_vs_actual(
            y_true,
            y_pred,
            "Benchmark LSTM (raw): Predicted vs Actual",
            PLOTS_DIR / "pred_vs_actual_benchmark_lstm.png",
        )
    return rows


def run_cross_robot_mlp(feat_df: pd.DataFrame, random_state: int = 42) -> list[dict]:
    print("\n=== Cross-robot paper_reproducing (Table 5 style), MLP(512,512) ===")
    paper_reproducings = [
        ("same_robot_R1", ["D1", "D2", "D3"], ["D4"]),
        ("same_robot_R2", ["D5", "D6", "D7"], ["D8"]),
        ("direct_cross_robot", ["D1", "D2", "D3", "D4"], ["D5", "D6", "D7", "D8"]),
        ("mixed_source", ["D1", "D2", "D3", "D5", "D6", "D7"], ["D4", "D8"]),
    ]
    rows = []
    for exp_name, train_ds, test_ds in paper_reproducings:
        print(f"\n-- {exp_name}: train {train_ds} -> test {test_ds}")
        row, y_true, y_pred, test_meta = evaluate_feature_model(
            "MLP_512_512", make_mlp(random_state), feat_df, train_ds, test_ds, exp_name
        )
        rows.append(row)
        plot_pred_vs_actual_by_dataset(
            test_meta,
            y_true,
            y_pred,
            f"{exp_name}: Predicted vs Actual",
            PLOTS_DIR / f"pred_vs_actual_{exp_name}.png",
        )
    return rows


def run_permutation_importance(feat_df: pd.DataFrame, random_state: int = 42) -> None:
    from ida_payload.models import inverse_y, scale_xy, split_by_datasets

    print("\nComputing permutation importance (mixed-source MLP)...")
    train_ds = ["D1", "D2", "D3", "D5", "D6", "D7"]
    test_ds = ["D4", "D8"]
    _train, _test, X_train, y_train, X_test, y_test = split_by_datasets(feat_df, train_ds, test_ds)
    Xtr, ytr, Xte, _xsc, ysc = scale_xy(X_train, y_train, X_test)
    model = make_mlp(random_state=random_state)
    model.fit(Xtr, ytr)
    yte_s = ysc.transform(y_test.reshape(-1, 1)).ravel()
    imp = plot_permutation_importance(
        model,
        Xte,
        yte_s,
        PLOTS_DIR / "permutation_importance_mixed_mlp.png",
        "Permutation importance — MLP(512,512), mixed-source (test D4,D8)",
        random_state=random_state,
    )
    imp.to_csv(PLOTS_DIR / "permutation_importance_full.csv", index=False)

    print("Computing permutation importance (R1 MLP)...")
    train_ds = ["D1", "D2", "D3"]
    test_ds = ["D4"]
    _train, _test, X_train, y_train, X_test, y_test = split_by_datasets(feat_df, train_ds, test_ds)
    Xtr, ytr, Xte, _xsc, ysc = scale_xy(X_train, y_train, X_test)
    model = make_mlp(random_state=random_state)
    model.fit(Xtr, ytr)
    yte_s = ysc.transform(y_test.reshape(-1, 1)).ravel()
    plot_permutation_importance(
        model,
        Xte,
        yte_s,
        PLOTS_DIR / "permutation_importance_r1_mlp.png",
        "Permutation importance — MLP(512,512), same-robot R1",
        random_state=random_state,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline paper_reproducing.")
    parser.add_argument("--data", type=Path, required=True, help="Path to KUKA_samples.csv")
    parser.add_argument("--features", type=Path, default=Path("report/features.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")
    np.random.seed(args.seed)

    raw_df = load_raw(args.data)
    if args.features.exists():
        print(f"Loading features from {args.features}")
        feat_df = pd.read_csv(args.features)
    else:
        print("Building feature table...")
        feat_df = build_feature_table(raw_df, n_cycles=5, axis_for_split="A2")
        feat_df.to_csv(args.features, index=False)
        print(f"Saved {args.features}")

    print(f"Feature table: {feat_df.shape}, datasets={sorted(feat_df['dataset'].unique())}")

    results = []
    results.extend(run_benchmark(feat_df, raw_df, random_state=args.seed))
    results.extend(run_cross_robot_mlp(feat_df, random_state=args.seed))

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved {RESULTS_PATH}")
    print(results_df.to_string(index=False))

    run_permutation_importance(feat_df, random_state=args.seed)
    print("Done.")


if __name__ == "__main__":
    main()
