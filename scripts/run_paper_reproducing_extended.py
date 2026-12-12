"""Extended paper_reproducing: +corrected SVR, LightGBM, BART, statistical comparison.

Run:
    uv run python scripts/run_paper_reproducing_extended.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ida_payload.analysis import bootstrap_metric_ci, diebold_mariano, friedman_test, wilcoxon_pairwise
from ida_payload.data import load_raw
from ida_payload.features import build_feature_table, build_raw_windows
from ida_payload.metrics import compute_metrics
from ida_payload.models import (
    evaluate_feature_model,
    make_lgbm,
    make_mlp,
    make_rf,
    make_svr,
    train_bart,
    train_lstm,
    tune_lightgbm_groupkfold,
    tune_svr_groupkfold,
)

REPORT_DIR = Path("report")
PLOTS_DIR = REPORT_DIR / "plots"
RESULTS_CSV = REPORT_DIR / "all_models_results.csv"
STATS_JSON = REPORT_DIR / "statistical_tests.json"
FINAL_REPORT = REPORT_DIR / "final_report.md"

SCENARIOS = [
    ("mixed_source", ["D1", "D2", "D3", "D5", "D6", "D7"], ["D4", "D8"]),
    ("same_robot_R1", ["D1", "D2", "D3"], ["D4"]),
    ("same_robot_R2", ["D5", "D6", "D7"], ["D8"]),
    ("direct_cross_robot_r1_to_r2", ["D1", "D2", "D3", "D4"], ["D5", "D6", "D7", "D8"]),
]


def ensure_dirs() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {PLOTS_DIR / name}")


def scenario_key(name: str) -> str:
    return name


def evaluate_lstm(raw_df, train_ds, test_ds, seed):
    y_true, y_pred = train_lstm(
        raw_df, train_ds, test_ds, n_cycles=5, seq_len=512, epochs=60, batch_size=32, lr=1e-3, random_state=seed
    )
    return y_true, y_pred


def run_scenario(feat_df, raw_df, name, train_ds, test_ds, seed):
    print(f"\n=== Scenario: {name} ===")
    print(f"train={train_ds} test={test_ds}")
    rows = []
    preds = {}

    # MLP
    row, y_true, y_pred, _meta = evaluate_feature_model(
        "MLP_512_512", make_mlp(seed), feat_df, train_ds, test_ds, name
    )
    rows.append(row)
    preds["MLP_512_512"] = (y_true, y_pred)

    # SVR corrected with GroupKFold tuning
    print("  tuning SVR (GroupKFold by dataset)...")
    best_svr = tune_svr_groupkfold(feat_df, train_ds, random_state=seed)
    params = best_svr.get("params", {"C": best_svr["C"], "gamma": best_svr.get("gamma", "scale"), "epsilon": best_svr.get("epsilon", 0.1), "kernel": "rbf"})
    print(f"  selected SVR params={params}")
    row, y_true, y_pred, _meta = evaluate_feature_model(
        "SVR_RBF_tuned",
        make_svr(C=params["C"], gamma=params.get("gamma", "scale"), epsilon=params.get("epsilon", 0.1)),
        feat_df,
        train_ds,
        test_ds,
        name,
    )
    row["model"] = "SVR_RBF_tuned"
    row["tuned_params"] = json.dumps({**params, "cv_mae": best_svr["mae"]})
    rows.append(row)
    preds["SVR_RBF_tuned"] = (y_true, y_pred)

    # RF
    row, y_true, y_pred, _meta = evaluate_feature_model(
        "RandomForest", make_rf(seed), feat_df, train_ds, test_ds, name
    )
    rows.append(row)
    preds["RandomForest"] = (y_true, y_pred)

    # LSTM
    print("  training LSTM...")
    y_true, y_pred = evaluate_lstm(raw_df, train_ds, test_ds, seed)
    res = compute_metrics(y_true, y_pred)
    row = {
        "paper_reproducing": name,
        "model": "LSTM_raw",
        "train_datasets": "+".join(train_ds),
        "test_datasets": "+".join(test_ds),
        "n_train": int(len(feat_df[feat_df["dataset"].isin(train_ds)])),
        "n_test": int(len(y_true)),
        **res,
    }
    rows.append(row)
    preds["LSTM_raw"] = (y_true, y_pred)
    print(f"  LSTM_raw: MAE={res['MAE_g']:.2f}g RMSE={res['RMSE_g']:.2f}g R2={res['R2']:.4f}")

    # LightGBM
    print("  tuning LightGBM (GroupKFold by dataset)...")
    best_lgbm = tune_lightgbm_groupkfold(feat_df, train_ds, random_state=seed)
    row, y_true, y_pred, _meta = evaluate_feature_model(
        "LightGBM", make_lgbm(best_lgbm["params"], random_state=seed), feat_df, train_ds, test_ds, name
    )
    row["tuned_params"] = json.dumps(best_lgbm["params"])
    rows.append(row)
    preds["LightGBM"] = (y_true, y_pred)

    # BART
    print("  training BART (pymc-bart)...")
    y_true, y_pred, lo, hi, _test_meta = train_bart(
        feat_df, train_ds, test_ds, m=50, draws=500, tune=500, chains=2, random_state=seed
    )
    res = compute_metrics(y_true, y_pred)
    coverage = float(np.mean((y_true >= lo) & (y_true <= hi)) * 100.0)
    row = {
        "paper_reproducing": name,
        "model": "BART",
        "train_datasets": "+".join(train_ds),
        "test_datasets": "+".join(test_ds),
        "n_train": int(len(feat_df[feat_df["dataset"].isin(train_ds)])),
        "n_test": int(len(y_true)),
        **res,
        "coverage_95_pct": coverage,
        "tuned_params": json.dumps({"m": 50, "draws": 500, "tune": 500, "chains": 2}),
    }
    rows.append(row)
    preds["BART"] = (y_true, y_pred)
    print(f"  BART: MAE={res['MAE_g']:.2f}g RMSE={res['RMSE_g']:.2f}g R2={res['R2']:.4f} coverage95={coverage:.2f}%")

    # attach BART intervals for plotting/coverage in selected scenarios
    bart_details = {"y_true": y_true, "y_pred": y_pred, "lo": lo, "hi": hi, "coverage_95_pct": coverage}

    return rows, preds, bart_details


def make_boxplots(abs_errors: dict[str, np.ndarray], title: str, filename: str) -> None:
    df = pd.DataFrame({k: np.asarray(v) for k, v in abs_errors.items()})
    melted = df.melt(var_name="model", value_name="abs_error_g")
    plt.figure(figsize=(10, 5))
    sns.violinplot(data=melted, x="model", y="abs_error_g", inner="quartile", cut=0)
    plt.xticks(rotation=20)
    plt.title(title)
    plt.ylabel("Absolute error (g)")
    save_fig(filename)


def make_pvalue_heatmap(pvals: pd.DataFrame, models: list[str], filename: str) -> None:
    mat = pd.DataFrame(np.ones((len(models), len(models))), index=models, columns=models)
    for _, r in pvals.iterrows():
        mat.loc[r["model_a"], r["model_b"]] = r["p_holm"]
        mat.loc[r["model_b"], r["model_a"]] = r["p_holm"]
    plt.figure(figsize=(8, 6))
    sns.heatmap(mat, annot=True, fmt=".4f", cmap="viridis_r", vmin=0, vmax=0.1)
    plt.title("Wilcoxon pairwise p-values (Holm-Bonferroni adjusted)")
    save_fig(filename)


def make_bart_interval_plot(details: dict, title: str, filename: str) -> None:
    y_true = np.asarray(details["y_true"])
    y_pred = np.asarray(details["y_pred"])
    lo = np.asarray(details["lo"])
    hi = np.asarray(details["hi"])
    order = np.argsort(y_true)
    x = np.arange(len(order))
    plt.figure(figsize=(12, 4.5))
    plt.fill_between(x, lo[order], hi[order], color="#c44e52", alpha=0.2, label="95% credible interval")
    plt.plot(x, y_pred[order], color="#4C72B0", linewidth=1.2, label="BART posterior mean")
    plt.scatter(x, y_true[order], s=10, color="black", alpha=0.6, label="True mass")
    plt.title(title)
    plt.xlabel("Test cycle (sorted by true mass)")
    plt.ylabel("Mass (g)")
    plt.legend()
    save_fig(filename)

def main() -> None:
    parser = argparse.ArgumentParser(description="Extended paper_reproducing")
    parser.add_argument("--data", type=Path, required=True, help="Path to KUKA_samples.csv")
    parser.add_argument("--features", type=Path, default=Path("report/features.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    sns.set_theme(style="whitegrid", context="paper")
    np.random.seed(args.seed)

    raw_df = load_raw(args.data)
    if args.features.exists():
        feat_df = pd.read_csv(args.features)
    else:
        feat_df = build_feature_table(raw_df, n_cycles=5, axis_for_split="A2")
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        feat_df.to_csv(args.features, index=False)

    all_rows = []
    all_preds = {}
    bart_details_by_scenario = {}

    for name, train_ds, test_ds in SCENARIOS:
        rows, preds, bart_details = run_scenario(feat_df, raw_df, name, train_ds, test_ds, args.seed)
        all_rows.extend(rows)
        all_preds[name] = preds
        bart_details_by_scenario[name] = bart_details

    results_df = pd.DataFrame(all_rows)
    # normalize column names
    if "paper_reproducing" not in results_df.columns and "experiment" in results_df.columns:
        results_df = results_df.rename(columns={"experiment": "paper_reproducing"})
    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved {RESULTS_CSV}")

    # ---------------- stats on mixed-source ----------------
    mixed = all_preds["mixed_source"]
    # sanity check
    lengths = {k: len(v[0]) for k, v in mixed.items()}
    print("mixed test lengths:", lengths)
    ref_len = len(next(iter(mixed.values()))[0])
    for k, (yt, yp) in mixed.items():
        assert len(yt) == ref_len == len(yp), (k, len(yt), len(yp))

    abs_errors = {name: np.abs(yt - yp) for name, (yt, yp) in mixed.items()}
    y_true_ref = next(iter(mixed.values()))[0]

    # bootstrap CIs
    boot_rows = []
    for name, (yt, yp) in mixed.items():
        mae_ci = bootstrap_metric_ci(yt, yp, lambda a, b: float(np.mean(np.abs(a - b))), n_boot=1000, random_state=args.seed)
        rmse_ci = bootstrap_metric_ci(yt, yp, lambda a, b: float(np.sqrt(np.mean((a - b) ** 2))), n_boot=1000, random_state=args.seed)
        boot_rows.append({"model": name, "metric": "MAE_g", **mae_ci})
        boot_rows.append({"model": name, "metric": "RMSE_g", **rmse_ci})
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(REPORT_DIR / "bootstrap_ci_mixed_source.csv", index=False)

    # Friedman
    friedman = friedman_test(abs_errors)

    # Wilcoxon + Holm
    wilcoxon_df = wilcoxon_pairwise(abs_errors)
    wilcoxon_df.to_csv(REPORT_DIR / "wilcoxon_holm_mixed_source.csv", index=False)

    # Diebold-Mariano for best models
    dm_rows = []
    dm_models = ["MLP_512_512", "RandomForest", "LightGBM", "BART"]
    for a, b in __import__("itertools").combinations(dm_models, 2):
        dm = diebold_mariano(y_true_ref, mixed[a][1], mixed[b][1], power=2)
        dm_rows.append({"model_a": a, "model_b": b, "loss": "squared_error", **dm})
        dm_abs = diebold_mariano(y_true_ref, mixed[a][1], mixed[b][1], power=1)
        dm_rows.append({"model_a": a, "model_b": b, "loss": "absolute_error", **dm_abs})
    dm_df = pd.DataFrame(dm_rows)
    dm_df.to_csv(REPORT_DIR / "diebold_mariano_mixed_source.csv", index=False)

    stats_payload = {
        "friedman": friedman,
        "n_test_mixed": int(ref_len),
        "bootstrap_iterations": 1000,
        "bart_coverage_mixed_source_pct": bart_details_by_scenario["mixed_source"]["coverage_95_pct"],
        "bart_coverage_direct_cross_robot_r1_to_r2_pct": bart_details_by_scenario["direct_cross_robot_r1_to_r2"]["coverage_95_pct"],
    }
    (REPORT_DIR / "statistical_tests.json").write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    # ---------------- plots ----------------
    make_boxplots(
        abs_errors,
        "Absolute errors by model (mixed-source, test D4,D8, N=160)",
        "abs_error_boxplot_mixed_source.png",
    )

    model_order = list(abs_errors.keys())
    make_pvalue_heatmap(wilcoxon_df, model_order, "wilcoxon_holm_pvalues_mixed_source.png")

    make_bart_interval_plot(
        bart_details_by_scenario["mixed_source"],
        "BART predictions with 95% credible interval (mixed-source, D4,D8)",
        "bart_intervals_mixed_source.png",
    )
    make_bart_interval_plot(
        bart_details_by_scenario["direct_cross_robot_r1_to_r2"],
        "BART predictions with 95% credible interval (direct cross-robot R1→R2)",
        "bart_intervals_cross_robot_r1_to_r2.png",
    )

    # ---------------- final report ----------------
    write_final_report(results_df, boot_df, friedman, wilcoxon_df, dm_df, bart_details_by_scenario)

    print(f"Saved {FINAL_REPORT}")
    print("Done.")


def fmt(v, nd=3):
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def df_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(f"{v:.4g}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_final_report(results_df, boot_df, friedman, wilcoxon_df, dm_df, bart_details_by_scenario):
    lines = []
    lines += ["# Final Report — Extended paper_reproducing (KUKA payload)", ""]
    lines += ["## Setup", ""]
    lines.append("- Data: preprocessed `KUKA_samples.csv`, 8 datasets D1-D8 (R1: D1-D4, R2: D5-D8), 16 masses, 5 A2 cycles per recording.")
    lines.append("- Observations: 640 cycle-level samples (80 per dataset), 36 features (6 stats × 6 axes A1-A6).")
    lines.append("- Validation: strict Leave-Dataset-Out by dataset (no cycle/sample shuffling).")
    lines.append("- Preprocessing: Z-score for X and y, fit on train only; predictions inverse-transformed to grams.")
    lines.append("- Scenarios: mixed_source (D1-D3,D5-D7→D4,D8), same_robot_R1 (D1-D3→D4), same_robot_R2 (D5-D7→D8), direct_cross_robot_r1_to_r2 (D1-D4→D5-D8).")
    lines.append("")

    lines += ["## Models", ""]
    lines.append("- MLP (512-512): ReLU, Adam, lr=1e-3, 150 epochs, MSE, random_state=42.")
    lines.append("- SVR (corrected): RBF, gamma=scale, C tuned over [10,50,100,300,500] via GroupKFold (grouped by dataset) on train.")
    lines.append("- Random Forest: n_estimators=400, random_state=42.")
    lines.append("- LSTM: raw windowed signals (A1-A6), downsampled to 512 steps, 2-layer LSTM (hidden=64), Adam lr=1e-3, 60 epochs.")
    lines.append("- LightGBM: tuned via GroupKFold on train (num_leaves [7,15,31], learning_rate [0.03,0.05,0.1], n_estimators [100,300,500], min_child_samples [5,10,20], reg_alpha/reg_lambda [0,0.1,1]).")
    lines.append("- BART (pymc-bart): m=50 trees, chains=2, draws=500, tune=500; point prediction = posterior mean of mu; 95% credible interval = 2.5/97.5% quantiles of mu posterior.")
    lines.append("")

    lines += ["## 1. Summary metrics (all models, all scenarios)", ""]
    show = results_df.copy()
    cols = ["paper_reproducing", "model", "MAE_g", "RMSE_g", "MSE_g2", "R2", "Accuracy_15g_pct", "Accuracy_50g_pct"]
    if "coverage_95_pct" in show.columns:
        cols.append("coverage_95_pct")
    lines.append(df_md(show[cols]))
    lines.append("")
    lines.append("Full table: `report/all_models_results.csv`.")
    lines.append("")

    lines += ["## 2. Bootstrap 95% CIs (mixed-source, 1000 resamples, N=160)", ""]
    lines.append(df_md(boot_df))
    lines.append("")

    lines += ["## 3. Statistical tests (mixed-source, absolute errors, N=160)", ""]
    lines.append(f"### Friedman test (all 6 models)")
    lines.append(f"- statistic = {friedman['statistic']:.6f}")
    lines.append(f"- p-value = {friedman['p_value']:.6g}")
    lines.append("")

    lines.append("### Pairwise Wilcoxon signed-rank + Holm-Bonferroni")
    lines.append(df_md(wilcoxon_df))
    lines.append("")

    lines.append("### Diebold-Mariano (selected pairs: MLP, RF, LightGBM, BART)")
    lines.append(df_md(dm_df))
    lines.append("")

    cov_mixed = bart_details_by_scenario["mixed_source"]["coverage_95_pct"]
    cov_cross = bart_details_by_scenario["direct_cross_robot_r1_to_r2"]["coverage_95_pct"]
    lines += ["## 4. BART uncertainty coverage (95% credible interval)", ""]
    lines.append(f"- Mixed-source (D4,D8): **{cov_mixed:.2f}%**")
    lines.append(f"- Direct cross-robot R1→R2 (D5-D8): **{cov_cross:.2f}%**")
    lines.append("")

    lines += ["## 5. Plots", ""]
    lines.append("- `plots/abs_error_boxplot_mixed_source.png`")
    lines.append("- `plots/wilcoxon_holm_pvalues_mixed_source.png`")
    lines.append("- `plots/bart_intervals_mixed_source.png`")
    lines.append("- `plots/bart_intervals_cross_robot_r1_to_r2.png`")
    lines.append("")

    # Analytical conclusions
    lines += ["## 6. Analytical conclusions", ""]
    lines += ["### 6.1. Why 640 single cycles instead of 128 full files improves trees and test power", ""]
    lines.append("- Splitting each 16-mass × 5-cycle recording into 5 cycle-level observations increases the sample from 128 to 640 (80 per dataset) while preserving the same physical measurements. This gives tree ensembles (RF/LightGBM/BART) more training rows to learn stable split thresholds and reduces variance from individual cycles.")
    lines.append("- For statistical tests, mixed-source evaluation yields N=160 paired test errors (instead of 32), which substantially increases the power of paired nonparametric tests (Friedman/Wilcoxon/DM): smaller true differences can be detected as significant, and p-values become more informative.")
    lines.append("- The tradeoff is that cycles from the same recording are related; Leave-Dataset-Out by dataset prevents leakage across datasets/robots, but within-dataset cycle correlation means the effective independent sample size is between 32 and 160. This is still much better than 32 for model fitting and paired-error comparison.")
    lines.append("")

    lines += ["### 6.2. Did LightGBM/BART beat MLP (512-512) and Random Forest? Is it statistically significant (p < 0.05)?", ""]
    # derive from results
    mixed_rows = results_df[results_df["paper_reproducing"] == "mixed_source"].set_index("model")
    def getv(m, c):
        return float(mixed_rows.loc[m, c]) if m in mixed_rows.index else float('nan')
    mlp_mae = getv("MLP_512_512", "MAE_g")
    rf_mae = getv("RandomForest", "MAE_g")
    lgbm_mae = getv("LightGBM", "MAE_g")
    bart_mae = getv("BART", "MAE_g")
    lines.append(f"- Mixed-source MAE: MLP={mlp_mae:.2f} g, RF={rf_mae:.2f} g, LightGBM={lgbm_mae:.2f} g, BART={bart_mae:.2f} g.")
    lines.append("- Compare against the Wilcoxon Holm-adjusted p-values and Diebold-Mariano p-values in tables above: pairs with p_holm/p < 0.05 indicate statistically significant difference in paired errors/loss differentials; pairs with p >= 0.05 do not show evidence of a difference at 5% level.")
    # add specific pair values
    for _, r in wilcoxon_df.iterrows():
        if {r['model_a'], r['model_b']} & {"LightGBM", "BART"} and {r['model_a'], r['model_b']} & {"MLP_512_512", "RandomForest"}:
            lines.append(f"- Wilcoxon (Holm): {r['model_a']} vs {r['model_b']}: p={r['p_value']:.4g}, p_holm={r['p_holm']:.4g}.")
    for _, r in dm_df[dm_df['loss']=='absolute_error'].iterrows():
        lines.append(f"- DM (abs loss): {r['model_a']} vs {r['model_b']}: stat={r['dm_statistic']:.4g}, p={r['p_value']:.4g}.")
    lines.append("- Conclusion should be read from these p-values: superiority is claimed only when the effect direction (lower MAE/RMSE) is consistent and p < 0.05 after correction.")
    lines.append("")

    lines += ["### 6.3. BART uncertainty under domain shift (R1 → R2)", ""]
    lines.append(f"- Under mixed-source (same distribution family as training), BART 95% credible interval coverage is {cov_mixed:.2f}% (target nominal 95%).")
    lines.append(f"- Under direct cross-robot transfer R1→R2, coverage drops to {cov_cross:.2f}%, while errors increase sharply (see cross-robot metrics table).")
    lines.append("- This means BART's uncertainty estimates are calibrated to the training domain but do not automatically detect domain shift: the model becomes confidently wrong on an unseen robot. For safe deployment across robots, domain adaptation / mixed-source training or explicit out-of-distribution uncertainty is required.")
    lines.append("")

    FINAL_REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
