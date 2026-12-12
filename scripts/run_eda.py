"""EDA for KUKA payload estimation dataset (Bátrla et al., 2026 reproduction).

Generates:
- plots/*.png
- eda_report.md
- features.csv

Run:
    uv run python scripts/run_eda.py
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
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from ida_payload.data import AXES, DEFAULT_DATA_PATH, load_raw
from ida_payload.features import build_feature_table, feature_columns
from ida_payload.viz import df_to_md, save_fig

REPORT_DIR = Path("report")
PLOTS_DIR = REPORT_DIR / "plots"
REPORT_PATH = REPORT_DIR / "eda_report.md"
FEATURES_PATH = REPORT_DIR / "features.csv"


def section_structure(df: pd.DataFrame) -> str:
    lines = ["## 1. Data structure and quality", ""]
    lines.append(f"- Rows: **{len(df)}**")
    lines.append(f"- Columns: **{len(df.columns)}** (`{', '.join(df.columns)}`)")
    lines.append(f"- Robots: {sorted(df['robot'].unique())}")
    lines.append(f"- Datasets (series): {sorted(df['dataset'].unique())}")
    lines.append(f"- Mass values (g): {sorted(df['mass_g'].unique())}")
    lines.append(f"- Recordings (unique): {df['recording'].nunique()}")
    lines.append("")

    dtype_df = pd.DataFrame({"column": df.columns, "dtype": [str(t) for t in df.dtypes]})
    lines += ["### Dtypes", df_to_md(dtype_df), ""]

    missing = df.isna().sum()
    dup = int(df.duplicated().sum())
    lines += ["### Missing values and duplicates", f"- Missing values total: **{int(missing.sum())}**"]
    if int(missing.sum()) > 0:
        lines.append(df_to_md(missing[missing > 0].rename("missing_count").reset_index()))
    lines.append(f"- Duplicate rows: **{dup}**")
    lines.append("")

    summary = (
        df.groupby(["dataset", "robot", "series"], observed=True)
        .agg(
            recordings=("recording", "nunique"),
            masses=("mass_g", "nunique"),
            rows=("sample", "size"),
            min_sample=("sample", "min"),
            max_sample=("sample", "max"),
        )
        .reset_index()
    )
    lines += ["### Per-dataset summary", df_to_md(summary), ""]

    per_rec = df.groupby(["dataset", "recording"], observed=True).size()
    lines += [
        "### Samples per recording",
        f"- min: {int(per_rec.min())}, median: {int(per_rec.median())}, max: {int(per_rec.max())}, mean: {per_rec.mean():.1f}",
        "",
    ]
    return "\n".join(lines)


def section_outliers(df: pd.DataFrame) -> str:
    lines = ["## 2. Raw current outliers and cycle stability", ""]
    rows = []
    for axis in AXES:
        x = df[axis].to_numpy(dtype=float)
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_out = int(((x < lo) | (x > hi)).sum())
        z = np.abs(stats.zscore(x, nan_policy="omit"))
        z_out = int((z > 3).sum())
        rows.append(
            {
                "axis": axis,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "iqr_outliers": iqr_out,
                "iqr_outliers_pct": 100 * iqr_out / len(x),
                "zscore_gt3": z_out,
                "zscore_gt3_pct": 100 * z_out / len(x),
            }
        )
    lines += ["### Outliers in raw currents (IQR / Z-score)", df_to_md(pd.DataFrame(rows)), ""]
    lines.append(
        "Note: raw motor-current signals can contain physically meaningful spikes; "
        "outliers are reported for awareness and are not removed automatically."
    )
    lines.append("")

    plt.figure(figsize=(12, 5))
    melted = df[AXES].melt(var_name="axis", value_name="current")
    sns.boxplot(data=melted, x="axis", y="current", fliersize=0.5)
    plt.title("Raw current distribution by axis (boxplots)")
    save_fig(PLOTS_DIR / 'raw_current_boxplots.png')
    lines.append(f"![Raw current boxplots](plots/raw_current_boxplots.png)")
    lines.append("")

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=False)
    for axp, dataset in zip(axes, ["D1", "D5"], strict=False):
        rec_name = df[df["dataset"] == dataset]["recording"].iloc[0]
        rec = df[df["recording"] == rec_name].sort_values("sample")
        for a in AXES:
            axp.plot(rec["sample"].to_numpy(), rec[a].to_numpy(), linewidth=0.6, label=a)
        axp.set_title(f"Raw currents example ({dataset}, {rec_name})")
        axp.set_xlabel("sample")
        axp.set_ylabel("current")
    axes[0].legend(ncol=6, fontsize=8)
    save_fig(PLOTS_DIR / 'raw_signal_example.png')
    lines.append(f"![Raw signal example](plots/raw_signal_example.png)")
    lines.append("")

    stability_rows = []
    for (dataset, recording), rec in df.groupby(["dataset", "recording"], observed=True):
        rec = rec.sort_values("sample")
        x = rec["A2"].to_numpy(dtype=float)
        edges = np.linspace(0, len(x), 6, dtype=int)
        seg_means = [float(np.mean(x[edges[i] : edges[i + 1]])) for i in range(5)]
        seg_stds = [float(np.std(x[edges[i] : edges[i + 1]], ddof=0)) for i in range(5)]
        seg_energy = [float(np.mean(x[edges[i] : edges[i + 1]] ** 2)) for i in range(5)]
        stability_rows.append(
            {
                "dataset": dataset,
                "recording": recording,
                "mass_g": float(rec["mass_g"].iloc[0]),
                "a2_mean_cv_pct": 100 * np.std(seg_means) / (abs(np.mean(seg_means)) + 1e-12),
                "a2_std_cv_pct": 100 * np.std(seg_stds) / (abs(np.mean(seg_stds)) + 1e-12),
                "a2_energy_cv_pct": 100 * np.std(seg_energy) / (abs(np.mean(seg_energy)) + 1e-12),
                "a2_mean_range": max(seg_means) - min(seg_means),
            }
        )
    stab = pd.DataFrame(stability_rows)
    stab_summary = (
        stab.groupby("dataset", observed=True)[
            ["a2_mean_cv_pct", "a2_std_cv_pct", "a2_energy_cv_pct", "a2_mean_range"]
        ]
        .median()
        .reset_index()
    )
    lines += [
        "### Cycle stability (A2, 5 equal segments per recording)",
        "For each recording, A2 is split into 5 contiguous segments and per-segment statistics are compared. Low CV across segments indicates stable repetitions.",
        "",
        "Median stability metrics per dataset:",
        "",
        df_to_md(stab_summary),
        "",
    ]

    plt.figure(figsize=(10, 4))
    sns.boxplot(data=stab, x="dataset", y="a2_energy_cv_pct", color="#4C72B0")
    plt.title("Cycle stability: A2 energy CV across 5 segments (%)")
    plt.xlabel("dataset")
    plt.ylabel("CV (%)")
    save_fig(PLOTS_DIR / 'cycle_stability_a2_energy_cv.png')
    lines.append(f"![Cycle stability](plots/cycle_stability_a2_energy_cv.png)")
    lines.append("")

    example_dataset = "D1"
    rec_name = df[df["dataset"] == example_dataset]["recording"].iloc[0]
    rec = df[df["recording"] == rec_name].sort_values("sample")
    x = rec["A2"].to_numpy(dtype=float)
    edges = np.linspace(0, len(x), 6, dtype=int)
    plt.figure(figsize=(10, 4))
    for i in range(5):
        seg = x[edges[i] : edges[i + 1]]
        plt.plot(np.arange(len(seg)), seg, linewidth=0.8, label=f"cycle {i + 1}")
    plt.title(f"A2 cycle overlay (equal split) — {rec_name}")
    plt.xlabel("sample within cycle")
    plt.ylabel("A2 current")
    plt.legend()
    save_fig(PLOTS_DIR / 'a2_cycle_overlay.png')
    lines.append(f"![A2 cycle overlay](plots/a2_cycle_overlay.png)")
    lines.append("")
    return "\n".join(lines)


def section_features(df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    lines = ["## 3. Feature engineering (per paper)", ""]
    lines.append(
        "For each measurement window, 6 statistics are extracted per axis (A1-A6), total 36 features: `mean`, `min`, `max`, `median`, `std`, and signal energy `E = (1/N) * sum(x_n^2)` (matches the paper formula)."
    )
    lines.append("")
    lines.append(
        "As requested, each recording (~5350 samples, 5 A2 motion cycles) is split into 5 cycles by detecting prominent peaks in the centered |A2| signal and cutting at midpoints between peaks (fallback: equal contiguous split). Features are extracted per cycle, yielding 5 observations per (recording, mass) and enough samples for training."
    )
    lines.append("")

    feat_df = build_feature_table(df, n_cycles=5, axis_for_split="A2")
    per_rec = feat_df.groupby(["dataset", "recording"], observed=True).size()
    lines += [
        "### Extraction result",
        f"- Feature rows (cycle-level): **{len(feat_df)}**",
        f"- Features per row: **{len(feature_columns())}**",
        f"- Rows per recording: min={int(per_rec.min())}, max={int(per_rec.max())}, median={int(per_rec.median())}",
        f"- Datasets: {sorted(feat_df['dataset'].unique())}",
        "",
    ]

    whole_rows = []
    meta_cols = ["dataset", "robot", "series", "recording", "mass_g"]
    for meta, rec in df.groupby(meta_cols, sort=False, observed=True):
        rec = rec.sort_values("sample")
        row = dict(zip(meta_cols, meta, strict=False))
        for axis in AXES:
            x = rec[axis].to_numpy(dtype=float)
            row[f"{axis}_mean"] = float(np.mean(x))
            row[f"{axis}_energy"] = float(np.mean(x**2))
        whole_rows.append(row)
    whole_df = pd.DataFrame(whole_rows)
    lines += [
        "### Granularity check",
        f"- Per whole 5-cycle measurement: **{len(whole_df)}** rows (16 masses × 8 datasets = 128).",
        f"- Per cycle (used): **{len(feat_df)}** rows (16 masses × 5 cycles × 8 datasets = 640).",
        "Per-cycle extraction is used for modeling because it provides enough observations per dataset while preserving cycle-level variability.",
        "",
    ]
    feat_path = FEATURES_PATH
    feat_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(feat_path, index=False)
    lines += [f"Saved feature table: `{feat_path}`", ""]
    return "\n".join(lines), feat_df


def section_feature_analysis(feat_df: pd.DataFrame) -> str:
    lines = ["## 4. Feature analysis (36 features)", ""]
    feat_cols = feature_columns()

    corr = feat_df[feat_cols].corr()
    plt.figure(figsize=(14, 12))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True)
    plt.title("Correlation matrix of 36 features")
    save_fig(PLOTS_DIR / 'feature_correlation_heatmap.png')
    lines.append(f"![Correlation heatmap](plots/feature_correlation_heatmap.png)")
    lines.append("")

    corr_pairs = []
    for i, c1 in enumerate(feat_cols):
        for c2 in feat_cols[i + 1 :]:
            corr_pairs.append((c1, c2, float(corr.loc[c1, c2])))
    corr_pairs.sort(key=lambda t: abs(t[2]), reverse=True)
    top_pairs = pd.DataFrame(corr_pairs[:15], columns=["feature_1", "feature_2", "corr"])
    lines += ["### Top correlated feature pairs", df_to_md(top_pairs), ""]

    X = feat_df[feat_cols].copy()
    Xs = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    vif_rows = []
    for i, col in enumerate(feat_cols):
        try:
            vif = float(variance_inflation_factor(Xs.values, i))
        except Exception:
            vif = float("nan")
        vif_rows.append({"feature": col, "VIF": vif})
    vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
    lines += [
        "### Multicollinearity (VIF)",
        "VIF computed on standardized features (high VIF indicates redundancy/multicollinearity).",
        "",
        df_to_md(vif_df.head(20)),
        "",
        f"- Features with VIF > 10: **{int((vif_df['VIF'] > 10).sum())}** / {len(vif_df)}",
        f"- Features with VIF > 100: **{int((vif_df['VIF'] > 100).sum())}** / {len(vif_df)}",
        "",
    ]

    plt.figure(figsize=(12, 5))
    plot_vif = vif_df.copy()
    plot_vif["VIF_plot"] = np.minimum(plot_vif["VIF"], 200)
    sns.barplot(data=plot_vif.head(25), x="VIF_plot", y="feature", color="#dd8452")
    plt.title("Top 25 features by VIF (capped at 200)")
    plt.xlabel("VIF (capped)")
    save_fig(PLOTS_DIR / 'feature_vif_top25.png')
    lines.append(f"![VIF](plots/feature_vif_top25.png)")
    lines.append("")

    fig, axes = plt.subplots(6, 6, figsize=(18, 16))
    axes = axes.ravel()
    for i, col in enumerate(feat_cols):
        ax = axes[i]
        ax.hist(feat_df[col].to_numpy(), bins=30, color="#4C72B0", alpha=0.8)
        ax.set_title(col, fontsize=7)
        ax.tick_params(labelsize=6)
    for j in range(len(feat_cols), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Feature distributions (36)", fontsize=12)
    save_fig(PLOTS_DIR / 'feature_distributions.png')
    lines.append(f"![Feature distributions](plots/feature_distributions.png)")
    lines.append("")

    y = feat_df["mass_g"].to_numpy(dtype=float)
    target_corr = []
    for col in feat_cols:
        x = feat_df[col].to_numpy(dtype=float)
        p = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 else float("nan")
        s = float(stats.spearmanr(x, y, nan_policy="omit").correlation)
        target_corr.append({"feature": col, "pearson_with_mass": p, "spearman_with_mass": s})
    tc_df = pd.DataFrame(target_corr).sort_values(
        "pearson_with_mass", key=lambda s: s.abs(), ascending=False
    )
    lines += ["### Dependence on target (mass_g)", df_to_md(tc_df.head(15)), ""]

    top6 = tc_df.head(6)["feature"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.ravel()
    for ax, col in zip(axes, top6, strict=False):
        for robot, color in [("R1", "#4C72B0"), ("R2", "#dd8452")]:
            sub = feat_df[feat_df["robot"] == robot]
            ax.scatter(sub["mass_g"], sub[col], s=8, alpha=0.4, label=robot, color=color)
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("mass_g")
    axes[0].legend(fontsize=8)
    fig.suptitle("Top features vs mass (by |Pearson|)", fontsize=12)
    save_fig(PLOTS_DIR / 'top_features_vs_mass.png')
    lines.append(f"![Top features vs mass](plots/top_features_vs_mass.png)")
    lines.append("")

    lines += [
        "### Domain shift: R1 vs R2",
        "Feature distributions are compared between robots (all series combined) to visualize domain shift.",
        "",
    ]
    fig, axes = plt.subplots(6, 6, figsize=(18, 16))
    axes = axes.ravel()
    for i, col in enumerate(feat_cols):
        ax = axes[i]
        for robot, color in [("R1", "#4C72B0"), ("R2", "#dd8452")]:
            vals = feat_df.loc[feat_df["robot"] == robot, col].to_numpy(dtype=float)
            ax.hist(vals, bins=25, alpha=0.5, label=robot, color=color, density=True)
        ax.set_title(col, fontsize=7)
        ax.tick_params(labelsize=6)
    for j in range(len(feat_cols), len(axes)):
        axes[j].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.suptitle("Feature distributions by robot (R1 vs R2)", fontsize=12)
    save_fig(PLOTS_DIR / 'feature_distributions_r1_vs_r2.png')
    lines.append(
        f"![R1 vs R2 distributions](plots/feature_distributions_r1_vs_r2.png)"
    )
    lines.append("")

    shift_rows = []
    for col in feat_cols:
        r1 = feat_df.loc[feat_df["robot"] == "R1", col].to_numpy(dtype=float)
        r2 = feat_df.loc[feat_df["robot"] == "R2", col].to_numpy(dtype=float)
        pooled = np.sqrt((np.var(r1, ddof=0) + np.var(r2, ddof=0)) / 2)
        smd = float((np.mean(r1) - np.mean(r2)) / (pooled + 1e-12))
        ks_stat, ks_p = stats.ks_2samp(r1, r2, alternative="two-sided", method="auto")
        shift_rows.append(
            {
                "feature": col,
                "r1_mean": float(np.mean(r1)),
                "r2_mean": float(np.mean(r2)),
                "smd_r1_minus_r2": smd,
                "ks_statistic": float(ks_stat),
                "ks_p_value": float(ks_p),
            }
        )
    shift_df = pd.DataFrame(shift_rows).sort_values(
        "smd_r1_minus_r2", key=lambda s: s.abs(), ascending=False
    )
    lines += [
        "Largest distribution shifts (standardized mean difference, R1-R2):",
        "",
        df_to_md(shift_df.head(15)),
        "",
    ]

    # Kolmogorov-Smirnov test (R1 vs R2) for each feature
    ks_df = pd.DataFrame(shift_rows).sort_values(["ks_p_value", "ks_statistic"], ascending=[True, False])
    n_sig_005 = int((ks_df["ks_p_value"] < 0.05).sum())
    n_sig_001 = int((ks_df["ks_p_value"] < 0.001).sum())
    lines += [
        "### Kolmogorov-Smirnov test (R1 vs R2, per feature)",
        "Two-sample KS test compares empirical distributions of each feature between robots R1 and R2 (H0: same distribution).",
        "",
        f"- Features with p < 0.05: **{n_sig_005}** / {len(ks_df)}",
        f"- Features with p < 0.001: **{n_sig_001}** / {len(ks_df)}",
        "",
        df_to_md(ks_df[["feature", "ks_statistic", "ks_p_value", "smd_r1_minus_r2"]].head(20)),
        "",
    ]

    plt.figure(figsize=(12, 5))
    ks_plot = ks_df.sort_values("ks_statistic", ascending=False).head(25)
    colors = ["#c44e52" if p < 0.05 else "#55A868" for p in ks_plot["ks_p_value"]]
    plt.barh(ks_plot["feature"][::-1], ks_plot["ks_statistic"][::-1], color=colors[::-1])
    plt.xlabel("KS statistic (R1 vs R2)")
    plt.title("Top 25 features by KS statistic (red: p < 0.05)")
    lines.append(f"![KS test R1 vs R2]({{}})".format("plots/ks_r1_vs_r2.png"))
    save_fig(PLOTS_DIR / 'ks_r1_vs_r2.png')
    # fix the link we just appended wrongly
    lines[-1] = "![KS test R1 vs R2](plots/ks_r1_vs_r2.png)"
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA for KUKA payload dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to KUKA_samples.csv")
    args = parser.parse_args()

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")
    df = load_raw(args.data)

    report = [
        "# EDA Report — KUKA payload estimation",
        "",
        f"Data source: `{args.data}`",
        "",
        "Dataset mapping (paper notation): R1 series 1-4 -> D1-D4, R2 series 5-8 -> D5-D8.",
        "",
        section_structure(df),
        section_outliers(df),
    ]
    s3, feat_df = section_features(df)
    report.append(s3)
    report.append(section_feature_analysis(feat_df))
    report += [
        "## Notes",
        "",
        "- The preprocessed combined CSV (`KUKA_samples.csv`) is used as the data source; it contains the same signals (sample index + A1-A6 currents) with robot/series/mass metadata.",
        "- No random row shuffling is used; all splits in paper_reproducing are by dataset (D1-D8).",
        "- Raw outliers are reported but not removed because spikes can be physically meaningful for motor currents.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")
    print(f"Wrote plots to {PLOTS_DIR}/")
    print(f"Feature rows: {len(feat_df)}")


if __name__ == "__main__":
    main()
