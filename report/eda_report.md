# EDA Report — KUKA payload estimation

Data source: `/home/chivi/Projects/Skoltech/intelligent_data_analysis/final/data/KUKA_samples.csv`

Dataset mapping (paper notation): R1 series 1-4 -> D1-D4, R2 series 5-8 -> D5-D8.

## 1. Data structure and quality

- Rows: **685400**
- Columns: **12** (`recording, robot, series, mass_g, sample, A1, A2, A3, A4, A5, A6, dataset`)
- Robots: ['R1', 'R2']
- Datasets (series): ['D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8']
- Mass values (g): [np.float64(434.0), np.float64(437.0), np.float64(579.0), np.float64(582.0), np.float64(724.0), np.float64(727.0), np.float64(869.0), np.float64(872.0), np.float64(1014.0), np.float64(1017.0), np.float64(1160.0), np.float64(1163.0), np.float64(1305.0), np.float64(1307.0), np.float64(1450.0), np.float64(1451.0), np.float64(1594.0), np.float64(1597.0), np.float64(1739.0), np.float64(1884.0), np.float64(2029.0), np.float64(2030.0), np.float64(2174.0), np.float64(2175.0), np.float64(2317.0), np.float64(2319.0), np.float64(2463.0), np.float64(2464.0), np.float64(2609.0)]
- Recordings (unique): 128

### Dtypes
| column | dtype |
| --- | --- |
| recording | object |
| robot | object |
| series | int64 |
| mass_g | float64 |
| sample | int64 |
| A1 | float64 |
| A2 | float64 |
| A3 | float64 |
| A4 | float64 |
| A5 | float64 |
| A6 | float64 |
| dataset | object |

### Missing values and duplicates
- Missing values total: **0**
- Duplicate rows: **0**

### Per-dataset summary
| dataset | robot | series | recordings | masses | rows | min_sample | max_sample |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D1 | R1 | 1 | 16 | 16 | 85935 | 0 | 21880 |
| D2 | R1 | 2 | 16 | 16 | 85606 | 0 | 21464 |
| D3 | R1 | 3 | 16 | 16 | 85572 | 0 | 21404 |
| D4 | R1 | 4 | 16 | 16 | 85608 | 0 | 21444 |
| D5 | R2 | 5 | 16 | 16 | 85829 | 0 | 21464 |
| D6 | R2 | 6 | 16 | 16 | 85621 | 0 | 21456 |
| D7 | R2 | 7 | 16 | 16 | 85611 | 0 | 21424 |
| D8 | R2 | 8 | 16 | 16 | 85618 | 0 | 21472 |

### Samples per recording
- min: 5329, median: 5351, max: 5471, mean: 5354.7

## 2. Raw current outliers and cycle stability

### Outliers in raw currents (IQR / Z-score)
| axis | q1 | q3 | iqr | iqr_outliers | iqr_outliers_pct | zscore_gt3 | zscore_gt3_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | -0.005436 | -0.000763 | 0.004673 | 72068 | 10.51 | 27817 | 4.059 |
| A2 | -0.6378 | -0.4759 | 0.1619 | 221331 | 32.29 | 15335 | 2.237 |
| A3 | -0.5437 | -0.4084 | 0.1352 | 25258 | 3.685 | 10587 | 1.545 |
| A4 | -0.04506 | 0.09208 | 0.1371 | 0 | 0 | 0 | 0 |
| A5 | 0.02213 | 0.1133 | 0.09122 | 50704 | 7.398 | 9966 | 1.454 |
| A6 | -0.05655 | 0.02089 | 0.07744 | 11561 | 1.687 | 813 | 0.1186 |

Note: raw motor-current signals can contain physically meaningful spikes; outliers are reported for awareness and are not removed automatically.

![Raw current boxplots](plots/raw_current_boxplots.png)

![Raw signal example](plots/raw_signal_example.png)

### Cycle stability (A2, 5 equal segments per recording)
For each recording, A2 is split into 5 contiguous segments and per-segment statistics are compared. Low CV across segments indicates stable repetitions.

Median stability metrics per dataset:

| dataset | a2_mean_cv_pct | a2_std_cv_pct | a2_energy_cv_pct | a2_mean_range |
| --- | --- | --- | --- | --- |
| D1 | 12.42 | 50 | 19.01 | 0.1815 |
| D2 | 13.58 | 50.03 | 19.65 | 0.1753 |
| D3 | 13.98 | 50.04 | 19.58 | 0.1842 |
| D4 | 13.98 | 49.99 | 19.6 | 0.1912 |
| D5 | 10.92 | 50.12 | 20.63 | 0.1439 |
| D6 | 12.39 | 50.06 | 21.29 | 0.1367 |
| D7 | 12.47 | 50.05 | 20.87 | 0.1385 |
| D8 | 12.46 | 50.05 | 20.86 | 0.1378 |

![Cycle stability](plots/cycle_stability_a2_energy_cv.png)

![A2 cycle overlay](plots/a2_cycle_overlay.png)

## 3. Feature engineering (per paper)

For each measurement window, 6 statistics are extracted per axis (A1-A6), total 36 features: `mean`, `min`, `max`, `median`, `std`, and signal energy `E = (1/N) * sum(x_n^2)` (matches the paper formula).

As requested, each recording (~5350 samples, 5 A2 motion cycles) is split into 5 cycles by detecting prominent peaks in the centered |A2| signal and cutting at midpoints between peaks (fallback: equal contiguous split). Features are extracted per cycle, yielding 5 observations per (recording, mass) and enough samples for training.

### Extraction result
- Feature rows (cycle-level): **640**
- Features per row: **36**
- Rows per recording: min=5, max=5, median=5
- Datasets: ['D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8']

### Granularity check
- Per whole 5-cycle measurement: **128** rows (16 masses × 8 datasets = 128).
- Per cycle (used): **640** rows (16 masses × 5 cycles × 8 datasets = 640).
Per-cycle extraction is used for modeling because it provides enough observations per dataset while preserving cycle-level variability.

Saved feature table: `report/features.csv`

## 4. Feature analysis (36 features)

![Correlation heatmap](plots/feature_correlation_heatmap.png)

### Top correlated feature pairs
| feature_1 | feature_2 | corr |
| --- | --- | --- |
| A4_mean | A4_median | 0.9998 |
| A1_mean | A1_median | 0.9993 |
| A4_mean | A4_max | 0.9982 |
| A4_max | A4_median | 0.9981 |
| A3_mean | A3_energy | -0.9937 |
| A3_mean | A3_median | 0.9884 |
| A4_mean | A6_min | 0.9883 |
| A4_median | A6_min | 0.9883 |
| A4_max | A6_min | 0.9865 |
| A3_median | A3_energy | -0.9833 |
| A6_std | A6_energy | 0.981 |
| A2_min | A5_max | -0.9746 |
| A4_mean | A4_min | 0.9734 |
| A5_mean | A5_median | 0.971 |
| A4_min | A4_median | 0.9693 |

### Multicollinearity (VIF)
VIF computed on standardized features (high VIF indicates redundancy/multicollinearity).

| feature | VIF |
| --- | --- |
| A4_mean | 8.459e+04 |
| A4_median | 5.29e+04 |
| A4_max | 8257 |
| A3_energy | 6038 |
| A4_min | 5858 |
| A3_mean | 3304 |
| A1_mean | 3097 |
| A1_median | 2657 |
| A2_energy | 2147 |
| A3_median | 1894 |
| A2_std | 1733 |
| A5_mean | 1700 |
| A2_mean | 1261 |
| A6_std | 919.2 |
| A5_max | 896.8 |
| A3_min | 697.6 |
| A5_std | 600.2 |
| A6_min | 575 |
| A4_std | 417.8 |
| A6_mean | 398.1 |

- Features with VIF > 10: **36** / 36
- Features with VIF > 100: **30** / 36

![VIF](plots/feature_vif_top25.png)

![Feature distributions](plots/feature_distributions.png)

### Dependence on target (mass_g)
| feature | pearson_with_mass | spearman_with_mass |
| --- | --- | --- |
| A3_min | -0.9868 | -0.9826 |
| A5_max | 0.985 | 0.9933 |
| A5_std | 0.963 | 0.9613 |
| A2_min | -0.9563 | -0.9656 |
| A3_energy | 0.9246 | 0.9217 |
| A3_mean | -0.9168 | -0.9131 |
| A5_mean | 0.8945 | 0.9092 |
| A5_energy | 0.8938 | 0.9484 |
| A3_median | -0.8864 | -0.8843 |
| A2_mean | -0.8431 | -0.8589 |
| A5_median | 0.7994 | 0.8279 |
| A3_max | -0.7841 | -0.8579 |
| A5_min | 0.7505 | 0.7676 |
| A2_median | -0.7347 | -0.7663 |
| A2_energy | 0.611 | 0.6272 |

![Top features vs mass](plots/top_features_vs_mass.png)

### Domain shift: R1 vs R2
Feature distributions are compared between robots (all series combined) to visualize domain shift.

![R1 vs R2 distributions](plots/feature_distributions_r1_vs_r2.png)

Largest distribution shifts (standardized mean difference, R1-R2):

| feature | r1_mean | r2_mean | smd_r1_minus_r2 | ks_statistic | ks_p_value |
| --- | --- | --- | --- | --- | --- |
| A6_std | 0.0793 | 0.02318 | 10.67 | 1 | 1.39e-191 |
| A6_energy | 0.007179 | 0.0006058 | 9.209 | 1 | 1.39e-191 |
| A4_max | -0.028 | 0.1034 | -7.161 | 1 | 1.39e-191 |
| A4_mean | -0.03511 | 0.0926 | -6.902 | 1 | 1.39e-191 |
| A4_median | -0.03537 | 0.09323 | -6.9 | 1 | 1.39e-191 |
| A6_min | -0.09969 | -0.03236 | -6.621 | 1 | 1.39e-191 |
| A4_min | -0.0409 | 0.07604 | -4.948 | 0.95 | 4.358e-160 |
| A4_energy | 0.00184 | 0.008732 | -4.741 | 1 | 1.39e-191 |
| A6_max | 0.1254 | 0.05669 | 4.282 | 1 | 1.39e-191 |
| A2_max | 1.527 | 1.453 | 3.464 | 0.975 | 9.29e-174 |
| A2_median | -0.6069 | -0.5383 | -1.414 | 0.5406 | 3.183e-43 |
| A5_min | 0.04163 | -0.002152 | 1.297 | 0.5844 | 5.975e-51 |
| A2_energy | 0.5634 | 0.4698 | 1.254 | 0.5156 | 3.783e-39 |
| A6_median | -0.03621 | -0.01055 | -1.019 | 0.6813 | 4.945e-71 |
| A3_median | -0.4251 | -0.4916 | 1.017 | 0.3875 | 8.167e-22 |

### Kolmogorov-Smirnov test (R1 vs R2, per feature)
Two-sample KS test compares empirical distributions of each feature between robots R1 and R2 (H0: same distribution).

- Features with p < 0.05: **36** / 36
- Features with p < 0.001: **34** / 36

| feature | ks_statistic | ks_p_value | smd_r1_minus_r2 |
| --- | --- | --- | --- |
| A4_mean | 1 | 1.39e-191 | -6.902 |
| A4_max | 1 | 1.39e-191 | -7.161 |
| A4_median | 1 | 1.39e-191 | -6.9 |
| A4_energy | 1 | 1.39e-191 | -4.741 |
| A6_min | 1 | 1.39e-191 | -6.621 |
| A6_max | 1 | 1.39e-191 | 4.282 |
| A6_std | 1 | 1.39e-191 | 10.67 |
| A6_energy | 1 | 1.39e-191 | 9.209 |
| A2_max | 0.975 | 9.29e-174 | 3.464 |
| A4_min | 0.95 | 4.358e-160 | -4.948 |
| A4_std | 0.9375 | 5.628e-154 | -0.9969 |
| A6_median | 0.6813 | 4.945e-71 | -1.019 |
| A2_std | 0.6656 | 1.715e-67 | 0.723 |
| A5_min | 0.5844 | 5.975e-51 | 1.297 |
| A2_median | 0.5406 | 3.183e-43 | -1.414 |
| A6_mean | 0.5406 | 3.183e-43 | -0.452 |
| A2_energy | 0.5156 | 3.783e-39 | 1.254 |
| A5_median | 0.4844 | 2.191e-34 | 1.004 |
| A1_energy | 0.475 | 5.011e-33 | 0.7318 |
| A1_std | 0.4281 | 1.073e-26 | 0.5755 |

![KS test R1 vs R2](plots/ks_r1_vs_r2.png)

## Notes

- The preprocessed combined CSV (`KUKA_samples.csv`) is used as the data source; it contains the same signals (sample index + A1-A6 currents) with robot/series/mass metadata.
- No random row shuffling is used; all splits in paper_reproducing are by dataset (D1-D8).
- Raw outliers are reported but not removed because spikes can be physically meaningful for motor currents.
