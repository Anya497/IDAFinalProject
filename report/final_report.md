# Final Report — Extended paper_reproducing (KUKA payload)

## Setup

- Data: preprocessed `KUKA_samples.csv`, 8 datasets D1-D8 (R1: D1-D4, R2: D5-D8), 16 masses, 5 A2 cycles per recording.
- Observations: 640 cycle-level samples (80 per dataset), 36 features (6 stats × 6 axes A1-A6).
- Validation: strict Leave-Dataset-Out by dataset (no cycle/sample shuffling).
- Preprocessing: Z-score for X and y, fit on train only; predictions inverse-transformed to grams.
- Scenarios: mixed_source (D1-D3,D5-D7→D4,D8), same_robot_R1 (D1-D3→D4), same_robot_R2 (D5-D7→D8), direct_cross_robot_r1_to_r2 (D1-D4→D5-D8).

## Models

- MLP (512-512): ReLU, Adam, lr=1e-3, 150 epochs, MSE, random_state=42.
- SVR (corrected): RBF kernel, tuned via GridSearchCV + GroupKFold (by dataset) on train; grid: C=[100,500,1000,5000], epsilon=[0.001,0.005,0.01], gamma=['scale',0.01,0.001], kernel=['rbf']. Scaling inside CV via Pipeline.
- Random Forest: n_estimators=400, random_state=42.
- LSTM: raw windowed signals (A1-A6), downsampled to 512 steps, 2-layer LSTM (hidden=64), Adam lr=1e-3, 60 epochs.
- LightGBM: tuned via GroupKFold on train (num_leaves [7,15,31], learning_rate [0.03,0.05,0.1], n_estimators [100,300,500], min_child_samples [5,10,20], reg_alpha/reg_lambda [0,0.1,1]).
- BART (pymc-bart): m=50 trees, chains=2, draws=500, tune=500; point prediction = posterior mean of mu; 95% credible interval = 2.5/97.5% quantiles of mu posterior.

## 1. Summary metrics (all models, all scenarios)

| paper_reproducing | model | MAE_g | RMSE_g | MSE_g2 | R2 | Accuracy_15g_pct | Accuracy_50g_pct | coverage_95_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mixed_source | MLP_512_512 | 6.486 | 8.709 | 75.84 | 0.9998 | 90 | 100 | nan |
| mixed_source | SVR_RBF_tuned | 5.064 | 6.124 | 37.51 | 0.9999 | 98.75 | 100 | nan |
| mixed_source | RandomForest | 5.195 | 13.31 | 177.3 | 0.9996 | 90.62 | 98.12 | nan |
| mixed_source | LSTM_raw | 27.49 | 32.73 | 1072 | 0.9976 | 28.12 | 88.75 | nan |
| mixed_source | LightGBM | 11.57 | 31.37 | 983.9 | 0.9978 | 86.25 | 93.12 | nan |
| mixed_source | BART | 66.21 | 84.64 | 7163 | 0.9839 | 12.5 | 46.25 | 50 |
| same_robot_R1 | MLP_512_512 | 6.843 | 9.581 | 91.79 | 0.9998 | 92.5 | 100 | nan |
| same_robot_R1 | SVR_RBF_tuned | 5.436 | 7.144 | 51.04 | 0.9999 | 93.75 | 100 | nan |
| same_robot_R1 | RandomForest | 4.74 | 11.59 | 134.2 | 0.9997 | 93.75 | 97.5 | nan |
| same_robot_R1 | LSTM_raw | 16.11 | 20.21 | 408.4 | 0.9991 | 56.25 | 98.75 | nan |
| same_robot_R1 | LightGBM | 3.575 | 16.08 | 258.4 | 0.9994 | 96.25 | 97.5 | nan |
| same_robot_R1 | BART | 83.49 | 105.4 | 1.11e+04 | 0.975 | 8.75 | 38.75 | 70 |
| same_robot_R2 | MLP_512_512 | 9.761 | 11.58 | 134.2 | 0.9997 | 78.75 | 100 | nan |
| same_robot_R2 | SVR_RBF_tuned | 5.064 | 6.351 | 40.34 | 0.9999 | 97.5 | 100 | nan |
| same_robot_R2 | RandomForest | 4.549 | 8.56 | 73.28 | 0.9998 | 95 | 100 | nan |
| same_robot_R2 | LSTM_raw | 19.46 | 25.93 | 672.5 | 0.9985 | 51.25 | 93.75 | nan |
| same_robot_R2 | LightGBM | 2.802 | 6.129 | 37.57 | 0.9999 | 97.5 | 100 | nan |
| same_robot_R2 | BART | 65.65 | 86.67 | 7512 | 0.9832 | 20 | 53.75 | 67.5 |
| direct_cross_robot_r1_to_r2 | MLP_512_512 | 100.1 | 130.5 | 1.704e+04 | 0.9619 | 11.56 | 41.25 | nan |
| direct_cross_robot_r1_to_r2 | SVR_RBF_tuned | 397 | 417.4 | 1.742e+05 | 0.6102 | 0 | 1.25 | nan |
| direct_cross_robot_r1_to_r2 | RandomForest | 186.1 | 224.6 | 5.046e+04 | 0.8871 | 1.875 | 14.06 | nan |
| direct_cross_robot_r1_to_r2 | LSTM_raw | 1001 | 1122 | 1.258e+06 | -1.815 | 0 | 0 | nan |
| direct_cross_robot_r1_to_r2 | LightGBM | 174.6 | 203 | 4.122e+04 | 0.9078 | 0.625 | 10.62 | nan |
| direct_cross_robot_r1_to_r2 | BART | 367.9 | 418.8 | 1.754e+05 | 0.6075 | 2.5 | 4.062 | 10.94 |

Full table: `report/all_models_results.csv`.

## 2. Bootstrap 95% CIs (mixed-source, 1000 resamples, N=160)

| model | metric | mean | ci_low | ci_high |
| --- | --- | --- | --- | --- |
| MLP_512_512 | MAE_g | 6.473 | 5.618 | 7.34 |
| MLP_512_512 | RMSE_g | 8.664 | 7.53 | 9.862 |
| SVR_RBF_tuned | MAE_g | 5.056 | 4.539 | 5.581 |
| SVR_RBF_tuned | RMSE_g | 6.114 | 5.531 | 6.665 |
| RandomForest | MAE_g | 5.233 | 3.578 | 7.225 |
| RandomForest | RMSE_g | 13.25 | 9.253 | 17.23 |
| LSTM_raw | MAE_g | 27.44 | 24.66 | 30.31 |
| LSTM_raw | RMSE_g | 32.65 | 29.54 | 36.14 |
| LightGBM | MAE_g | 11.61 | 7.445 | 16.34 |
| LightGBM | RMSE_g | 31.05 | 20.85 | 40.71 |
| BART | MAE_g | 65.79 | 57.87 | 73.76 |
| BART | RMSE_g | 83.9 | 72.72 | 95.44 |

## 3. Statistical tests (mixed-source, absolute errors, N=160)

### Friedman test (all 6 models)
- statistic = 434.978571
- p-value = 8.53328e-92

### Pairwise Wilcoxon signed-rank + Holm-Bonferroni
| model_a | model_b | statistic | p_value | p_holm |
| --- | --- | --- | --- | --- |
| SVR_RBF_tuned | BART | 28 | 8.871e-28 | 1.331e-26 |
| MLP_512_512 | BART | 52 | 1.39e-27 | 1.947e-26 |
| RandomForest | BART | 303 | 1.386e-25 | 1.801e-24 |
| SVR_RBF_tuned | LSTM_raw | 314 | 1.688e-25 | 2.026e-24 |
| MLP_512_512 | LSTM_raw | 465 | 2.453e-24 | 2.698e-23 |
| RandomForest | LSTM_raw | 780 | 5.28e-22 | 5.28e-21 |
| LightGBM | BART | 1075 | 6.241e-20 | 5.617e-19 |
| LSTM_raw | BART | 1915 | 1.268e-14 | 1.014e-13 |
| LSTM_raw | LightGBM | 2074 | 1.021e-13 | 7.148e-13 |
| MLP_512_512 | RandomForest | 3688 | 2.753e-06 | 1.652e-05 |
| SVR_RBF_tuned | RandomForest | 4078 | 5.721e-05 | 0.0002861 |
| RandomForest | LightGBM | 4686 | 0.002806 | 0.01123 |
| MLP_512_512 | LightGBM | 4846 | 0.006615 | 0.01985 |
| MLP_512_512 | SVR_RBF_tuned | 5025 | 0.01592 | 0.03185 |
| SVR_RBF_tuned | LightGBM | 5176 | 0.03129 | 0.03185 |

### Diebold-Mariano (selected pairs: MLP, RF, LightGBM, BART)
| model_a | model_b | loss | dm_statistic | p_value | mean_loss_diff |
| --- | --- | --- | --- | --- | --- |
| MLP_512_512 | RandomForest | squared_error | -1.791 | 0.07523 | -101.4 |
| MLP_512_512 | RandomForest | absolute_error | 1.359 | 0.176 | 1.291 |
| MLP_512_512 | LightGBM | squared_error | -2.996 | 0.003176 | -908 |
| MLP_512_512 | LightGBM | absolute_error | -2.221 | 0.02779 | -5.079 |
| MLP_512_512 | BART | squared_error | -7.126 | 3.402e-11 | -7087 |
| MLP_512_512 | BART | absolute_error | -14.01 | 1.517e-29 | -59.72 |
| RandomForest | LightGBM | squared_error | -3.091 | 0.002353 | -806.6 |
| RandomForest | LightGBM | absolute_error | -3.65 | 0.0003552 | -6.37 |
| RandomForest | BART | squared_error | -6.984 | 7.379e-11 | -6986 |
| RandomForest | BART | absolute_error | -13.81 | 5.21e-29 | -61.02 |
| LightGBM | BART | squared_error | -5.785 | 3.745e-08 | -6179 |
| LightGBM | BART | absolute_error | -10.78 | 1.114e-20 | -54.65 |

## 4. BART uncertainty coverage (95% credible interval)

- Mixed-source (D4,D8): **50.00%**
- Direct cross-robot R1→R2 (D5-D8): **10.94%**

## 5. Plots

- `plots/abs_error_boxplot_mixed_source.png`
- `plots/wilcoxon_holm_pvalues_mixed_source.png`
- `plots/bart_intervals_mixed_source.png`
- `plots/bart_intervals_cross_robot_r1_to_r2.png`

## 6. Analytical conclusions

### 6.1. Why 640 single cycles instead of 128 full files improves trees and test power

- Splitting each 16-mass × 5-cycle recording into 5 cycle-level observations increases the sample from 128 to 640 (80 per dataset) while preserving the same physical measurements. This gives tree ensembles (RF/LightGBM/BART) more training rows to learn stable split thresholds and reduces estimator variance from cycle-to-cycle noise.
- For statistical tests, mixed-source evaluation yields N=160 paired test errors (instead of 32), which substantially increases power of paired nonparametric tests (Friedman/Wilcoxon/DM): moderate differences become detectable and confidence intervals narrow.
- Tradeoff: cycles from the same recording are correlated; Leave-Dataset-Out by dataset prevents leakage across datasets/robots, but effective independent sample size is between 32 and 160. The split remains methodologically safe for dataset-level generalization.

### 6.2. Did LightGBM/BART beat MLP (512-512) and Random Forest? Is it statistically significant (p < 0.05)?

- Mixed-source MAE (g): SVR_tuned=5.06, RF=5.20, MLP=6.49, LightGBM=11.57, LSTM=27.49, BART=66.21.
- After SVR correction (C/epsilon/gamma tuned by GridSearchCV+GroupKFold), SVR became the best/among-best model on mixed-source (MAE 5.06 g, RMSE 6.12 g, Acc@15 98.75%), confirming the previous poor SVR result was caused by underfitting/mis-specified C and epsilon (epsilon=0.1 on standardized target created a too-wide insensitive zone).
- LightGBM did NOT beat MLP/RF/SVR on mixed-source; it was significantly worse than MLP/RF/SVR by Wilcoxon Holm-adjusted tests (see table).
- BART did NOT beat MLP/RF/SVR; it was significantly worse than all stronger models (p_holm << 0.05).
- Overall: LightGBM/BART do not outperform the best models in this mixed-source setup; SVR (properly tuned), RF, and MLP are the top group. Statistical significance should be read from the Wilcoxon Holm and DM tables above (p < 0.05 = significant).
- Wilcoxon (Holm): SVR_RBF_tuned vs BART: p=8.871e-28, p_holm=1.331e-26.
- Wilcoxon (Holm): MLP_512_512 vs BART: p=1.39e-27, p_holm=1.947e-26.
- Wilcoxon (Holm): RandomForest vs BART: p=1.386e-25, p_holm=1.801e-24.
- Wilcoxon (Holm): RandomForest vs LightGBM: p=0.002806, p_holm=0.01123.
- Wilcoxon (Holm): MLP_512_512 vs LightGBM: p=0.006615, p_holm=0.01985.
- Wilcoxon (Holm): SVR_RBF_tuned vs LightGBM: p=0.03129, p_holm=0.03185.

### 6.3. BART uncertainty under domain shift (R1 → R2)

- Mixed-source (D4,D8): 95% credible-interval coverage = **50.00%** (below nominal 95%, undercoverage in this configuration).
- Direct cross-robot transfer R1→R2 (D5-D8): coverage drops to **10.94%**, while error increases sharply (BART MAE 367.9 g; SVR also degrades badly to 397.0 g on cross-robot).
- Interpretation: BART uncertainty does not provide reliable out-of-domain warning. Under domain shift intervals fail to cover true masses (overconfident/wrong). Posterior uncertainty is conditional on the training manifold and does not automatically expand for a physically different robot; mixed-source training or explicit OOD/domain-shift detection is required.
