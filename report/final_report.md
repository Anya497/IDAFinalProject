# Sensorless payload estimation from KUKA motor currents

Final project report | 13 December 2026

## 1. Research question and physical setup

Can six internal motor-current signals estimate the mass carried by a KUKA KR3 R540? The robot repeats an A2 lift-like movement from −75° to −120° and back. A2 is commanded to move; the other motors remain active and compensate for coupled dynamics. The current traces therefore encode both load and robot-specific calibration. The goal is continuous mass estimation, not classification among 16 labels. [Bátrla et al. (2026)](https://doi.org/10.3390/s26154867) describe the setup and published experiment.

![A KUKA KR3 R540 from the source study](plots/kuka_kr3_paper.jpg){width=40%}

Figure 1. One of the study robots. Source: Bátrla et al., Sensors 26(15), Figure 3, CC BY 4.0.

## 2. Data and feature construction

The official [Zenodo archive](https://zenodo.org/records/21456277) was downloaded and verified against MD5 `efe9394bf2579f380832eed6d501c614`. It contains 128 original CSV traces and 685,400 current samples: 16 nominal mass levels × 4 series × 2 physical robots. Each trace records five repeated A2 movements at a 12 ms sampling period. R1 uses D1–D4 and R2 uses D5–D8. The same nominal level differs by up to a few grams between robots. No current spikes were removed.

For every detected motion, we calculate mean, minimum, maximum, median, population standard deviation and mean squared current for each of A1–A6: 36 features. This produces 640 cycle rows, but only 128 independently recorded traces. The separate full-record analysis has 128 rows and the same 36 definitions.

### Segmentation audit

We find the negative A2 current troughs to locate repeated motions. Every one of the 128 traces has exactly five troughs with 908–910 samples between them. The 50-sample lead-in and median period yield five complete 909-sample windows per trace. There was **zero fallback**; unexpected traces raise an error. The unused tail is 759–760 samples of post-motion idle current. The A2 energy coefficient of variation across the five cycles has median 0.41%. These same cycle boundaries are used for features and stability analysis.

![Verified A2 boundaries](plots/cycles_D1_437.png){width=85%}

Figure 2. Real D1 trace, 437 g. Dashed lines mark motion boundaries; the flat tail is excluded.

### Correlation and dimension

PCA was fit only to the six-series mixed training subset after standardizing its 36 features. The first four components explain 95.3% of variance; Kaiser retains 4 and Broken Stick retains 3. This describes redundancy, not predictive sufficiency. A train-only eight-component Ridge model was weaker than the 36-feature RBF SVR in the mixed test (30.88 versus 5.09 g cycle MAE). The A2/A3/A5 Ridge baseline scored 21.55 g. Correlated features can destabilize OLS coefficients and alter distance-based models; Ridge and PLS are explicit checks.

## 3. Experiment 1: published scenarios with known masses

All models use the same test cycle IDs within each scenario. Tabular model selection uses only training rows; inner splits group by dataset for known masses and nominal level for unseen masses. Scalers are fitted inside training folds, and target errors are scored in grams. SVR uses one consistent target scale during tuning and final training. All random seeds are 42. The MLP uses the study’s 512–512 architecture. Our motion segmentation and implementation differ from the source study, so this is a methodological reproduction rather than an exact numerical duplicate.

| Model | R1 D4 | R2 D8 | Mixed D4+D8 | R1 → R2 | R2 → R1 |
| --- | --- | --- | --- | --- | --- |
| BART | 84.52 | 80.31 | 76.90 | 286.01 | 217.94 |
| GPR | 9.64 | 13.65 | 6.10 | 579.94 | 578.50 |
| LSTM | 33.27 | 20.03 | 32.85 | 1050.25 | 506.93 |
| LightGBM | 3.14 | 0.05 | 4.28 | 297.67 | 219.01 |
| LinearSVR | 5.68 | 4.88 | 6.61 | 506.68 | 1423.08 |
| MLP | 6.60 | 10.15 | 6.89 | 201.08 | 2668.56 |
| Median | 5.38 | 4.48 | 6.91 | 194.83 | 465.63 |
| OLS | 5.12 | 5.00 | 7.48 | 528.40 | 1886.51 |
| PLS | 8.72 | 16.27 | 13.29 | 94.52 | 469.81 |
| PolynomialRidge | 14.18 | 8.76 | 9.47 | 1005.43 | 2631.77 |
| RBFSVR | 5.20 | 5.72 | 5.09 | 579.09 | 578.50 |
| RandomForest | 3.64 | 3.14 | 3.46 | 133.02 | 184.15 |
| Ridge | 5.77 | 5.71 | 7.90 | 381.70 | 1580.90 |

Table 1. Test cycle MAE in grams. The source paper reports MLP MAE of 13.37 g (R1 D4), 2.60 g (R2 D8), 5.37 g (mixed) and 80.54 g (R1→R2). Our MLP gives 6.89 g in the mixed test. The paper selected its MLP architecture using D4 and D8, which limits a strictly independent test interpretation; our model selection stays inside the training portion. Different motion windows and model libraries also limit exact replication.

Cross-robot transfer is much worse in either direction. A high overall R² can coexist with a large bias across the 434–2609 g range, so MAE and bias are central. The table shows some linear models fail sharply under unit shift. This is evidence against deploying a model on another physical robot without calibration data.

### Combining five cycle predictions

| Model | Cycle MAE (g) | Five-cycle mean MAE (g) |
| --- | --- | --- |
| RandomForest | 3.46 | 2.98 |
| LightGBM | 4.28 | 3.94 |
| RBFSVR | 5.09 | 4.19 |
| GPR | 6.10 | 4.40 |
| MLP | 6.89 | 5.62 |
| LinearSVR | 6.61 | 5.77 |
| Median | 6.91 | 6.08 |
| OLS | 7.48 | 6.58 |
| Ridge | 7.90 | 7.14 |
| PolynomialRidge | 9.47 | 7.93 |
| PLS | 13.29 | 11.63 |
| LSTM | 32.85 | 32.78 |
| BART | 76.90 | 53.69 |

Table 2. Mixed-source errors on 160 cycles versus the mean of five predictions for each of 32 test recordings. Five cycles improve precision but are not five independent physical experiments.

![Predicted versus actual mass](verified/predicted_vs_actual.png){width=55%}

![Residuals versus mass](verified/residuals_vs_mass.png){width=68%}

## 4. Experiment 2: masses absent from training

For each robot, nominal levels are ranked 1–16 and divided into four interleaved blocks: {1,5,9,13}, {2,6,10,14}, {3,7,11,15}, {4,8,12,16}. Each block is held out once. When both robots are pooled, the same nominal level is removed from both. No recording is split between train and test. Inner validation groups by nominal level, so tuning never sees the outer held-out masses. The values below are means of four equal-sized fold MAEs.

| Model | R1 | R2 | Mixed |
| --- | --- | --- | --- |
| BART | 138.88 | 117.46 | 84.75 |
| GPR | 75.33 | 179.54 | 54.62 |
| LSTM | 56.36 | 40.84 | 38.66 |
| LightGBM | 112.13 | 131.74 | 90.30 |
| LinearSVR | 19.77 | 13.47 | 11.70 |
| MLP | 22.06 | 32.35 | 14.72 |
| Median | 13.01 | 9.77 | 12.07 |
| OLS | 17.56 | 16.92 | 12.68 |
| PLS | 17.41 | 32.20 | 19.04 |
| PolynomialRidge | 34.77 | 30.02 | 19.58 |
| RBFSVR | 26.00 | 72.85 | 15.40 |
| RandomForest | 67.14 | 57.63 | 74.12 |
| Ridge | 17.71 | 12.16 | 12.78 |
| GPR optimized | 15.40 | 12.73 | 11.69 |

Table 3. Cycle MAE in grams on unseen masses. Optimized GPR uses a train-only marginal-likelihood fit of an RBF plus noise kernel; its values are reported separately from the fixed-kernel CV model.

![Known and unseen mass accuracy](verified/known_vs_unseen.png){width=68%}

The main result is a ranking reversal. Random Forest is strongest on repeated known mass levels (3.46 g cycle MAE in mixed source), but rises to 74.12 g when masses are absent. Median regression, Linear SVR and optimized GPR reach about 12 g in the mixed unseen task. A tree ensemble predicts from observed target regions and cannot extend naturally beyond the training mass range. These results, especially the R2 folds, support that explanation rather than an assumption about algorithms.

### Interpolation versus extrapolation

Interpolation covers held-out levels inside the training range; extrapolation covers the lowest and highest level when absent.

| Model | Extrapolation | Interpolation |
| --- | --- | --- |
| GPR optimized | 24.46 | 9.86 |
| LinearSVR | 20.64 | 10.42 |
| Median | 27.02 | 9.93 |
| RBFSVR | 34.96 | 12.60 |
| RandomForest | 145.62 | 63.90 |

Table 4. Mixed-source cycle MAE in grams. There are 560 interpolation cycles and 80 extrapolation cycles across the four folds. Even optimized GPR deteriorates at the range edges; its RBF prior eventually reverts away from training data. Linear and median models retain more stable extrapolation.

### Unseen mass and series together

The supplementary check holds out one mass block and one local series at the same time. It uses the intersection as test and excludes both groups from train. Its four-fold mean cycle MAEs are Median 14.7 g, LinearSVR 14.7 g. Full crossed results are in `verified/cycle_metrics.csv` under `unseen_mass_series`. This is a harder robustness check with fewer training traces.

## 5. Additional models and sensitivity

PLS uses supervised latent components and was tested with 2, 4 and 8 components. Polynomial Ridge uses second-degree interactions with regularization. Neither beat the strongest simple models in the main mixed scenario. The full-record comparison is in `verified/supplementary_metrics.csv`; its 128-row training task is distinct from 640 cycle rows. For example, fixed-parameter RBF SVR scored 6.80 g on full-record features versus 5.09 g on cycles in mixed source. These are different estimands, not an increase in independent experiments.

The fixed-kernel GPR scored 6.10 g on known masses and 54.62 g on unseen mixed masses. Optimizing kernel amplitude, length scale and noise **only on training data** improved the latter to 11.69 g. Its 95% Gaussian intervals covered 87.5% of mixed test cycles, below the nominal 95%; their mean width was 24.3 g. These are conditional model intervals, not guaranteed calibrated intervals.

### Models adapted from the accompanying implementation

LightGBM uses training-only group cross-validation. BART retains 50 trees, two chains and 500 tuning plus 500 posterior draws per chain; its intervals include observation noise for a new mass estimate. LSTM retains two 64-unit recurrent layers and 60 epochs on evenly sampled points from each complete 909-sample motion, trained on Apple MPS. All three are evaluated on the same held-out recordings and mass blocks as the other models.

| Model | Known mass MAE (g) | Unseen mass MAE (g) |
| --- | --- | --- |
| LightGBM | 4.28 | 90.30 |
| BART | 76.90 | 84.75 |
| LSTM | 32.85 | 38.66 |

Table 5. Cycle MAE in the mixed-source known-mass test and mean of four unseen-mass folds. Sequence and Bayesian fits use the same outer splits but their original fixed training settings.

LightGBM is competitive on known levels, but its unseen-level error remains much higher than that of the smooth linear and Gaussian models. LSTM performs less accurately on unseen levels and transfers poorly between physical robots. BART is less accurate in both pooled tests. These rankings describe these fixed training settings and two measured units.

![Additional model comparison](verified/extended_comparison.png){width=65%}

### Information in each motor

The six statistics for each motor were fitted separately, then compared with all 36 features under the identical outer test splits. Random Forest and Linear SVR represent nonlinear and approximately linear responses. Every fit and tuning step uses training data only.

| Model | Motor features | Known mass MAE (g) | Unseen mass MAE (g) |
| --- | --- | --- | --- |
| LinearSVR | A1 | 426.81 | 468.00 |
| LinearSVR | A2 | 15.77 | 17.59 |
| LinearSVR | A3 | 22.25 | 25.35 |
| LinearSVR | A4 | 274.21 | 297.53 |
| LinearSVR | A5 | 34.56 | 33.98 |
| LinearSVR | A6 | 388.04 | 470.39 |
| LinearSVR | All six | 6.61 | 11.70 |
| RandomForest | A1 | 210.58 | 406.71 |
| RandomForest | A2 | 26.17 | 104.21 |
| RandomForest | A3 | 3.86 | 120.66 |
| RandomForest | A4 | 113.38 | 313.82 |
| RandomForest | A5 | 3.10 | 85.50 |
| RandomForest | A6 | 160.97 | 354.22 |
| RandomForest | All six | 3.46 | 74.12 |

Table 6. Cycle MAE on known masses and mean cycle MAE over four unseen-mass folds. Recording-level paired Wilcoxon tests against all six motors, with Holm correction across the six comparisons per model, are saved in `verified/axis_tests.csv`. These are predictive ablations, not causal estimates of motor contribution.

For Random Forest on known masses, A3 and A5 individually are close to all six, with Holm-adjusted p values 0.531 and 0.968. On unseen masses, all six are better than any single motor for both model types. Linear SVR shows a significant known-mass loss for every single motor after correction. Motor information is therefore task and model dependent.

![Single motor versus all six](verified/axis_comparison.png){width=78%}

## 6. Statistical comparison

The mixed test has 160 cycles in 32 recordings, with 16 recordings per robot. Prediction files retain dataset, robot, series, recording, nominal level and cycle. Models are aligned by exact recording ID before comparison. A stratified cluster bootstrap resamples recordings within each robot, giving Random Forest a recording MAE of 2.98 g and a 95% interval [1.17, 5.75] g. The global Friedman test on 32 recording errors for 13 models gives p = 5.25e-31. Paired Wilcoxon tests use 32 recording errors and Holm adjustment over all 78 pairs. Random Forest versus RBF SVR has adjusted p = 1.000; this dataset does not establish a significant difference for that pair after correction.

These intervals describe repeat recordings on these two robots; they cannot quantify variability across a wider robot population. Nominal levels repeat across robots with slightly different gram values, so the mass block, not exact gram equality, is the exclusion unit.

## 7. Defense conclusions and limitations

1. Current signals estimate payload precisely when the relevant masses and robot units are represented in training. In the mixed D4+D8 test, Random Forest yields 2.98 g recording MAE.
2. Continuous generalization is a different task. On unknown mixed masses, optimized GPR and Linear SVR are near 11.7 g cycle MAE; Random Forest reaches 74.1 g.
3. Extrapolation beyond the training range remains harder than interpolation. Collect calibration masses near the planned operating limits.
4. Direct transfer between physical robots is unreliable. At least some calibration data from each unit are needed.
5. The experiment has only two robots, one commanded A2 trajectory and 16 nominal levels. Results do not establish accuracy for other robot units, trajectories or payload geometries.

## Reproducibility and files

Install Python 3.12 and run `uv sync --extra extended`. Execute the scripts in order: `scripts/prepare_original_data.py`, `scripts/run_verified_study.py`, `scripts/run_gpr_optimized.py`, `scripts/run_supplementary.py`, `scripts/run_extended_models.py --models LightGBM BART LSTM --device mps`, `scripts/run_axis_ablation.py`, `scripts/verify_outputs.py`, `scripts/build_report.py`, and `scripts/build_presentation.py`. Prefix each Python command with `uv run --extra extended python`; for the fitting scripts also set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. On machines without Apple MPS use `--device cpu`. The first script downloads the original archive from Zenodo when absent and verifies its MD5.

### Sources

- Bátrla, A. et al. (2026), [Sensorless Payload Estimation in an Industrial Robot Using Internal Motor-Current Signals](https://doi.org/10.3390/s26154867), Sensors 26(15), 4867.
- Bátrla, A. et al. (2026), [Motor-Current Dataset for Cycle-Level Payload Estimation on Two KUKA KR3 Robots](https://zenodo.org/records/21456277), Zenodo, CC BY 4.0.
