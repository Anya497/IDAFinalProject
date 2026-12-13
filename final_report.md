# Sensorless estimation of a KUKA KR3 R540 payload

Final project report · 13 December 2026

## Question and data

We estimate payload mass in grams from the currents of six motors during a repeated A2 movement. The two questions are whether a model recognizes mass levels present in training and whether it interpolates to masses absent from training. The official raw archive contains 128 recordings (two physical robots × 16 nominal masses × four series), 685,400 current samples, and five movements per recording. Raw archive MD5: `efe9394bf2579f380832eed6d501c614`. The supplied consolidated table has 640 cycle rows, metadata, and 36 current features.

### Preliminary data analysis

The original trace contains five distinct current excursions followed by a long idle tail. Across all recordings, A2 mean current changes approximately monotonically with payload, while A5 energy also rises with mass. At the same mass, R1 and R2 form visibly offset current bands. There are no missing current values or repeated `(recording, cycle)` identifiers. We retain physical current spikes and exclude only the idle tail. **Interpretation:** mass is measurable, but robot-specific calibration and whole-recording validation are necessary. The notebook shows the raw trace, marked cycle boundaries, load–feature plots, correlation heatmap, robot distributions, and PCA scree plot.

In our extension, each recording is segmented around five negative A2 current troughs. Every trace has exactly five detected troughs, spaced 908–910 samples apart. The selected complete window has 909 samples; idle current at the tail is excluded. No trace used a fallback. For each motor A1–A6 and each cycle we compute mean, minimum, maximum, median, population standard deviation, and energy $E_j=N^{-1}\sum_{t=1}^N I_{jt}^2$. This gives 640 cycle rows from 128 recordings. The five rows from one recording remain correlated.

## Analysis design

Known-mass tests hold out D4 for R1, D8 for R2, both for the mixed test, or all recordings from one robot for transfer. Unseen-mass tests hold out one of four interleaved blocks of nominal mass levels at a time; each block is removed from both robots in the pooled test. The additional crossed test also excludes one local series. All models see identical outer test IDs. All five cycles of a recording stay together. Preprocessing and model selection use training rows only; inner validation is grouped by dataset for known masses and nominal level for unseen masses. This prevents a test recording or held-out mass from entering tuning.

We report $\mathrm{MAE}=n^{-1}\sum_i|y_i-\hat y_i|$ and $\mathrm{RMSE}=\sqrt{n^{-1}\sum_i(y_i-\hat y_i)^2}$ in grams, with $R^2=1-\sum_i(y_i-\hat y_i)^2/\sum_i(y_i-\bar y)^2$. MAE is central because errors of tens or hundreds of grams matter even when the target range makes $R^2$ look high. For a final recording estimate we average its five cycle predictions, then calculate error across recordings.

## Original article: experiment and findings

[Bátrla et al. (2026)](https://www.mdpi.com/1424-8220/26/15/4867) recorded currents from the same two KUKA KR3 R540 units during five repeated A2 movements. They treated the complete measurement trace, containing all five movements, as one observation and extracted six statistics per motor (mean, min, max, median, standard deviation, energy) from that trace. Thus their feature table has one row per recording, rather than five cycle rows. They standardized using training data and used a 512–512 MLP trained for 150 epochs as the main regressor. Their preliminary benchmark also compared SVM, Random Forest, and LSTM, and they selected the 512–512 architecture from 64 candidates; the paper then reported the following main MLP test scenarios. It additionally used feature permutation to interpret the fitted model.

| Paper training → test | Published MLP test MAE (g) | What it tests |
|---|---:|---|
| D1–D3 → D4 | 13.37 | Later series, same R1 unit |
| D5–D7 → D8 | 2.60 | Later series, same R2 unit |
| D1–D3 + D5–D7 → D4 + D8 | 5.37 | Training on both units |
| D1–D4 → D5–D8 | 80.54 | Direct transfer to a second unit |

**Paper finding.** Current statistics can predict a represented payload on the tested unit, but direct transfer between nominally identical units worsens substantially. Exposure to both units in training reduces this gap. The paper did **not** hold out whole nominal mass levels to test arbitrary unseen masses.

**What we repeat.** We use the original raw recordings, the same six feature definitions, a 512–512 MLP for 150 epochs, and those four dataset combinations. We also evaluate SVM/SVR, Random Forest, and LSTM. We reuse the selected 512–512 architecture instead of repeating the 64-candidate search on the reported test series. **What differs:** the paper computes one feature vector per complete recording, while we compute five, one for each selected movement. Model libraries and some tuning choices also differ, and we keep all selection inside training data. Therefore our results address the *same experimental questions* but are not an exact numerical replication. The article's preliminary four-model benchmark is a separate comparison and must not be conflated with its four-scenario MLP table.

A separate check with our MLP on 128 full-record feature rows gives MAE 14.54 g (R1), 13.61 g (R2), 7.54 g (mixed), and 290.71 g (R1→R2). This uses the article's observation unit but still differs in implementation and preprocessing; it does not reproduce the published errors exactly. Scikit-learn also reports that its optimizer has not converged after the fixed 150 iterations.

## Our benchmark and extensions

### Models: what they calculate and why they are here

**Linear reference.** OLS estimates $\hat y=\beta_0+x^T\beta$ by minimizing squared residuals. It answers whether a straight-line relation is already enough, but correlated current features can make its coefficients unstable. Ridge adds $\lambda\|\beta\|_2^2$ to the OLS objective to shrink unstable coefficients.

**Dimension and smooth relations.** PCA finds orthogonal directions with high input variance without looking at mass; it is a diagnostic rather than a prediction model. Linear SVR fits a regularized linear relation while ignoring errors inside an $\epsilon$ tube, which lets its prediction vary smoothly between measured mass levels. RBF SVR replaces a straight line with kernel similarity $K(x,z)=\exp(-\gamma\|x-z\|^2)$ after scaling. GPR puts a Gaussian-process prior $f\sim\mathcal{GP}(0,K)$ over smooth functions and returns both a predictive mean and conditional variance. These methods test whether a smooth relation generalizes beyond the 16 trained levels.

**Tree ensembles.** A Random Forest averages many regression trees trained on bootstrap samples with random feature choices. Averaging reduces variance, but a leaf prediction stays in learned target regions. LightGBM instead adds trees sequentially, $F_{t+1}(x)=F_t(x)+\eta h_t(x)$, to reduce residual loss. BART represents $y=\sum_{m=1}^{50}T_m(x)+\epsilon$ with a posterior over tree functions and noise; its intervals include new-observation noise. The three tree approaches test different ways of learning nonlinear interactions.

**Neural models.** The MLP applies two learned 512-unit transformations to the 36 cycle statistics. The LSTM uses the ordered six-current signal itself: gates update a hidden state, including $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$. Its two 64-unit layers read 512 points spanning each 909-sample movement. These models test whether additional learned nonlinear structure or time order helps beyond engineered statistics.

All feature scales and LSTM target normalization are fitted within each training split. LSTM uses 60 epochs and Apple MPS; BART uses two chains of 500 tuning and 500 posterior draws each. Models with fixed training settings were not retuned on outer test errors.

### Redundancy in the 36 features

After standardizing only the mixed-source training subset, the first four PCA components explain 95.3% of feature variance. Kaiser retains four components (eigenvalues above one); Broken Stick retains three (variance above a random-break baseline). The standardized design matrix has condition number about 1,581, indicating strong multicollinearity. PCA measures variance, not mass information: a train-only eight-component Ridge model scored 30.88 g versus 5.09 g for the full-feature RBF SVR in the known-mass mixed test. We therefore retain all 36 features for the main comparisons and use motor ablation as a predictive feature check.

### Experiment 1: levels represented in training

| Model | R1 D4 | R2 D8 | Mixed D4+D8 | R1→R2 | R2→R1 |
| --- | --- | --- | --- | --- | --- |
| OLS | 5.12 | 5.00 | 7.48 | 528.40 | 1886.51 |
| Ridge | 5.77 | 5.71 | 7.90 | 381.70 | 1580.90 |
| LinearSVR | 5.68 | 4.88 | 6.61 | 506.68 | 1423.08 |
| RBFSVR | 5.20 | 5.72 | 5.09 | 579.09 | 578.50 |
| GPR | 9.64 | 13.65 | 6.10 | 579.94 | 578.50 |
| RandomForest | 3.64 | 3.14 | 3.46 | 133.02 | 184.15 |
| LightGBM | 3.14 | 0.05 | 4.28 | 297.67 | 219.01 |
| BART | 84.52 | 80.31 | 76.90 | 286.01 | 217.94 |
| MLP | 6.60 | 10.15 | 6.89 | 201.08 | 2668.56 |
| LSTM | 33.27 | 20.03 | 32.85 | 1050.25 | 506.93 |

Table 1. Our cycle MAE in grams on article-style dataset splits and the reverse transfer. LightGBM reaches 4.28 g in the mixed test; Random Forest reaches 3.46 g. Every direct cross-robot transfer is much worse. The two units need calibration separately.

### Experiment 2: nominal levels absent from training

| Model | R1 | R2 | Mixed | Mass + series |
| --- | --- | --- | --- | --- |
| OLS | 17.56 | 16.92 | 12.68 | 16.44 |
| Ridge | 17.71 | 12.16 | 12.78 | 14.84 |
| LinearSVR | 19.77 | 13.47 | 11.70 | 14.72 |
| RBFSVR | 26.00 | 72.85 | 15.40 | 19.35 |
| GPR | 75.33 | 179.54 | 54.62 | 69.32 |
| RandomForest | 67.14 | 57.63 | 74.12 | 62.81 |
| LightGBM | 112.13 | 131.74 | 90.30 | 117.42 |
| BART | 138.88 | 117.46 | 84.75 | 106.40 |
| MLP | 22.06 | 32.35 | 14.72 | 18.90 |
| LSTM | 56.36 | 40.84 | 38.66 | 43.58 |

Table 2. Mean cycle MAE in grams over four equal-sized mass folds. The last column also excludes one measurement series. A separately optimized GPR scores 11.69 g in the mixed test. The fixed-kernel GPR above is a distinct training setting. The best continuous estimates are optimized GPR and Linear SVR at about 11.7 g. Random Forest rises from 3.46 g on known masses to 74.12 g on unseen masses; LightGBM reaches 90.30 g. Tree leaf predictions are limited to learned target regions, making range-edge extrapolation difficult.

For mixed-source unseen masses, Random Forest interpolation and extrapolation MAE are 63.9 and 145.6 g. The corresponding Linear SVR errors are 10.4 and 20.6 g. Edge errors should be checked separately from interpolation.

### Information in individual motors

Each of the six features from one motor is fitted alone and compared with all 36, using the same splits and training-only tuning. Two model types help distinguish a property of the signal from a property of one algorithm.

| Model | Motor set | Known mixed | Unseen mixed |
| --- | --- | --- | --- |
| RandomForest | A1 | 210.58 | 406.71 |
| RandomForest | A2 | 26.17 | 104.21 |
| RandomForest | A3 | 3.86 | 120.66 |
| RandomForest | A4 | 113.38 | 313.82 |
| RandomForest | A5 | 3.10 | 85.50 |
| RandomForest | A6 | 160.97 | 354.22 |
| RandomForest | All six | 3.46 | 74.12 |
| LinearSVR | A1 | 426.81 | 468.00 |
| LinearSVR | A2 | 15.77 | 17.59 |
| LinearSVR | A3 | 22.25 | 25.35 |
| LinearSVR | A4 | 274.21 | 297.53 |
| LinearSVR | A5 | 34.56 | 33.98 |
| LinearSVR | A6 | 388.04 | 470.39 |
| LinearSVR | All six | 6.61 | 11.70 |

Table 3. Cycle MAE in grams. For known masses, A3 and A5 alone are close to all six with Random Forest (Holm-adjusted paired p = 0.531 and 0.968 on 32 recording estimates). On unseen masses, all six beat every single motor for both Random Forest and Linear SVR. A2 is the strongest single motor for Linear SVR, but all six still improve it. This motor-level ablation is distinct from the paper’s feature-wise permutation importance. It is predictive, not a causal attribution of torque.

## Uncertainty and statistical comparison

Cycle errors within a recording are correlated. The mixed test has 160 cycles but only 32 independent recordings (16 per robot). We align predictions by recording ID and compare the errors after averaging five cycle estimates. A robot-stratified cluster bootstrap resamples entire recordings: Random Forest recording MAE is 2.98 g, 95% interval [1.17, 5.75] g. A Friedman rank test across 10 models gives $p=1.79e-27$. Pairwise Wilcoxon signed-rank tests use the same 32 recording errors; Holm adjustment controls the family of 45 comparisons. Random Forest versus RBF SVR gives adjusted $p=0.772$, so this pair is not separated by this sample. These calculations are about recordings on these two robots; they cannot measure variation across a wider robot population.

BART 95% posterior predictive intervals cover 91.9% of known-mass mixed test cycles, with mean width 357.7 g. They include observation noise rather than only uncertainty in latent mean. Optimized GPR mixed known-mass interval coverage is 87.5%; neither interval family should be assumed calibrated in other conditions.

The two-chain BART run reported convergence warnings (some $\hat R>1.01$ and low effective sample size). Its interval coverage is exploratory until longer runs with convergence diagnostics confirm it.

## Final comparison: article and our study

The paper value below is a published reference based on one feature vector and one prediction per complete recording. All “Our” rows use five cycle vectors per recording and common outer splits. “Unseen mixed” removes nominal mass levels from both units; the article did not report this experiment. MAE values are in grams, but the paper's recording-level error and our cycle-level errors are not directly comparable.

| Model | Known mixed D4+D8 | Unseen mixed masses | R1 → R2 |
|---|---:|---:|---:|
| **Paper MLP** | **5.37** | — | **80.54** |
| Our MLP | 6.89 | 14.72 | 201.08 |
| Our Random Forest | **3.46** | 74.12 | 133.02 |
| Our LightGBM | 4.28 | 90.30 | 297.67 |
| Our Linear SVR | 6.61 | **11.70** | 506.68 |
| Our optimized GPR | 5.99 | **11.69** | — |
| Our BART | 76.90 | 84.75 | 286.01 |
| Our LSTM | 32.85 | 38.66 | 1050.25 |

Within our pipeline, Random Forest and LightGBM improve known-mass MAE over our MLP, but both are much worse on unseen levels. Linear SVR and optimized GPR lead on unseen masses. BART and LSTM are worse than the simpler leaders with the tested settings. Our MLP has a 6.89 g cycle MAE, while the paper reports 5.37 g per complete recording; these different units of evaluation do not establish which method is more accurate. The held-out-mass question is our main new contribution.

## Conclusions and limits

1. With both robot units and mass levels represented in training, the best cycle MAE is 3.46 g (Random Forest); averaging five cycles gives 2.98 g recording MAE.
2. For unseen masses, optimized GPR and Linear SVR reach about 11.7 g mixed-source MAE. Extrapolation beyond the training range is harder.
3. Direct transfer between physical robots fails at useful precision; collect calibration recordings from each unit.
4. A3 and A5 contain strong known-mass information, but all six motors improve generalization to unseen levels.
5. Only two robot units, one motion trajectory, and 16 nominal levels were observed. Other robots, trajectories, and payload geometries require separate validation.

## Reproduce

Run `scripts/run_final_study.py` with `PYTHONPATH=src` for the corrected study. Its `paper` mode builds 128 full-record feature rows and checks the article's four MLP questions; `study` runs the ten-model cycle comparison, `ablation` tests each motor, and `optimized-gpr` checks the separate GPR setting. Add `--output-dir` to save generated tables outside the submitted files. The original Anya scripts remain available in `scripts/` and `src/`. Open `IDA_Final_Project.ipynb` beside `KUKA_payload_dataset.zip` and `features_verified.csv` for the guided plots and explanations. The code uses Python 3.12 with NumPy, pandas, SciPy, scikit-learn, matplotlib, LightGBM, PyMC, pymc-bart, and PyTorch. The original measurements are in the archive; `features_verified.csv` is the consolidated 640-cycle analysis table. The report and presentation contain the measured results from the full runs.

**Sources:** Bátrla et al. (2026), *Sensorless Payload Estimation in an Industrial Robot Using Internal Motor-Current Signals*, Sensors 26(15), 4867; original data: Zenodo record 21456277.
