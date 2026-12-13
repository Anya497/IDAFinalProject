# Estimating a robot payload from motor currents

Final project report · 13 December 2026

## Research question and observations

Can the currents already measured by an industrial robot estimate the mass in its gripper? We first reconstruct the published experiment of [Bátrla et al. (2026)](https://www.mdpi.com/1424-8220/26/15/4867), then test additional methods and a harder question: prediction at masses completely absent from training.

The supplied archive contains 128 measurements: two physical KUKA KR3 R540 robots (R1 and R2), four recording series per robot, and 16 nominal mass levels per series. It contains 685,400 current samples, with no missing current values. Each measurement records six motor currents while A2 moves back and forth five times. Automatic peak detection finds five regularly spaced A2 excursions in every recording. **The main analysis treats the entire five-movement recording as one observation**, as the article's feature-extraction description does. It does not divide a measurement into five training rows.

Preliminary plots in the presentation show the full current trace, one mean-current point per recording, the robot-specific current bands at matched masses, feature correlations, and PCA. Four principal components account for 95% of standardized input variance; the condition number is approximately 2,086. These figures suggest a measurable mass trend and strong redundancy, while the separation between R1 and R2 warns that direct robot transfer may fail. PCA is diagnostic; no component selection is applied to the main models.

## Part I — reconstructing the published study

For each **complete recording**, we compute the article's six statistics on each motor: mean, minimum, maximum, median, population standard deviation and mean squared current (energy). This produces 36 features and 128 rows. Scaling is learned on the training recordings only. The article compared MLP, SVM, Random Forest and LSTM, selected a 512–512 MLP from 64 architectures, and reported its final four dataset splits. The published preliminary benchmark (its Table 3) gave MAE 11.13 g for MLP, 11.51 g for SVM, 28.47 g for Random Forest and 35.13 g for LSTM. It also examined feature importance by permutation; the paper identifies A5, A3 and A2 as informative in aggregate.

We reconstruct the selected network as 36 → 512 → 512 → 1 with ReLU, Adam (learning rate 0.001), mean squared error and 150 epochs. We keep the paper's four final dataset splits exactly. Batch size, weight initialization and some implementation details are not fully specified in the article, so this is a reconstruction of its procedure, not a byte-for-byte reproduction of its fitted weights. We **do not** repeat the 64-architecture search on D4 and D8: selecting architecture from the final test datasets would use test information. The fixed 512–512 architecture is established by the publication before our analysis.

| Train → test | Article MLP MAE | Our reconstructed MLP MAE | Our ±15 g accuracy |
|---|---:|---:|---:|
| D1–D3 → D4 (R1) | 13.37 g | 12.17 g | 75.00% |
| D5–D7 → D8 (R2) | 2.60 g | 6.51 g | 93.75% |
| D1–D3 + D5–D7 → D4 + D8 | 5.37 g | 6.94 g | 93.75% |
| D1–D4 → D5–D8 (R1 → R2) | 80.54 g | 100.06 g | 12.50% |

The reconstruction supports the **pattern** of the article: both-robot training gives low error on later series, while direct transfer between physical robots degrades sharply. It does not reproduce every published number. The largest difference among the same-robot cases is R2 (6.51 vs 2.60 g). We therefore show published and rerun values separately throughout. The paper did not test masses absent from training.

## Part II — additional methods on the same observations

We keep the same 128 complete recordings and 36 features. For the article-style known-mass comparison, the test sets are D4, D8, their union, or all measurements of the other robot. We also evaluate the reverse transfer. For the new unseen-mass experiment, four folds each exclude four nominal mass levels from **both robots**; every recording is tested once. Grouped inner validation uses training datasets or mass levels only. All preprocessing, feature scaling and parameter choices stay inside the training portion of each outer split. BART and LSTM use fixed training settings. No model sees the held-out recording or held-out mass level while fitting.

We compare models using mean absolute error, $\mathrm{MAE}=n^{-1}\sum_i|y_i-\hat y_i|$ in grams. We also calculate RMSE, MSE and the fraction within ±15 g in the code. For mass interpolation, the best method need not be the best classifier of already represented mass levels.

### Methods, in increasing complexity

- **OLS** fits $\hat y=\beta_0+x^\top\beta$ by minimizing squared error. It establishes how much the current statistics explain with a straight line. **Ridge** adds $\lambda\|\beta\|_2^2$ to stabilize coefficients when the 36 inputs are correlated.
- **Linear SVR** fits a regularized linear function with an $\epsilon$-insensitive loss. **RBF SVR** instead compares examples with $K(x,z)=\exp(-\gamma\|x-z\|^2)$, allowing a smooth nonlinear relation. **Gaussian-process regression (GPR)** uses a kernel prior over functions to produce a predictive mean and variance.
- **Random Forest** averages bootstrap-trained regression trees. **LightGBM** adds trees sequentially to reduce residual loss. **BART** models mass as a Bayesian sum of 50 trees plus noise, $y=\sum_m T_m(x)+\epsilon$.
- **MLP** learns two 512-unit nonlinear transforms of the 36 features. **LSTM** reads 512 ordered points sampled from the complete six-current trace; gates update its memory state, for example $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$. The extension's MLP uses the existing scikit-learn implementation; Part I's article reconstruction uses PyTorch, so their weights and errors should not be treated as identical runs.

### Results

The table below gives **our** MAE in grams from complete recordings. “Known mixed” tests D4+D8 after training on both robots. “Unseen masses” averages four equal 32-recording folds. The article's published MLP is kept outside this ranking because its software and fitted model are different.

| Method | Known mixed | Unseen masses | R1 → R2 |
|---|---:|---:|---:|
| OLS | 7.04 | **12.68** | 266.06 |
| Ridge | 8.30 | 15.37 | 187.27 |
| Linear SVR | 9.51 | 12.97 | **61.88** |
| RBF SVR | **6.70** | 18.05 | 579.71 |
| GPR | 9.11 | 63.78 | 579.94 |
| Random Forest | 15.35 | 71.16 | 125.39 |
| LightGBM | 6.71 | 106.08 | 299.11 |
| BART | 62.25 | 95.26 | 384.02 |
| MLP | 7.54 | 18.84 | 290.71 |
| LSTM | 21.83 | 46.23 | 969.80 |

On the familiar mass levels, RBF SVR (6.70 g) and LightGBM (6.71 g) are virtually tied in average error; OLS (7.04 g) and MLP (7.54 g) are close. On masses removed from training, **OLS (12.68 g) and Linear SVR (12.97 g)** lead. The flexible tree methods worsen substantially; Random Forest rises to 71.16 g and LightGBM to 106.08 g. A tree leaf predicts from masses represented during training and has particular difficulty beyond their range. In the 16 truly outside-range recordings, OLS has 22.21 g MAE, Linear SVR 20.93 g and Random Forest 153.19 g; the other 112 test recordings interpolate within each training range.

The direct R1 → R2 transfer remains substantially worse than mixed-robot training for every method. Linear SVR has the smallest transfer MAE here (61.88 g), but this still fails the ±15 g precision goal for many observations. Reverse transfer is also poor and often worse, so one robot's calibration should not be assumed valid on another.

### What each motor contributes

To check the article's sensor-importance claim predictively, we fit Random Forest and Linear SVR with six features from one motor at a time, then all 36 features, on the same outer splits. This is a new ablation experiment, distinct from the paper's permutation importance and not a causal statement about torque.

| Input | RF known mixed | RF unseen masses | Linear SVR known mixed | Linear SVR unseen masses |
|---|---:|---:|---:|---:|
| A1 | 227.09 | 373.74 | 403.77 | 446.53 |
| A2 | 53.21 | 111.42 | 18.71 | 29.75 |
| A3 | 30.07 | 167.90 | 30.65 | 32.91 |
| A4 | 158.68 | 378.78 | 308.42 | 339.03 |
| A5 | **11.81** | **51.91** | 32.82 | 36.10 |
| A6 | 241.15 | 331.32 | 498.23 | 511.82 |
| All six | 15.35 | 71.16 | **9.51** | **12.97** |

A5 is the strongest single motor for Random Forest and even beats that model's all-six result on these splits. For Linear SVR, A2 is the strongest single motor, but all six improve its accuracy. Information is distributed across axes; the best subset depends on the fitted method and the test question.

### Statistical check and limitations

The known-mass mixed test has 32 independent recordings (16 per robot). A robot-stratified 2,000-resample bootstrap gives RBF SVR MAE 6.70 g with a 95% interval [4.93, 8.61] g; LightGBM 6.71 g with [0.82, 15.21] g. The wide LightGBM interval reflects its uneven errors. A paired Friedman test across the ten methods gives $p=1.53\times10^{-16}$. Pairwise Wilcoxon tests are Holm-adjusted across 45 comparisons. The RBF SVR versus MLP difference is **not** established by these 32 recordings (adjusted $p=1$); a numerical rank is not proof of superiority. These tests are over the recordings of only two robots, not a population of robot units.

BART's two-chain run produced convergence warnings, so its predictive intervals and rank are exploratory. Only one repeated motion trajectory, two physical robots and a limited payload range were measured. New robots, motion programs, payload geometry or temperature conditions require separate validation. The paper's architectural selection used D4 and D8 for comparison, so its published final test errors should be interpreted with that selection procedure in mind.

## Four-fold comparisons used in the defense slides

The presentation adds two matched tests on **R1 complete recordings**. In Experiment 1, each of D1–D4 is held out in turn (48 train, 16 test); all mass levels remain in training. In Experiment 2, four entire nominal mass levels are held out per fold (48 train, 16 test). The same four folds are used for Ridge, Random Forest, RBF SVR and the fixed 512–512 MLP. SVR is additionally trained on one robot and tested on the other with matched series or mass folds. The figures show the mean and standard deviation of each metric across four folds, rather than a standard error or a confidence interval. Tuning and scaling use training groups only.

| R1 model | Unseen series MAE, g | Unseen masses MAE, g |
|---|---:|---:|
| Ridge | **14.66 ± 7.50** | **17.86 ± 4.74** |
| MLP 512–512 | 24.40 ± 24.10 | 27.94 ± 7.66 |
| Random Forest | 26.87 ± 15.94 | 73.63 ± 30.26 |
| RBF SVR | 41.06 ± 58.44 | 36.68 ± 5.46 |

The four-fold series result for SVR is uneven: D1 has 128.59 g MAE; D2–D4 have 16.12, 8.01 and 11.52 g. The single D4 split therefore describes a much easier held-out series than D1. For SVR, R1→R2 and R2→R1 have 580.21 and 581.84 g mean MAE in Experiment 1, and 579.67 and 593.89 g in Experiment 2. Within-robot tests are much easier, confirming that the units have distinct current signatures. In the R1-only motor ablation, A3 alone yields 12.80 g (Experiment 1) and 13.80 g (Experiment 2) for SVR, compared with 41.06 and 36.68 g for all six axes. For Random Forest, A5 alone leads the series test (23.26 g), while all six lead the unseen-mass test (73.63 g). Single-axis results show predictive information, not a causal motor contribution.

The paper reports a final MLP D4 result of 13.37 g MAE, 16.19 g RMSE, 262.06 g² MSE and 62.50% within ±15 g. Its preliminary SVM benchmark reports 11.51 g MAE, 15.97 g RMSE and 254.90 g² MSE, but only accuracy within ±50 g. Those published values use different evaluations from these four-fold tests and are shown separately in the presentation. The paper did not report an unseen-mass test. Full per-fold MAE, RMSE, MSE, accuracy within ±15 g, relative MAE and individual predictions are saved by the main run as `presentation_metrics.csv` and `presentation_predictions.csv`; its R1 motor results are in `presentation_motors.csv`. The same run saves their charts in `presentation_plots/`.

## Secondary analysis: five movements per recording

The existing project also has a distinct cycle-level extension. It detects five complete 909-sample A2 movements in each recording, giving 640 correlated windows. All five windows from one recording remain together in every split; paired tests average their predictions back to the recording level. On this *different observation unit*, Random Forest yields 3.46 g MAE on the known-mass mixed test, while Linear SVR yields 11.70 g on unseen mixed masses (a separately optimized GPR yields 11.69 g). These results are useful for studying within-recording information, but they must **not** be substituted for the article's one-recording-one-prediction numbers. All main comparisons above use complete recordings.

## Conclusion

The article's central finding survives reconstruction: six-axis motor currents contain payload information, and direct transfer from one robot to another is unreliable. On the common full-record protocol, RBF SVR and LightGBM are strongest on known mass levels, while OLS and Linear SVR generalize best to unseen levels. Complexity does not guarantee improvement. A5 alone is particularly useful for Random Forest; Linear SVR benefits from all six axes. The choice of method should follow the intended deployment question and should be calibrated on each robot unit.

## Reproduction

From the project directory, run `make` to perform the complete study: the article reconstruction, ten-model full-recording benchmark, six-motor comparison, paired statistical check, the cycle extension and both four-fold presentation experiments. Results and one visual overview are saved to `~/Desktop/IDA_results`, outside the Git project. Pass `--output-dir` to choose another folder. Individual modes (`paper`, `recordings`, `recording-ablation`, `study`, `ablation`, `optimized-gpr`) remain available for focused reruns. The presentation shows the same results in a compact defense format. The source archive is unchanged (MD5 `efe9394bf2579f380832eed6d501c614`).
