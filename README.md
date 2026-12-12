# IDAFinalProject

Predicting the weight of an object carried by an industrial robot using measurements from its six motors.
Reproduction of experiments from: Bátrla et al., "Sensorless Payload Estimation in an Industrial Robot Using Internal Motor-Current Signals" (2026).

## Project structure

```text
src/ida_payload/
  data.py        # CSV loading, dataset (D1-D8) mapping
  features.py    # A2-peak cycle segmentation, 36-feature extraction, raw windows
  metrics.py     # MAE/RMSE/MSE/R2 and tolerance accuracies
  models.py      # MLP/SVR/RF/LSTM/LightGBM/BART helpers
  analysis.py    # bootstrap, Friedman/Wilcoxon/DM statistical tests
  viz.py         # plotting and markdown table helpers
scripts/
  run_eda.py                        # EDA + feature extraction
  run_paper_reproducing.py          # baseline/cross-robot paper_reproducing
  run_paper_reproducing_extended.py # extended: tuned SVR, LightGBM, BART, stats
report/
  eda_report.md
  final_report.md
  features.csv
  all_models_results.csv
  bootstrap_ci_mixed_source.csv
  wilcoxon_holm_mixed_source.csv
  diebold_mariano_mixed_source.csv
  statistical_tests.json
  plots/                            # figures used by reports
```

## Setup

```bash
uv sync
```

## Run

```bash
uv run python scripts/run_eda.py --data /path/to/KUKA_samples.csv
uv run python scripts/run_paper_reproducing_extended.py --data /path/to/KUKA_samples.csv
```

Pass the path to the preprocessed `KUKA_samples.csv` via `--data`.
