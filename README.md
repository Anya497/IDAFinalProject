# IDAFinalProject

Predicting the weight of an object carried by an industrial robot using measurements from its six motors.
Reproduction of paper_reproducing from: Bátrla et al., "Sensorless Payload Estimation in an Industrial Robot Using Internal Motor-Current Signals" (2026).

## Project structure

```text
src/ida_payload/
  data.py        # CSV loading, dataset (D1-D8) mapping
  features.py    # A2-peak cycle segmentation, 36-feature extraction, raw windows
  metrics.py     # MAE/RMSE/MSE and tolerance accuracies
  models.py      # MLP/SVR/RF/LSTM models and train/eval helpers
  viz.py         # plotting and markdown table helpers
scripts/
  run_eda.py         # EDA + feature extraction
  run_paper_reproducing.py # baselines/cross-robot paper_reproducing
report/
  eda_report.md
  features.csv
  baseline_results.csv
  plots/             # figures and permutation-importance CSV
```

## Setup

```bash
uv sync
```

## Run

```bash
uv run python scripts/run_eda.py
uv run python scripts/run_paper_reproducing.py
```

Default data path is set in `src/ida_payload/data.py` (`DEFAULT_DATA_PATH`).
