# Sensorless payload estimation for KUKA KR3 R540

This project estimates payload mass from the six motor-current traces recorded during repeated A2 movement. The main questions are accuracy on known mass levels and generalization to levels absent from training.

## Submission files

- [Final report](report/final_report.md)
- [Editable defense presentation](report/IDA_Final_Defense.pptx)
- [Reproducible experiments](scripts/run_verified_study.py), [extended models](scripts/run_extended_models.py), [motor ablation](scripts/run_axis_ablation.py), [original-data preparation](scripts/prepare_original_data.py), and [verification](scripts/verify_outputs.py)
- [Test predictions, metrics and figures](report/verified/)

The original data come from [Zenodo record 21456277](https://zenodo.org/records/21456277). The preparation script downloads `KUKA_payload_dataset.zip` when needed and verifies its published MD5 (`efe9394bf2579f380832eed6d501c614`). The archive is kept outside Git.

## Results

The dataset has 128 raw recordings, 685,400 current samples and five movements per recording. A trough-based audit detects all 640 movements without fallback. Each cycle has 36 current features (six statistics for each of A1–A6). Recordings, rather than individual cycles, are the units for statistical tests.

In the mixed D4+D8 test with mass levels seen during training, Random Forest yields 3.46 g cycle MAE and 2.98 g recording MAE after averaging five cycle predictions. When four nominal levels are held out at a time, optimized GPR and Linear SVR yield 11.69 g and 11.70 g mixed cycle MAE; Random Forest rises to 74.12 g. Direct transfer between physical robots is unreliable. See the report for the full protocol, interpolation and extrapolation results, uncertainty checks, and limits.

LightGBM, BART, and LSTM are evaluated on the same 21 scenario/fold combinations. The motor ablation fits Random Forest and Linear SVR with each motor's six features separately and with all 36 features, then compares paired recording errors. Their measured results and adjusted tests are in the report.

## Reproduce

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required. From the repository root:

```bash
uv sync --extra extended
uv run python scripts/prepare_original_data.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/run_verified_study.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --extra extended python scripts/run_extended_models.py --models LightGBM BART LSTM --device mps
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --extra extended python scripts/run_axis_ablation.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/run_gpr_optimized.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/run_supplementary.py
uv run python scripts/verify_outputs.py
uv run python scripts/build_report.py
uv run python scripts/build_presentation.py
```

The experiment scripts create the feature tables and detailed outputs under `report/`. The report and presentation builders read those outputs. Results in the repository were generated with seed 42; the LSTM was run on Apple MPS. On other hardware, use `--device cpu`; small numerical differences are possible. The full-record analysis is supplementary; its metrics are kept separate from cycle-level metrics.

## Sources

- [Bátrla et al., Sensors 26(15), 4867 (2026)](https://doi.org/10.3390/s26154867)
- [Official raw dataset, Zenodo record 21456277](https://zenodo.org/records/21456277)
