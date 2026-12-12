"""Data loading and dataset mapping for the KUKA payload estimation project.

Data source: preprocessed KUKA_samples.csv with columns
recording, robot, series, mass_g, sample, A1..A6.

Dataset mapping (paper notation):
- R1 series 1-4 -> D1-D4
- R2 series 5-8 -> D5-D8
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

AXES = ["A1", "A2", "A3", "A4", "A5", "A6"]
STAT_NAMES = ["mean", "min", "max", "median", "std", "energy"]
DEFAULT_DATA_PATH = Path(
    "/home/chivi/Projects/Skoltech/intelligent_data_analysis/final/data/KUKA_samples.csv"
)


def dataset_name(robot: str, series: int) -> str:
    """Map (robot, series) to paper dataset name D1-D8."""
    if robot == "R1" and 1 <= series <= 4:
        return f"D{series}"
    if robot == "R2" and 5 <= series <= 8:
        return f"D{series - 4 + 4}"  # 5->D5 ... 8->D8
    return f"{robot}_S{series}"


def load_raw(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the preprocessed CSV and add stable dataset identifiers."""
    df = pd.read_csv(path)
    expected = {"recording", "robot", "series", "mass_g", "sample", *AXES}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df.copy()
    df["dataset"] = [dataset_name(r, int(s)) for r, s in zip(df["robot"], df["series"])]
    df["series"] = df["series"].astype(int)
    df["mass_g"] = df["mass_g"].astype(float)
    df["sample"] = df["sample"].astype(int)
    df = df.sort_values(["dataset", "recording", "sample"]).reset_index(drop=True)
    return df
