"""Cycle segmentation and feature extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ida_payload.data import AXES, STAT_NAMES


def split_into_cycles(
    rec: pd.DataFrame,
    n_cycles: int = 5,
    axis: str = "A2",
    min_cycle_len: int = 200,
) -> list[pd.DataFrame]:
    """Locate the five repeated A2 motions from their negative current troughs.

    The original traces have a long idle tail. Each motion starts shortly before
    its negative trough; using the median trough spacing retains complete,
    equal-duration motions and excludes the tail. A failed detection is an error.
    """
    x = rec[axis].to_numpy(dtype=float)
    if len(rec) < min_cycle_len * n_cycles:
        raise ValueError(f"Recording too short for {n_cycles} cycles: {len(rec)}")
    peaks, _ = find_peaks(-x, distance=650, prominence=0.5)
    if len(peaks) != n_cycles:
        raise ValueError(f"Expected {n_cycles} A2 troughs; found {len(peaks)}")
    spacing = np.diff(peaks)
    period = int(np.median(spacing))
    if np.max(np.abs(spacing - period)) > max(10, period * 0.05):
        raise ValueError(f"Irregular A2 period: {spacing}")
    start = max(0, int(peaks[0] - 50))
    edges = [start + i * period for i in range(n_cycles + 1)]
    if edges[-1] > len(rec):
        raise ValueError("Cycle boundary exceeds recording")
    return [rec.iloc[edges[i]:edges[i + 1]].reset_index(drop=True) for i in range(n_cycles)]


def extract_features(segment: pd.DataFrame, axes: list[str] = AXES) -> dict[str, float]:
    """Extract 6 stats per axis (36 features total) for one segment.

    Stats per axis: mean, min, max, median, std, energy.
    Energy is defined as in the paper: E_i = (1/N) * sum(x_{i,n}^2).
    """
    feats: dict[str, float] = {}
    for axis in axes:
        x = segment[axis].to_numpy(dtype=float)
        feats[f"{axis}_mean"] = float(np.mean(x))
        feats[f"{axis}_min"] = float(np.min(x))
        feats[f"{axis}_max"] = float(np.max(x))
        feats[f"{axis}_median"] = float(np.median(x))
        feats[f"{axis}_std"] = float(np.std(x, ddof=0))
        feats[f"{axis}_energy"] = float(np.mean(x**2))
    return feats


def feature_columns(axes: list[str] = AXES) -> list[str]:
    return [f"{axis}_{stat}" for axis in axes for stat in STAT_NAMES]


def build_feature_table(
    df: pd.DataFrame,
    n_cycles: int = 5,
    axis_for_split: str = "A2",
) -> pd.DataFrame:
    """Build a feature table with one row per (recording, cycle).

    Each row contains metadata (dataset, robot, series, recording, mass_g,
    cycle) and 36 extracted features.
    """
    rows: list[dict] = []
    meta_cols = ["dataset", "robot", "series", "recording", "mass_g"]
    grouped = df.groupby(meta_cols, sort=False, observed=True)
    for meta, rec in grouped:
        rec = rec.sort_values("sample").reset_index(drop=True)
        segments = split_into_cycles(rec, n_cycles=n_cycles, axis=axis_for_split)
        for cycle_idx, seg in enumerate(segments):
            row = dict(zip(meta_cols, meta, strict=False))
            row["cycle"] = cycle_idx
            row["n_samples"] = len(seg)
            row.update(extract_features(seg))
            rows.append(row)
    out = pd.DataFrame(rows)
    ordered = [*meta_cols, "cycle", "n_samples", *feature_columns()]
    return out[ordered]


def build_raw_windows(
    df: pd.DataFrame,
    n_cycles: int = 5,
    axis_for_split: str = "A2",
    window_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build windowed raw-signal tensors for LSTM.

    Returns:
        X: (n_windows, window_len, n_axes)
        y: (n_windows,) mass_g
        meta: DataFrame with metadata per window
    """
    rows = []
    meta_rows = []
    meta_cols = ["dataset", "robot", "series", "recording", "mass_g"]
    for meta, rec in df.groupby(meta_cols, sort=False, observed=True):
        rec = rec.sort_values("sample").reset_index(drop=True)
        segments = split_into_cycles(rec, n_cycles=n_cycles, axis=axis_for_split)
        for cycle_idx, seg in enumerate(segments):
            arr = seg[AXES].to_numpy(dtype=float)
            rows.append(arr)
            m = dict(zip(meta_cols, meta, strict=False))
            m["cycle"] = cycle_idx
            meta_rows.append(m)

    if window_len is None:
        window_len = min(len(r) for r in rows)
    X = np.zeros((len(rows), window_len, len(AXES)), dtype=float)
    for i, arr in enumerate(rows):
        if len(arr) >= window_len:
            start = (len(arr) - window_len) // 2
            X[i] = arr[start : start + window_len]
        else:
            pad = window_len - len(arr)
            left = pad // 2
            X[i, left : left + len(arr)] = arr
    meta = pd.DataFrame(meta_rows)
    y = meta["mass_g"].to_numpy(dtype=float)
    return X, y, meta
