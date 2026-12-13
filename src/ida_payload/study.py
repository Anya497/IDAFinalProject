"""Project study on the original ZIP, alongside the existing implementation.

The article uses one feature row per complete recording. Our extension uses five
complete A2 movements per recording; all splits and paired tests respect recordings.
"""

from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from ida_payload.data import AXES
from ida_payload.features import extract_features, feature_columns
from ida_payload.models import make_lgbm, make_mlp

ARCHIVE_MD5 = "efe9394bf2579f380832eed6d501c614"
IDS = ["dataset", "robot", "series", "recording", "mass_g", "nominal_level", "cycle"]
MODELS = ("OLS", "Ridge", "LinearSVR", "RBFSVR", "GPR", "RandomForest",
          "LightGBM", "BART", "MLP", "LSTM")


def load_archive(path: str | Path = "KUKA_payload_dataset.zip") -> pd.DataFrame:
    """Read and validate the 128 untouched recordings supplied with the project."""
    path = Path(path)
    if hashlib.md5(path.read_bytes()).hexdigest() != ARCHIVE_MD5:
        raise ValueError("The source ZIP differs from the original dataset")
    frames = []
    with ZipFile(path) as archive:
        names = sorted(n for n in archive.namelist()
                       if n.startswith(("Robot_R1/", "Robot_R2/")) and n.endswith(".csv"))
        if len(names) != 128:
            raise ValueError(f"Expected 128 recordings, found {len(names)}")
        for name in names:
            file = Path(name)
            _, mass, series = file.stem.split("_")
            robot = file.parent.name[-2:]
            with archive.open(name) as source:
                rec = pd.read_csv(source, sep=";")
            rec = rec.rename(columns={f"Iststrom_{axis} (A)": axis for axis in AXES})
            rec["sample"] = np.arange(len(rec))
            rec["dataset"], rec["robot"] = f"D{series}", robot
            rec["series"], rec["mass_g"] = int(series), float(mass)
            rec["recording"] = f"{robot}/{file.name}"
            frames.append(rec[["dataset", "robot", "series", "recording", "mass_g",
                               "sample", *AXES]])
    raw = pd.concat(frames, ignore_index=True)
    if len(raw) != 685400 or raw[AXES].isna().any().any():
        raise ValueError("Unexpected sample count or missing current")
    return raw


def complete_cycles(rec: pd.DataFrame) -> list[pd.DataFrame]:
    """Select five 909-sample movements; reject ambiguous boundaries."""
    rec = rec.sort_values("sample").reset_index(drop=True)
    troughs, _ = find_peaks(-rec.A2.to_numpy(), distance=650, prominence=0.5)
    if len(troughs) != 5:
        raise ValueError(f"Expected five A2 troughs, found {len(troughs)}")
    gaps = np.diff(troughs)
    period = int(np.median(gaps))
    if np.max(np.abs(gaps - period)) > max(10, period * 0.05):
        raise ValueError(f"Irregular cycle spacing: {gaps}")
    start = max(0, int(troughs[0] - 50))
    edges = [start + i * period for i in range(6)]
    if edges[-1] > len(rec):
        raise ValueError("Cycle extends past the recording")
    return [rec.iloc[edges[i]:edges[i + 1]].reset_index(drop=True) for i in range(5)]


def feature_tables(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Return article-style recording features and our cycle features/windows."""
    recording_rows, cycle_rows, windows = [], [], []
    keys = ["dataset", "robot", "series", "recording", "mass_g"]
    for meta, rec in raw.groupby(keys, sort=False):
        record = dict(zip(keys, meta, strict=True))
        recording_rows.append({**record, **extract_features(rec)})
        for index, part in enumerate(complete_cycles(rec)):
            cycle_rows.append({**record, "cycle": index, "n_samples": len(part),
                               **extract_features(part)})
            windows.append(part[AXES].to_numpy(dtype=np.float32))
    records, cycles = pd.DataFrame(recording_rows), pd.DataFrame(cycle_rows)
    cycles["nominal_level"] = cycles.groupby("robot").mass_g.transform(
        lambda x: x.rank(method="dense").astype(int))
    if len(records) != 128 or len(cycles) != 640 or not cycles.n_samples.eq(909).all():
        raise ValueError("Unexpected recording or cycle table")
    return records, cycles, np.asarray(windows, dtype=np.float32)


def verify_cycle_table(
    cycles: pd.DataFrame, supplied: str | Path = "features_verified.csv"
) -> None:
    """Ensure regenerated cycle features match the supplied feature table."""
    reference = pd.read_csv(supplied)
    if cycles.shape != reference.shape or not cycles[IDS].equals(reference[IDS]):
        raise ValueError("Consolidated table has different rows or metadata")
    np.testing.assert_allclose(cycles[feature_columns()], reference[feature_columns()],
                               rtol=0, atol=1e-8)


def outer_splits(df: pd.DataFrame):
    """Five dataset tests plus 16 held-out-mass tests."""
    known = [("same_robot_R1", ["D1", "D2", "D3"], ["D4"]),
             ("same_robot_R2", ["D5", "D6", "D7"], ["D8"]),
             ("transfer_R1_to_R2", ["D1", "D2", "D3", "D4"], ["D5", "D6", "D7", "D8"]),
             ("transfer_R2_to_R1", ["D5", "D6", "D7", "D8"], ["D1", "D2", "D3", "D4"]),
             ("mixed_source", ["D1", "D2", "D3", "D5", "D6", "D7"], ["D4", "D8"])]
    for name, train, test in known:
        yield name, 0, df.dataset.isin(train), df.dataset.isin(test), "dataset"
    for scope, robots in [("R1", ["R1"]), ("R2", ["R2"]), ("mixed", ["R1", "R2"])]:
        in_scope = df.robot.isin(robots)
        for fold in range(4):
            held = {fold + 1, fold + 5, fold + 9, fold + 13}
            yield (f"unseen_{scope}", fold, in_scope & ~df.nominal_level.isin(held),
                   in_scope & df.nominal_level.isin(held), "mass")
    local_series = (df.series - 1) % 4
    for fold in range(4):
        held = {fold + 1, fold + 5, fold + 9, fold + 13}
        yield ("unseen_mass_series", fold,
               ~df.nominal_level.isin(held) & (local_series != fold),
               df.nominal_level.isin(held) & (local_series == fold), "mass")


def _scaled(model):
    return TransformedTargetRegressor(
        regressor=Pipeline([("scale", StandardScaler()), ("model", model)]),
        transformer=StandardScaler())


def model_specs(seed: int = 42):
    """The eight feature models; BART and LSTM are fitted separately below."""
    return {
        "OLS": (Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]), {}),
        "Ridge": (_scaled(Ridge()), {"regressor__model__alpha": [0.1, 10, 100]}),
        "LinearSVR": (_scaled(SVR(kernel="linear")),
                      {"regressor__model__C": [0.1, 1, 10],
                       "regressor__model__epsilon": [0.01, 0.05]}),
        "RBFSVR": (_scaled(SVR(kernel="rbf")),
                   {"regressor__model__C": [10, 100, 1000],
                    "regressor__model__gamma": ["scale", 0.01],
                    "regressor__model__epsilon": [0.01, 0.05]}),
        "GPR": (_scaled(GaussianProcessRegressor(
            optimizer=None, alpha=0.01, normalize_y=False, random_state=seed)),
                {"regressor__model__kernel": [RBF(length_scale=3),
                                              Matern(length_scale=3, nu=1.5)]}),
        "RandomForest": (RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                                n_jobs=1, random_state=seed), {}),
        "LightGBM": (make_lgbm({"learning_rate": 0.05, "n_estimators": 300,
                                "num_leaves": 15, "min_child_samples": 5,
                                "reg_alpha": 0.1, "reg_lambda": 0.1}, random_state=seed),
                     {"num_leaves": [7, 15], "n_estimators": [200, 400],
                      "min_child_samples": [5, 10]}),
        "MLP": (_scaled(make_mlp(seed)), {}),
    }


def fit_tabular(name: str, train: pd.DataFrame, test: pd.DataFrame,
                groups_kind: str, columns: list[str] | None = None):
    """Fit scales and tune parameters using training groups only."""
    columns = feature_columns() if columns is None else columns
    estimator, grid = model_specs()[name]
    groups = train["dataset" if groups_kind == "dataset" else "nominal_level"].to_numpy()
    if grid:
        cv = GroupKFold(n_splits=min(3, len(np.unique(groups))))
        fitted = GridSearchCV(clone(estimator), grid, cv=cv,
                              scoring="neg_mean_absolute_error", n_jobs=1)
        fitted.fit(train[columns], train.mass_g, groups=groups)
    else:
        fitted = clone(estimator).fit(train[columns], train.mass_g)
    return np.asarray(fitted.predict(test[columns])).ravel()


def fit_optimized_gpr(train: pd.DataFrame, test: pd.DataFrame):
    """Sensitivity setting used for the reported 11.69 g unseen-mass result."""
    kernel = ConstantKernel(1, (0.01, 100)) * RBF(3, (0.1, 100)) + WhiteKernel(
        0.01, (1e-5, 1))
    regressor = GaussianProcessRegressor(kernel=kernel, alpha=0.001,
                                         normalize_y=False, random_state=42)
    model = _scaled(regressor).fit(train[feature_columns()], train.mass_g)
    pred = np.asarray(model.predict(test[feature_columns()])).ravel()
    reg = model.regressor_.named_steps
    _, sd = reg["model"].predict(reg["scale"].transform(test[feature_columns()]),
                                 return_std=True)
    sd *= model.transformer_.scale_[0]
    return pred, pred - 1.96 * sd, pred + 1.96 * sd


def fit_bart(train: pd.DataFrame, test: pd.DataFrame, seed: int = 42):
    """The existing 50-tree BART with a new-observation predictive interval."""
    import pymc as pm
    import pymc_bart as pmb

    xs, ys = StandardScaler(), StandardScaler()
    x_train = xs.fit_transform(train[feature_columns()]).astype("float64")
    x_test = xs.transform(test[feature_columns()]).astype("float64")
    y_train = ys.fit_transform(train[["mass_g"]]).ravel().astype("float64")
    with pm.Model():
        x_data = pm.Data("X", x_train)
        mean = pmb.BART("mu", X=x_data, Y=y_train, m=50)
        sigma = pm.HalfNormal("sigma", 1.0)
        pm.Normal("observed", mu=mean, sigma=sigma, observed=y_train)
        trace = pm.sample(draws=500, tune=500, chains=2, cores=1,
                          random_seed=seed, progressbar=False)
        pm.set_data({"X": x_test})
        future = pm.sample_posterior_predictive(
            trace, var_names=["mu"], sample_vars=["mu"], predictions=True,
            extend_inferencedata=False, random_seed=seed, progressbar=False)
    draws = future.predictions["mu"].stack(sample=("chain", "draw")).values
    if draws.shape[0] != len(x_test):
        draws = draws.T
    noise = trace.posterior["sigma"].stack(sample=("chain", "draw")).values
    predictive = np.random.default_rng(seed).normal(draws, noise[None, :])
    pred = ys.inverse_transform(draws.mean(axis=1).reshape(-1, 1)).ravel()
    interval = ys.inverse_transform(np.quantile(predictive, [0.025, 0.975], axis=1).T)
    return pred, interval[:, 0], interval[:, 1]


def fit_lstm(windows: np.ndarray, train_indices: np.ndarray,
             test_indices: np.ndarray, target: np.ndarray, device: str = "cpu"):
    """Two-layer 64-unit LSTM on 512 points of a movement or complete recording."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(42)
    torch.set_num_threads(1)
    sample_points = np.linspace(0, windows.shape[1] - 1, 512, dtype=int)
    x_train = windows[train_indices][:, sample_points, :]
    x_test = windows[test_indices][:, sample_points, :]
    mean = x_train.mean(axis=(0, 1), keepdims=True)
    std = x_train.std(axis=(0, 1), keepdims=True)
    std[std == 0] = 1
    y_train = target[train_indices]
    y_mean, y_std = y_train.mean(), y_train.std()
    x = torch.tensor((x_train - mean) / std, dtype=torch.float32)
    y = torch.tensor((y_train - y_mean) / y_std, dtype=torch.float32).unsqueeze(1)
    loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(42))

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(6, 64, num_layers=2, batch_first=True, dropout=0.1)
            self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, sequence):
            steps, _ = self.lstm(sequence)
            return self.head(steps[:, -1, :])

    network = Network().to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001)
    network.train()
    for _ in range(60):
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(network(x_batch), y_batch)
            loss.backward()
            optimizer.step()
    network.eval()
    with torch.no_grad():
        x_test = torch.tensor((x_test - mean) / std, dtype=torch.float32).to(device)
        pred = network(x_test).cpu().numpy().ravel()
    return pred * y_std + y_mean


def gram_metrics(truth, predicted) -> dict[str, float]:
    error = np.asarray(predicted) - np.asarray(truth)
    return {"MAE_g": float(np.abs(error).mean()),
            "RMSE_g": float(np.sqrt(np.mean(error**2))),
            "MSE_g2": float(np.mean(error**2)),
            "Accuracy_15g_pct": float(100 * np.mean(np.abs(error) <= 15)),
            "R2": float(r2_score(truth, predicted))}


def recording_windows(raw: pd.DataFrame, records: pd.DataFrame) -> np.ndarray:
    """Align one downsampled six-current sequence with each complete-record row."""
    lookup = {name: part[AXES].to_numpy(dtype=np.float32)
              for name, part in raw.groupby("recording", sort=False)}
    return np.stack([lookup[name][np.linspace(0, len(lookup[name]) - 1, 512, dtype=int)]
                     for name in records.recording])


def recording_splits(records: pd.DataFrame):
    """Article dataset splits followed by four unseen-mass folds."""
    known = {"same_robot_R1", "same_robot_R2", "mixed_source",
             "transfer_R1_to_R2", "transfer_R2_to_R1"}
    for scenario, fold, train, test, kind in outer_splits(records):
        if scenario in known or scenario == "unseen_mixed":
            yield scenario, fold, train, test, kind


def evaluate_recordings(raw: pd.DataFrame, records: pd.DataFrame, models=MODELS,
                        scenarios: set[str] | None = None, device: str = "cpu"):
    """Fit models on complete recordings; training-only tuning and untouched test IDs."""
    records = records.copy()
    records["nominal_level"] = records.groupby("robot").mass_g.transform(
        lambda values: values.rank(method="dense").astype(int))
    windows = recording_windows(raw, records) if "LSTM" in models else None
    predictions, scores = [], []
    for scenario, fold, train_mask, test_mask, kind in recording_splits(records):
        if scenarios is None or scenario in scenarios:
            train, test = records.loc[train_mask], records.loc[test_mask]
            if set(train.recording) & set(test.recording):
                raise ValueError("A recording crossed the outer split")
            if kind == "mass" and set(train.nominal_level) & set(test.nominal_level):
                raise ValueError("A held-out mass crossed the outer split")
            for name in models:
                if name not in MODELS:
                    raise ValueError(f"Unknown model: {name}")
                if name == "BART":
                    pred, _, _ = fit_bart(train, test)
                elif name == "LSTM":
                    pred = fit_lstm(windows, np.flatnonzero(train_mask),
                                    np.flatnonzero(test_mask), records.mass_g.to_numpy(), device)
                else:
                    pred = fit_tabular(name, train, test, kind)
                row = test[["dataset", "robot", "series", "recording", "mass_g"]].copy()
                row["scenario"], row["fold"], row["model"] = scenario, fold, name
                row["prediction_g"] = pred
                predictions.append(row)
                scores.append({"scenario": scenario, "fold": fold, "model": name,
                               "n_train": len(train), "n_test": len(test),
                               **gram_metrics(test.mass_g, pred)})
                print(f"record {scenario} fold {fold} {name}: "
                      f"{scores[-1]['MAE_g']:.2f} g", flush=True)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(scores)


def paper_mlp(records: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct the article's four fixed-split 512–512 MLP experiments."""
    cases = [("same_robot_R1", ["D1", "D2", "D3"], ["D4"]),
             ("same_robot_R2", ["D5", "D6", "D7"], ["D8"]),
             ("mixed_source", ["D1", "D2", "D3", "D5", "D6", "D7"], ["D4", "D8"]),
             ("transfer_R1_to_R2", ["D1", "D2", "D3", "D4"],
              ["D5", "D6", "D7", "D8"])]
    rows = []
    for name, train_ids, test_ids in cases:
        train = records[records.dataset.isin(train_ids)]
        test = records[records.dataset.isin(test_ids)]
        pred = fit_paper_mlp(train, test)
        rows.append({"scenario": name, "n_train": len(train), "n_test": len(test),
                     **gram_metrics(test.mass_g, pred)})
    return pd.DataFrame(rows)


def fourfold_robot_splits(records: pd.DataFrame):
    """Matched four-fold series and mass tests within and between robot units."""
    data = records.copy()
    data['nominal_level'] = data.groupby('robot').mass_g.transform(
        lambda values: values.rank(method='dense').astype(int))
    local_series = (data.series - 1) % 4
    for experiment in ('series', 'mass'):
        for source, target in (('R1', 'R1'), ('R2', 'R2'),
                               ('R1', 'R2'), ('R2', 'R1')):
            for fold in range(4):
                if experiment == 'series':
                    train = data.robot.eq(source) & local_series.ne(fold)
                    test = data.robot.eq(target) & local_series.eq(fold)
                else:
                    held = {fold + 1, fold + 5, fold + 9, fold + 13}
                    train = data.robot.eq(source) & ~data.nominal_level.isin(held)
                    test = data.robot.eq(target) & data.nominal_level.isin(held)
                if set(data.loc[train, 'recording']) & set(data.loc[test, 'recording']):
                    raise ValueError('A recording crossed the outer split')
                if experiment == 'mass' and (
                    set(data.loc[train, 'nominal_level']) &
                    set(data.loc[test, 'nominal_level'])
                ):
                    raise ValueError('A nominal mass crossed the outer split')
                yield data, experiment, source, target, fold, train, test


def presentation_experiments(records: pd.DataFrame):
    """Re-fit four methods and matched SVR transfer for the defense plots."""
    metric_rows, predictions = [], []
    for data, experiment, source, target, fold, train_mask, test_mask in fourfold_robot_splits(
        records
    ):
        train, test = data.loc[train_mask], data.loc[test_mask]
        models = ('MLP512', 'RBFSVR', 'RandomForest', 'Ridge') if source == target else ('RBFSVR',)
        kind = 'dataset' if experiment == 'series' else 'mass'
        for model in models:
            predicted = (fit_paper_mlp(train, test) if model == 'MLP512'
                         else fit_tabular(model, train, test, kind))
            truth = test.mass_g.to_numpy()
            result = {'experiment': experiment, 'train_robot': source,
                      'test_robot': target, 'fold': fold, 'model': model,
                      'n_train': len(train), 'n_test': len(test),
                      **gram_metrics(truth, predicted),
                      'Relative_MAE_pct': float(100 * np.mean(np.abs(predicted - truth) / truth))}
            metric_rows.append(result)
            rows = test[['dataset', 'robot', 'recording', 'mass_g']].copy()
            rows['experiment'], rows['train_robot'] = experiment, source
            rows['test_robot'], rows['fold'], rows['model'] = target, fold, model
            rows['prediction_g'] = predicted
            predictions.append(rows)
            print(f'{experiment} {source}->{target} fold {fold} {model}: '
                  f'{result["MAE_g"]:.2f} g', flush=True)
    return pd.DataFrame(metric_rows), pd.concat(predictions, ignore_index=True)


def presentation_motor_ablation(records: pd.DataFrame):
    """R1-only, each axis versus all six in both four-fold experiments."""
    rows = []
    for data, experiment, source, target, fold, train_mask, test_mask in fourfold_robot_splits(
        records
    ):
        if source == target == 'R1':
            train, test = data.loc[train_mask], data.loc[test_mask]
            kind = 'dataset' if experiment == 'series' else 'mass'
            for model in ('RandomForest', 'RBFSVR'):
                for motor in (*AXES, 'All six'):
                    columns = (feature_columns() if motor == 'All six'
                               else feature_columns([motor]))
                    predicted = fit_tabular(model, train, test, kind, columns)
                    truth = test.mass_g.to_numpy()
                    rows.append({'experiment': experiment, 'robot': 'R1', 'fold': fold,
                                 'model': model, 'motor': motor,
                                 **gram_metrics(truth, predicted),
                                 'Relative_MAE_pct': float(
                                     100 * np.mean(np.abs(predicted - truth) / truth))})
    return pd.DataFrame(rows)


def fit_paper_mlp(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """ReLU 512–512, Adam 1e-3, MSE and 150 epochs on full-record features."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(42)
    torch.set_num_threads(1)
    x_scale, y_scale = StandardScaler(), StandardScaler()
    x_train = torch.tensor(x_scale.fit_transform(train[feature_columns()]),
                           dtype=torch.float32)
    x_test = torch.tensor(x_scale.transform(test[feature_columns()]),
                          dtype=torch.float32)
    y_train = torch.tensor(y_scale.fit_transform(train[["mass_g"]]),
                           dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    network = nn.Sequential(nn.Linear(36, 512), nn.ReLU(), nn.Linear(512, 512),
                            nn.ReLU(), nn.Linear(512, 1))
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    network.train()
    for _ in range(150):
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(network(x_batch), y_batch)
            loss.backward()
            optimizer.step()
    network.eval()
    with torch.no_grad():
        prediction = network(x_test).numpy()
    return y_scale.inverse_transform(prediction).ravel()


def evaluate(cycles: pd.DataFrame, windows: np.ndarray, models=MODELS,
             scenarios: set[str] | None = None, device: str = "cpu"):
    """Run selected models on shared outer splits; return cycle predictions and scores."""
    predictions, scores = [], []
    for scenario, fold, train_mask, test_mask, kind in outer_splits(cycles):
        if scenarios is None or scenario in scenarios:
            train, test = cycles.loc[train_mask], cycles.loc[test_mask]
            if set(train.recording) & set(test.recording):
                raise ValueError("A recording crossed the outer split")
            if kind == "mass" and set(train.nominal_level) & set(test.nominal_level):
                raise ValueError("A held-out mass crossed the outer split")
            for name in models:
                if name not in MODELS:
                    raise ValueError(f"Unknown model: {name}")
                lo = hi = None
                if name == "BART":
                    pred, lo, hi = fit_bart(train, test)
                elif name == "LSTM":
                    pred = fit_lstm(windows, np.flatnonzero(train_mask),
                                    np.flatnonzero(test_mask), cycles.mass_g.to_numpy(), device)
                else:
                    pred = fit_tabular(name, train, test, kind)
                row = test[IDS].copy()
                row["scenario"], row["fold"], row["model"] = scenario, fold, name
                row["prediction_g"] = pred
                if lo is not None:
                    row["interval_low_g"], row["interval_high_g"] = lo, hi
                predictions.append(row)
                scores.append({"scenario": scenario, "fold": fold, "model": name,
                               "n_train": len(train), "n_test": len(test),
                               **gram_metrics(test.mass_g, pred)})
                print(f"{scenario} fold {fold} {name}: {scores[-1]['MAE_g']:.2f} g", flush=True)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(scores)


def motor_ablation(cycles: pd.DataFrame, scenarios: set[str] | None = None):
    """Compare each motor with all six for RF and linear SVR on the same splits."""
    rows, predictions = [], []
    for scenario, fold, train_mask, test_mask, kind in outer_splits(cycles):
        if scenarios is None or scenario in scenarios:
            train, test = cycles.loc[train_mask], cycles.loc[test_mask]
            if set(train.recording) & set(test.recording):
                raise ValueError("A recording crossed the outer split")
            if kind == "mass" and set(train.nominal_level) & set(test.nominal_level):
                raise ValueError("A held-out mass crossed the outer split")
            for name in ("RandomForest", "LinearSVR"):
                for axis in (*AXES, "All six"):
                    columns = feature_columns() if axis == "All six" else feature_columns([axis])
                    pred = fit_tabular(name, train, test, kind, columns)
                    result = test[[column for column in IDS if column in test]].copy()
                    result["scenario"], result["fold"] = scenario, fold
                    result["model"], result["motor"] = name, axis
                    result["prediction_g"] = pred
                    predictions.append(result)
                    rows.append({"scenario": scenario, "fold": fold, "model": name,
                                 "motor": axis, **gram_metrics(test.mass_g, pred)})
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def motor_paired_tests(predictions: pd.DataFrame) -> pd.DataFrame:
    """Holm-adjusted single-motor vs all-six comparisons on 32 recordings."""
    mixed = predictions[predictions.scenario == "mixed_source"]
    recording = mixed.groupby(["model", "motor", "robot", "recording", "mass_g"],
                              as_index=False).prediction_g.mean()
    rows = []
    for model in ("RandomForest", "LinearSVR"):
        pivot = recording[recording.model == model].pivot(
            index=["robot", "recording", "mass_g"], columns="motor", values="prediction_g")
        if len(pivot) != 32 or set(pivot.columns) != {*AXES, "All six"}:
            raise ValueError("Motor test needs seven matched estimates for 32 recordings")
        truth = pivot.index.get_level_values("mass_g").to_numpy(float)
        reference = abs(pivot["All six"].to_numpy() - truth)
        model_rows = []
        for axis in AXES:
            error = abs(pivot[axis].to_numpy() - truth)
            model_rows.append({"model": model, "motor": axis,
                               "single_MAE_g": float(error.mean()),
                               "all_six_MAE_g": float(reference.mean()),
                               "p_value": float(stats.wilcoxon(error, reference).pvalue)})
        order = sorted(range(6), key=lambda i: model_rows[i]["p_value"])
        maximum = 0.0
        for rank, i in enumerate(order):
            maximum = max(maximum, min(1.0, (6 - rank) * model_rows[i]["p_value"]))
            model_rows[i]["p_holm"] = maximum
        rows.extend(model_rows)
    return pd.DataFrame(rows)


def paired_recording_tests(predictions: pd.DataFrame):
    """Friedman, Holm-Wilcoxon and robot-stratified bootstrap on 32 records."""
    rec = predictions.groupby(["scenario", "fold", "model", "robot", "recording", "mass_g"],
                              as_index=False).prediction_g.mean()
    mixed = rec[rec.scenario == "mixed_source"]
    pivot = mixed.pivot(index=["robot", "recording", "mass_g"], columns="model",
                        values="prediction_g")
    if len(pivot) != 32 or set(pivot.columns) != set(MODELS) or pivot.isna().any().any():
        raise ValueError("Mixed test needs all ten models on 32 matched recordings")
    truth = pivot.index.get_level_values("mass_g").to_numpy(float)
    errors = abs(pivot.to_numpy() - truth[:, None])
    friedman = stats.friedmanchisquare(*[errors[:, j] for j in range(errors.shape[1])])
    pairs = []
    for a, b in combinations(range(len(pivot.columns)), 2):
        p = stats.wilcoxon(errors[:, a], errors[:, b]).pvalue
        pairs.append({"model_a": pivot.columns[a], "model_b": pivot.columns[b],
                      "p_value": float(p)})
    order = sorted(range(len(pairs)), key=lambda i: pairs[i]["p_value"])
    maximum = 0.0
    for rank, i in enumerate(order):
        maximum = max(maximum, min(1.0, (len(pairs) - rank) * pairs[i]["p_value"]))
        pairs[i]["p_holm"] = maximum
    robots = pivot.index.get_level_values("robot").to_numpy()
    rng = np.random.default_rng(42)
    samples = np.concatenate([
        rng.choice(np.flatnonzero(robots == robot), size=(2000, sum(robots == robot)),
                   replace=True) for robot in ("R1", "R2")], axis=1)
    intervals = pd.DataFrame([
        {"model": name, "recording_MAE_g": float(errors[:, j].mean()),
         "ci_low_g": float(np.quantile(errors[samples, j].mean(axis=1), 0.025)),
         "ci_high_g": float(np.quantile(errors[samples, j].mean(axis=1), 0.975))}
        for j, name in enumerate(pivot.columns)])
    summary = {"n_recordings": 32, "n_models": 10,
               "friedman_statistic": float(friedman.statistic),
               "friedman_p": float(friedman.pvalue)}
    return summary, pd.DataFrame(pairs), intervals
