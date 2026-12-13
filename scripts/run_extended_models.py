"""Evaluate the three additional models on the verified study's exact splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from ida_payload.features import feature_columns
from ida_payload.models import make_lgbm, train_bart, train_lstm
from run_verified_study import OUT, SEED, analyze, choose, metrics, scenario_masks

PREDICTIONS = OUT / 'extended_predictions.csv'
METRICS = OUT / 'extended_metrics.csv'
EXTENDED = ['LightGBM', 'BART', 'LSTM']
IDS = ['dataset', 'robot', 'series', 'recording', 'mass_g', 'nominal_level', 'cycle']


def fit_one(name, train, test, train_mask, test_mask, groups_kind, X_raw, y_all, device):
    Xtr = train[feature_columns()].to_numpy(dtype=float)
    Xte = test[feature_columns()].to_numpy(dtype=float)
    ytr = train.mass_g.to_numpy(dtype=float)
    yte = test.mass_g.to_numpy(dtype=float)
    extras = {}
    if name == 'LightGBM':
        model = make_lgbm({'learning_rate': .05, 'n_estimators': 300,
                           'num_leaves': 15, 'min_child_samples': 5,
                           'reg_alpha': .1, 'reg_lambda': .1}, random_state=SEED)
        grid = {'num_leaves': [7, 15], 'n_estimators': [200, 400],
                'min_child_samples': [5, 10]}
        groups = train['dataset' if groups_kind == 'dataset' else 'nominal_level'].to_numpy()
        fitted, params = choose(model, grid, Xtr, ytr, groups)
        pred = fitted.predict(Xte)
    elif name == 'BART':
        y_check, pred, lo, hi, _ = train_bart(
            None, None, None, m=50, draws=500, tune=500, chains=2,
            random_state=SEED, arrays=(Xtr, ytr, Xte, yte))
        np.testing.assert_array_equal(yte, y_check)
        extras = {'interval_low_g': lo, 'interval_high_g': hi}
        params = json.dumps({'m': 50, 'draws': 500, 'tune': 500, 'chains': 2})
    elif name == 'LSTM':
        y_check, pred = train_lstm(
            None, None, None, n_cycles=5, seq_len=512, epochs=60,
            batch_size=32, lr=.001, random_state=SEED,
            X_all=X_raw, y_all=y_all, train_mask=train_mask.to_numpy(),
            test_mask=test_mask.to_numpy(), device_name=device)
        np.testing.assert_array_equal(yte, y_check)
        params = json.dumps({'seq_len': 512, 'epochs': 60, 'hidden': 64,
                             'layers': 2, 'device': device})
    else:
        raise ValueError(name)
    pred = np.asarray(pred, dtype=float)
    if pred.shape != yte.shape or not np.isfinite(pred).all():
        raise ValueError(f'Invalid predictions for {name}')
    row = test[IDS].copy()
    row['prediction_g'] = pred
    for column, values in extras.items():
        row[column] = values
    score = dict(n_train=len(train), n_test=len(test), params=params, **metrics(yte, pred))
    if name == 'BART':
        score['coverage_95_pct'] = float(np.mean((yte >= extras['interval_low_g']) &
                                                (yte <= extras['interval_high_g'])) * 100)
        score['interval_width_g'] = float(np.mean(extras['interval_high_g'] -
                                                   extras['interval_low_g']))
    return row, score


def save_progress(predictions, scores):
    pd.concat(predictions, ignore_index=True).to_csv(PREDICTIONS, index=False)
    pd.DataFrame(scores).to_csv(METRICS, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', choices=EXTENDED, default=EXTENDED)
    parser.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv('report/features_verified.csv')
    X_raw = np.load('report/raw_cycles.npz')['X']
    if X_raw.shape != (len(df), 909, 6):
        raise ValueError(f'Raw cycle shape mismatch: {X_raw.shape}')
    y_all = df.mass_g.to_numpy(dtype=float)
    predictions = [pd.read_csv(PREDICTIONS)] if PREDICTIONS.exists() else []
    scores = pd.read_csv(METRICS).to_dict('records') if METRICS.exists() else []
    completed = {(row['scenario'], int(row['fold']), row['model']) for row in scores}
    for name in args.models:
        for scenario, fold, train_mask, test_mask, groups_kind in scenario_masks(df):
            if (scenario, fold, name) not in completed:
                train, test = df.loc[train_mask], df.loc[test_mask]
                if set(train.recording) & set(test.recording):
                    raise ValueError('Recording leakage')
                if groups_kind == 'mass' and set(train.nominal_level) & set(test.nominal_level):
                    raise ValueError('Nominal mass leakage')
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    output, score = fit_one(name, train, test, train_mask, test_mask,
                                            groups_kind, X_raw, y_all, args.device)
                output.insert(0, 'model', name)
                output.insert(0, 'fold', fold)
                output.insert(0, 'scenario', scenario)
                score.update(scenario=scenario, fold=fold, model=name)
                predictions.append(output)
                scores.append(score)
                save_progress(predictions, scores)
                print(f'{name} {scenario} {fold}: MAE {score["MAE_g"]:.2f} g', flush=True)
                completed.add((scenario, fold, name))
    expected = {(scenario, fold, name)
                for scenario, fold, _, _, _ in scenario_masks(df) for name in EXTENDED}
    if expected.issubset(completed):
        baseline_predictions = pd.read_csv(OUT / 'cycle_predictions.csv')
        baseline_metrics = pd.read_csv(OUT / 'cycle_metrics.csv')
        baseline_predictions = baseline_predictions[~baseline_predictions.model.isin(EXTENDED)]
        baseline_metrics = baseline_metrics[~baseline_metrics.model.isin(EXTENDED)]
        combined_predictions = pd.concat([baseline_predictions, *predictions], ignore_index=True)
        combined_metrics = pd.concat([baseline_metrics, pd.DataFrame(scores)], ignore_index=True)
        combined_predictions.to_csv(OUT / 'cycle_predictions.csv', index=False)
        combined_metrics.to_csv(OUT / 'cycle_metrics.csv', index=False)
        analyze(combined_predictions, combined_metrics, df)
        print('Integrated extended results and recalculated recording statistics.', flush=True)

if __name__ == '__main__':
    main()
