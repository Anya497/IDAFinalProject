"""Compare each motor's six features with all 36 on identical grouped splits."""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from ida_payload.features import feature_columns
from run_verified_study import OUT, choose, metrics, scenario_masks, specs

MODELS = ['RandomForest', 'LinearSVR']
AXES = [f'A{i}' for i in range(1, 7)]
PREDICTIONS = OUT / 'axis_predictions.csv'
METRICS = OUT / 'axis_metrics.csv'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    args = parser.parse_args()
    df = pd.read_csv('report/features_verified.csv')
    predictions = [pd.read_csv(PREDICTIONS)] if PREDICTIONS.exists() else []
    scores = pd.read_csv(METRICS).to_dict('records') if METRICS.exists() else []
    done = {(r['scenario'], int(r['fold']), r['model'], r['axis_set']) for r in scores}
    for model_name in args.models:
        for scenario, fold, train_mask, test_mask, groups_kind in scenario_masks(df):
            train, test = df.loc[train_mask], df.loc[test_mask]
            if set(train.recording) & set(test.recording):
                raise ValueError('Recording leakage')
            if groups_kind == 'mass' and set(train.nominal_level) & set(test.nominal_level):
                raise ValueError('Nominal mass leakage')
            groups = train['dataset' if groups_kind == 'dataset' else 'nominal_level'].to_numpy()
            for axis_set in ['All six', *AXES]:
                if (scenario, fold, model_name, axis_set) not in done:
                    columns = feature_columns() if axis_set == 'All six' else feature_columns([axis_set])
                    Xtr = train[columns].to_numpy(dtype=float)
                    Xte = test[columns].to_numpy(dtype=float)
                    estimator, grid = specs()[model_name]
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        fitted, params = choose(estimator, grid, Xtr, train.mass_g.to_numpy(), groups)
                        if not grid:
                            fitted.fit(Xtr, train.mass_g)
                        pred = np.asarray(fitted.predict(Xte)).ravel()
                    row = test[['dataset','robot','series','recording','mass_g','nominal_level','cycle']].copy()
                    row.insert(0, 'axis_set', axis_set)
                    row.insert(0, 'model', model_name)
                    row.insert(0, 'fold', fold)
                    row.insert(0, 'scenario', scenario)
                    row['prediction_g'] = pred
                    score = dict(scenario=scenario, fold=fold, model=model_name,
                                 axis_set=axis_set, n_train=len(train), n_test=len(test),
                                 params=params, **metrics(test.mass_g, pred))
                    predictions.append(row)
                    scores.append(score)
                    pd.concat(predictions, ignore_index=True).to_csv(PREDICTIONS, index=False)
                    pd.DataFrame(scores).to_csv(METRICS, index=False)
                    done.add((scenario, fold, model_name, axis_set))
                    print(model_name, scenario, fold, axis_set,
                          f'{score["MAE_g"]:.2f} g', flush=True)
    expected = {(scenario, fold, model, axis)
                for scenario, fold, _, _, _ in scenario_masks(df)
                for model in MODELS for axis in ['All six', *AXES]}
    if expected.issubset(done):
        all_predictions = pd.concat(predictions, ignore_index=True)
        mixed = all_predictions[all_predictions.scenario == 'mixed_source']
        record = mixed.groupby(['model','axis_set','robot','recording','mass_g'], as_index=False).prediction_g.mean()
        rows = []
        for model in MODELS:
            table = record[record.model == model].pivot(
                index=['robot','recording','mass_g'], columns='axis_set', values='prediction_g')
            if table.isna().any().any() or len(table) != 32:
                raise ValueError('Axis comparisons have unmatched recording IDs')
            truth = table.index.get_level_values('mass_g').to_numpy(float)
            reference = abs(table['All six'].to_numpy()-truth)
            for axis in AXES:
                axis_error = abs(table[axis].to_numpy()-truth)
                p = float(stats.wilcoxon(axis_error, reference).pvalue)
                rows.append(dict(model=model, axis=axis, n_recordings=len(table),
                                 mae_single_g=float(axis_error.mean()),
                                 mae_all_g=float(reference.mean()), p_value=p))
        tests = pd.DataFrame(rows)
        for model in MODELS:
            indices = tests.index[tests.model == model].tolist()
            order = sorted(indices, key=lambda i: tests.loc[i, 'p_value'])
            adjusted = 0.0
            for rank, i in enumerate(order):
                adjusted = max(adjusted, min(1.0, (len(order)-rank)*tests.loc[i, 'p_value']))
                tests.loc[i, 'p_holm'] = adjusted
        tests.to_csv(OUT / 'axis_tests.csv', index=False)
        score_df = pd.DataFrame(scores)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
        for ax, scenario, title in zip(axes, ['mixed_source','unseen_mixed'],
                                       ['Known masses, mixed test','Unseen masses, mixed test']):
            subset = score_df[score_df.scenario == scenario].groupby(['model','axis_set']).MAE_g.mean()
            axis_order = [*AXES, 'All six']
            x = np.arange(len(axis_order))
            for offset, model, color in [(-.18,'RandomForest','#236890'),(.18,'LinearSVR','#d57949')]:
                ax.bar(x+offset,[subset.loc[model, axis] for axis in axis_order],
                       width=.36,label=model,color=color)
            ax.set_xticks(x,axis_order)
            ax.set_ylabel('Cycle MAE (g)')
            ax.set_title(title)
            ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / 'axis_comparison.png', dpi=180)
        plt.close(fig)
        print('Saved axis comparisons and recording-level tests.', flush=True)

if __name__ == '__main__':
    main()
