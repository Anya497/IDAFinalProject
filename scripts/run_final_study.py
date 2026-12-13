"""Run the project study using the existing src/ and scripts/ layout.

Examples:
    PYTHONPATH=src python scripts/run_final_study.py
    PYTHONPATH=src python scripts/run_final_study.py --mode paper
    PYTHONPATH=src python scripts/run_final_study.py --mode recordings --model OLS
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use('Agg')

from ida_payload.study import (
    MODELS,
    evaluate,
    evaluate_recordings,
    feature_tables,
    fit_optimized_gpr,
    gram_metrics,
    load_archive,
    motor_ablation,
    motor_paired_tests,
    outer_splits,
    paired_recording_tests,
    paper_mlp,
    presentation_experiments,
    presentation_motor_ablation,
    verify_cycle_table,
)
from ida_payload.viz import render_presentation_charts, save_fig


def render_overview(raw: pd.DataFrame, records: pd.DataFrame, scores: pd.DataFrame,
                    motors: pd.DataFrame, path: Path) -> None:
    """Save one visual overview of the data and the two main comparisons."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, panels = plt.subplots(2, 2, figsize=(14, 9))
    first = raw[raw.recording == raw.recording.iloc[0]]
    panels[0, 0].plot(first['sample'], first['A2'], color='#2865d6', linewidth=1)
    panels[0, 0].set(title='Five movements in one recording', xlabel='Sample',
                     ylabel='A2 current (A)')

    for robot, color in [('R1', '#2865d6'), ('R2', '#e39a35')]:
        subset = records[records.robot == robot]
        panels[0, 1].scatter(subset.mass_g, subset.A2_mean, label=robot,
                             color=color, alpha=0.8, s=22)
    panels[0, 1].set(title='Robot-specific current bands', xlabel='Payload (g)',
                     ylabel='Mean A2 current (A)')
    panels[0, 1].legend(frameon=False)

    known = scores[scores.scenario == 'mixed_source'].set_index('model').MAE_g
    unseen = scores[scores.scenario == 'unseen_mixed'].groupby('model').MAE_g.mean()
    order = known.sort_values().index
    positions = np.arange(len(order))
    panels[1, 0].barh(positions - 0.18, known.loc[order], height=0.36,
                      label='Known masses', color='#2865d6')
    panels[1, 0].barh(positions + 0.18, unseen.loc[order], height=0.36,
                      label='Unseen masses', color='#e39a35')
    panels[1, 0].set_yticks(positions, order)
    panels[1, 0].invert_yaxis()
    panels[1, 0].set(title='Complete-recording comparison', xlabel='MAE (g)')
    panels[1, 0].legend(frameon=False)

    ablation = motors[motors.scenario == 'mixed_source'].pivot(
        index='motor', columns='model', values='MAE_g').loc[
            ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'All six']]
    positions = np.arange(len(ablation))
    panels[1, 1].bar(positions - 0.18, ablation['RandomForest'], width=0.36,
                     label='Random Forest', color='#2865d6')
    panels[1, 1].bar(positions + 0.18, ablation['LinearSVR'], width=0.36,
                     label='Linear SVR', color='#e39a35')
    panels[1, 1].set_xticks(positions, ablation.index)
    panels[1, 1].set_yscale('log')
    panels[1, 1].set(title='One motor versus all six', ylabel='MAE (g), log scale')
    panels[1, 1].legend(frameon=False)
    fig.tight_layout()
    save_fig(path)


def run_all(raw: pd.DataFrame, records: pd.DataFrame, cycles: pd.DataFrame,
            windows, output: Path, device: str) -> None:
    """Reconstruct the article, run the common benchmark and save reviewable results."""
    output.mkdir(parents=True, exist_ok=True)
    print('1/6  Reconstructing the article MLP', flush=True)
    paper = paper_mlp(records)
    paper.to_csv(output / 'paper_recording_mlp.csv', index=False)

    print('2/6  Comparing ten models on complete recordings', flush=True)
    predictions, scores = evaluate_recordings(raw, records, MODELS, device=device)
    predictions.to_csv(output / 'recording_predictions.csv', index=False)
    scores.to_csv(output / 'recording_metrics.csv', index=False)

    print('3/6  Checking the six motors', flush=True)
    motor_table = records.copy()
    motor_table['nominal_level'] = motor_table.groupby('robot').mass_g.transform(
        lambda values: values.rank(method='dense').astype(int))
    motors, _ = motor_ablation(
        motor_table, {'mixed_source', 'unseen_mixed'})
    motors.to_csv(output / 'motor_ablation.csv', index=False)

    print('4/6  Checking paired errors and the cycle extension', flush=True)
    test, pairs, intervals = paired_recording_tests(predictions)
    _, cycle_scores = evaluate(
        cycles, windows, ('RandomForest', 'LinearSVR'),
        {'mixed_source', 'unseen_mixed'}, device)
    cycle_scores.to_csv(output / 'cycle_metrics.csv', index=False)
    gpr_rows = []
    for scenario, fold, train_mask, test_mask, _ in outer_splits(cycles):
        if scenario in {'mixed_source', 'unseen_mixed'}:
            train, holdout = cycles.loc[train_mask], cycles.loc[test_mask]
            predicted, lower, upper = fit_optimized_gpr(train, holdout)
            gpr_rows.append({'scenario': scenario, 'fold': fold,
                             'coverage_95': float(((holdout.mass_g >= lower) &
                                                   (holdout.mass_g <= upper)).mean()),
                             **gram_metrics(holdout.mass_g, predicted)})
    gpr_scores = pd.DataFrame(gpr_rows)
    gpr_scores.to_csv(output / 'optimized_gpr.csv', index=False)

    print('5/6  Running four-fold series, mass and robot checks', flush=True)
    slide_metrics, slide_predictions = presentation_experiments(records)
    slide_motors = presentation_motor_ablation(records)
    slide_metrics.to_csv(output / 'presentation_metrics.csv', index=False)
    slide_predictions.to_csv(output / 'presentation_predictions.csv', index=False)
    slide_motors.to_csv(output / 'presentation_motors.csv', index=False)
    render_presentation_charts(slide_metrics, slide_predictions, slide_motors,
                               output / 'presentation_plots')

    print('6/6  Saving the overview', flush=True)
    render_overview(raw, records, scores, motors, output / 'overview.png')
    known = scores[scores.scenario == 'mixed_source'].set_index('model').MAE_g
    unseen = scores[scores.scenario == 'unseen_mixed'].groupby('model').MAE_g.mean()
    motor_known = motors[motors.scenario == 'mixed_source'].set_index(['model', 'motor']).MAE_g
    summary = pd.DataFrame({'known_mixed_MAE_g': known, 'unseen_masses_MAE_g': unseen})
    summary = summary.sort_values('known_mixed_MAE_g')
    summary.to_csv(output / 'summary.csv')
    rbf_interval = intervals.set_index('model').loc['RBFSVR']
    rbf_mlp = pairs[((pairs.model_a == 'RBFSVR') & (pairs.model_b == 'MLP')) |
                    ((pairs.model_a == 'MLP') & (pairs.model_b == 'RBFSVR'))].iloc[0]
    cycle_known = cycle_scores[cycle_scores.scenario == 'mixed_source'].set_index('model').MAE_g
    cycle_unseen = cycle_scores[cycle_scores.scenario == 'unseen_mixed'].groupby('model').MAE_g.mean()
    gpr_unseen = gpr_scores[gpr_scores.scenario == 'unseen_mixed'].MAE_g.mean()
    lines = [f'Article reconstruction, mixed D4+D8: '
             f'{paper.set_index("scenario").loc["mixed_source", "MAE_g"]:.2f} g MAE',
             f'Known-mass leader: {known.idxmin()} ({known.min():.2f} g MAE)',
             f'Unseen-mass leader: {unseen.idxmin()} ({unseen.min():.2f} g MAE)',
             f'Random Forest, A5 alone: {motor_known.loc[("RandomForest", "A5")]:.2f} g',
             f'Friedman p across ten models: {test["friedman_p"]:.3g}',
             f'RBF SVR 95% bootstrap MAE interval: '
             f'[{rbf_interval.ci_low_g:.2f}, {rbf_interval.ci_high_g:.2f}] g',
             f'RBF SVR versus MLP, Holm-adjusted p: {rbf_mlp.p_holm:.3g}',
             f'Cycle extension, Random Forest known masses: {cycle_known["RandomForest"]:.2f} g',
             f'Cycle extension, Linear SVR unseen masses: {cycle_unseen["LinearSVR"]:.2f} g',
             f'Cycle extension, optimized GPR unseen masses: {gpr_unseen:.2f} g',
             '', 'All results use complete recordings except cycle_metrics.csv and optimized_gpr.csv.',
             'The article and our reconstruction use the same splits but differ numerically.']
    for experiment in ('series', 'mass'):
        selected = slide_metrics[(slide_metrics.experiment == experiment) &
                                 (slide_metrics.train_robot == 'R1') &
                                 (slide_metrics.test_robot == 'R1')]
        means = selected.groupby('model').MAE_g.mean()
        lines.append(f'Four-fold R1 {experiment} leader: {means.idxmin()} '
                     f'({means.min():.2f} g mean MAE)')
    (output / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nResults saved in {output.resolve()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("KUKA_payload_dataset.zip"))
    parser.add_argument("--mode", choices=["all", "paper", "recordings", "study", "ablation",
                                           "recording-ablation", "optimized-gpr"],
                        default="all")
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    raw = load_archive(args.archive)
    records, cycles, windows = feature_tables(raw)
    verify_cycle_table(cycles)
    output = args.output_dir or (Path.home() / 'Desktop' / 'IDA_results'
                                 if args.mode == 'all' else None)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    if args.mode == 'all':
        if args.model or args.scenario:
            parser.error('Use --mode recordings for selected models or scenarios')
        run_all(raw, records, cycles, windows, output, args.device)
    elif args.mode == "paper":
        result = paper_mlp(records)
        print("Recording-level check; libraries and preprocessing differ from the article.")
        print(result.to_string(index=False))
        if output is not None:
            result.to_csv(output / "paper_recording_mlp.csv", index=False)
    elif args.mode == "recordings":
        predictions, scores = evaluate_recordings(
            raw, records, args.model or MODELS,
            set(args.scenario) if args.scenario else None, args.device)
        print(scores.to_string(index=False))
        if output is not None:
            predictions.to_csv(output / "recording_predictions.csv", index=False)
            scores.to_csv(output / "recording_metrics.csv", index=False)
    elif args.mode == "study":
        predictions, scores = evaluate(cycles, windows, args.model or MODELS,
                                       set(args.scenario) if args.scenario else None,
                                       args.device)
        print(scores.to_string(index=False))
        if output is not None:
            predictions.to_csv(output / "cycle_predictions.csv", index=False)
            scores.to_csv(output / "cycle_metrics.csv", index=False)
        if set(scores[scores.scenario == "mixed_source"].model) == set(MODELS):
            summary, pairs, intervals = paired_recording_tests(predictions)
            print(summary)
            if output is not None:
                (output / "recording_tests.json").write_text(json.dumps(summary, indent=2))
                pairs.to_csv(output / "wilcoxon_holm.csv", index=False)
                intervals.to_csv(output / "recording_bootstrap.csv", index=False)
    elif args.mode in {"ablation", "recording-ablation"}:
        analysis_table = cycles if args.mode == "ablation" else records.copy()
        if args.mode == "recording-ablation":
            analysis_table["nominal_level"] = analysis_table.groupby("robot").mass_g.transform(
                lambda values: values.rank(method="dense").astype(int))
        scores, predictions = motor_ablation(
            analysis_table, set(args.scenario) if args.scenario else None)
        print(scores.to_string(index=False))
        if output is not None:
            scores.to_csv(output / "motor_ablation.csv", index=False)
            predictions.to_csv(output / "motor_predictions.csv", index=False)
        if "mixed_source" in set(scores.scenario):
            tests = motor_paired_tests(predictions)
            print(tests.to_string(index=False))
            if output is not None:
                tests.to_csv(output / "motor_paired_tests.csv", index=False)
    else:
        rows = []
        selected = set(args.scenario) if args.scenario else {"mixed_source", "unseen_mixed"}
        for scenario, fold, train_mask, test_mask, _ in outer_splits(cycles):
            if scenario in selected:
                train, test = cycles.loc[train_mask], cycles.loc[test_mask]
                pred, lo, hi = fit_optimized_gpr(train, test)
                coverage = float(((test.mass_g >= lo) & (test.mass_g <= hi)).mean())
                rows.append({"scenario": scenario, "fold": fold,
                             "coverage_95": coverage,
                             **gram_metrics(test.mass_g, pred)})
        result = pd.DataFrame(rows)
        print(result.to_string(index=False))
        if output is not None:
            result.to_csv(output / "optimized_gpr.csv", index=False)


if __name__ == "__main__":
    main()
