"""Run the project study using the existing src/ and scripts/ layout.

Examples:
    PYTHONPATH=src python scripts/run_final_study.py --mode paper
    PYTHONPATH=src python scripts/run_final_study.py --mode study --model OLS
    PYTHONPATH=src python scripts/run_final_study.py --mode study --output-dir /tmp/ida-results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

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
    verify_cycle_table,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("KUKA_payload_dataset.zip"))
    parser.add_argument("--mode", choices=["paper", "recordings", "study", "ablation",
                                           "recording-ablation", "optimized-gpr"],
                        default="paper")
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    raw = load_archive(args.archive)
    records, cycles, windows = feature_tables(raw)
    verify_cycle_table(cycles)
    output = args.output_dir
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    if args.mode == "paper":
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
