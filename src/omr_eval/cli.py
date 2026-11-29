"""Strict JSON-configured CLI entry point for batch OMR sheet evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from omr_eval.benchmark import run_full_benchmark_suite
from omr_eval.config import (
    AnswerKeyConfig,
    CodeMappingTable,
    DIPParamsConfig,
    ScoringConfig,
    TemplateConfig,
    load_code_mapping,
    load_json_config,
)
from omr_eval.pipeline import evaluate_batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omr_eval.cli",
        description="OMR Sheet Evaluation System (strict JSON-configured CLI).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_cmd = subparsers.add_parser(
        "evaluate", help="Evaluate a single scanned OMR sheet or a folder of sheets."
    )
    eval_cmd.add_argument("--input", required=True, help="Path to an OMR image or directory.")
    eval_cmd.add_argument("--template", required=True, help="Path to template JSON config.")
    eval_cmd.add_argument("--key", required=True, help="Path to answer_key JSON config.")
    eval_cmd.add_argument("--scoring", required=True, help="Path to scoring JSON config.")
    eval_cmd.add_argument(
        "--mapping",
        required=False,
        default=None,
        help="Optional path to code_to_rollno CSV or JSON table.",
    )
    eval_cmd.add_argument(
        "--dip-params",
        required=False,
        default=None,
        help="Optional path to DIP parameters JSON config.",
    )
    eval_cmd.add_argument(
        "--out",
        required=False,
        default="outputs/cli_run",
        help="Output directory for scorecards, review queue, and annotated images.",
    )
    eval_cmd.add_argument(
        "--save-stages",
        action="store_true",
        help="Export intermediate DIP stage PNGs for each evaluated sheet.",
    )

    bench_cmd = subparsers.add_parser(
        "benchmark",
        help="Train/load ML & CNN baselines, run ablation/stress benchmarks, and export charts.",
    )
    bench_cmd.add_argument(
        "--out",
        required=False,
        default="docs/figures",
        help="Output directory for generated Matplotlib/Seaborn figures.",
    )
    bench_cmd.add_argument(
        "--summary-out",
        required=False,
        default="outputs/benchmarks/benchmark_summary.json",
        help="Path to write JSON benchmark summary.",
    )
    bench_cmd.add_argument(
        "--models-dir",
        required=False,
        default="models",
        help="Directory to load/save trained SVM and PyTorch CNN checkpoints.",
    )
    bench_cmd.add_argument(
        "--skip-train",
        action="store_true",
        help="Reuse existing model checkpoints in --models-dir if present.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "evaluate":
        template = load_json_config(args.template, TemplateConfig)
        answer_key = load_json_config(args.key, AnswerKeyConfig)
        scoring = load_json_config(args.scoring, ScoringConfig)
        dip_params = (
            load_json_config(args.dip_params, DIPParamsConfig)
            if args.dip_params
            else DIPParamsConfig()
        )
        mapping: Optional[CodeMappingTable] = (
            load_code_mapping(args.mapping) if args.mapping else None
        )

        outputs = evaluate_batch(
            input_path=args.input,
            template=template,
            answer_key=answer_key,
            scoring=scoring,
            mapping_table=mapping,
            dip_params=dip_params,
            out_dir=args.out,
            save_stages=args.save_stages,
        )

        flagged = sum(1 for o in outputs if o.evaluation.review_required)
        avg_ms = sum(o.stage_timings_ms.get("total_ms", 0.0) for o in outputs) / max(len(outputs), 1)
        print(f"Evaluated {len(outputs)} sheet(s) -> {Path(args.out).resolve()}")
        print(f"Flagged for review: {flagged}/{len(outputs)} | Avg time: {avg_ms:.1f} ms/sheet")
        for o in outputs:
            ev = o.evaluation
            print(
                f"  - {ev.sheet_id}: code={ev.code_result.raw_code or 'NONE'} "
                f"roll={ev.code_result.roll_no or 'UNMAPPED'} "
                f"set={ev.booklet_set} score={ev.total_score}/{ev.max_possible_score} "
                f"flags={ev.flags}"
            )
        return 0

    if args.command == "benchmark":
        summary = run_full_benchmark_suite(
            figures_dir=args.out,
            summary_out=args.summary_out,
            models_dir=args.models_dir,
            skip_train=args.skip_train,
        )
        print(f"Benchmark summary saved -> {Path(args.summary_out).resolve()}")
        print(f"Generated {len(summary['figures'])} figure(s) -> {Path(args.out).resolve()}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
