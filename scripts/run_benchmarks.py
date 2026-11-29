"""Run complete Phase 3 ML/CNN training, DIP ablations, stress tests, profiling, and figure exports."""

from __future__ import annotations

import argparse
from pathlib import Path

from omr_eval.benchmark import run_full_benchmark_suite


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full OMR DIP vs ML/CNN benchmark suite.")
    parser.add_argument("--out", default="docs/figures", help="Directory to export PNG figures.")
    parser.add_argument(
        "--summary-out",
        default="outputs/benchmarks/benchmark_summary.json",
        help="Path to write full benchmark JSON report.",
    )
    parser.add_argument("--models-dir", default="models", help="Model checkpoint directory.")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Load cached SVM/CNN checkpoints from --models-dir if already present.",
    )
    args = parser.parse_args()

    summary = run_full_benchmark_suite(
        figures_dir=args.out,
        summary_out=args.summary_out,
        models_dir=args.models_dir,
        skip_train=args.skip_train,
    )

    print("\n=== Kaggle Bubble Patch Test (4-Class: default, filled, crossed, invalid) ===")
    for m in summary["ml_baselines"]["patch_test_4class"]:
        print(
            f"  {m['model_name']:14s} | Acc={m['accuracy']:.4f} | MacroF1={m['macro_f1']:.4f} | "
            f"{m['latency_ms_per_patch']:.4f} ms/patch"
        )

    print("\n=== Kaggle Bubble Patch Binary Test (default vs filled) ===")
    for m in summary["ml_baselines"]["patch_test_binary"]:
        print(
            f"  {m['model_name']:14s} | Acc={m['accuracy']:.4f} | MacroF1={m['macro_f1']:.4f} | "
            f"MarkedF1={m['positive_f1']:.4f} | {m['latency_ms_per_patch']:.4f} ms/patch"
        )

    print("\n=== Ablation Study (Synthetic Stress / Kaggle 10 Real Sheets) ===")
    for row in summary["ablation"]:
        ss = row["synthetic_stress"]
        kr = row["kaggle_10sheets_real"]
        print(
            f"  {row['config']:48s} | Synth Q-Acc={ss['question_exact_accuracy']:.4f} (F1={ss['bubble_f1']:.4f}) | "
            f"Kaggle Q-Acc={kr['question_exact_accuracy']:.4f} (F1={kr['bubble_f1']:.4f})"
        )

    print("\n=== Cross-Dataset Real Sheet Comparison (Zero-Shot ML/CNN) ===")
    for ds_key in ("kaggle_real_10sheets", "omrchecker_sample4_framed", "omrchecker_sample4_all3"):
        print(f"  [{ds_key}]")
        for r in summary["cross_dataset_comparison"][ds_key]:
            print(
                f"    {r['model']:22s} | Q-Acc={r['question_exact_accuracy']:.4f} | "
                f"BubbleF1={r['bubble_f1']:.4f} | {r['mean_ms_per_sheet']:.1f} ms/sheet"
            )

    cb = summary["code_mapping_benchmark"]
    print(
        f"\n=== Embedded Code & Triage ({cb['total_sheets']} sheets) ===\n"
        f"  ID Decode={cb['valid_id_decode_accuracy']:.4f} | Roll/Triage={cb['roll_lookup_and_triage_accuracy']:.4f} | "
        f"Flags={cb['review_flag_accuracy']:.4f} | Preserved Grading={cb['preserved_answer_grading_accuracy']:.4f}"
    )

    print("\n=== Stage-Wise Runtime Profiling (Mean / p95 ms/sheet) ===")
    for name, block in summary["runtime_profiling"].items():
        tot = block["stages"]["total_ms"]
        print(f"  {name:28s} (n={block['count']:2d}): mean={tot['mean']:.1f} ms, p95={tot['p95']:.1f} ms")

    print(f"\nExported {len(summary['figures'])} figures to {Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
