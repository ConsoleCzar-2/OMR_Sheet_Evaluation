# CLI and Output Reference

The command-line interface (`src/omr_eval/cli.py`) is strictly JSON/CSV-configured for reproducible batch grading.

---

## Command Usage

```powershell
python -m omr_eval.cli evaluate `
  --input <image_or_directory> `
  --template <template.json> `
  --key <answer_key.json> `
  --scoring <scoring.json> `
  [--mapping <code_to_rollno.csv_or_json>] `
  [--dip-params <dip_params.json>] `
  [--save-stages] `
  [--out <output_directory>]
```

### Arguments

| Flag | Required | Description |
| :--- | :--- | :--- |
| `--input` | Yes | Path to a single OMR image (`.jpg`, `.png`, `.bmp`, `.tif`) or a directory of images. |
| `--template` | Yes | Path to a validated `TemplateConfig` JSON file. |
| `--key` | Yes | Path to an `AnswerKeyConfig` JSON file. |
| `--scoring` | Yes | Path to a `ScoringConfig` JSON file. |
| `--mapping` | No | Path to `code_to_rollno` CSV or JSON table. |
| `--dip-params` | No | Path to `DIPParamsConfig` JSON (uses calibrated defaults if omitted). |
| `--save-stages` | No | Exports intermediate DIP stage images (`original`, `normalized`, `aligned`, `grid_overlay`, `binary_mask`, `annotated`). |
| `--out` | No | Output directory (defaults to `outputs/cli_run`). |

---

## `benchmark` Subcommand Usage

Trains or loads cached `RBF-SVM` and `TinyOMRCNN` baselines, executes the 4-config DIP ablation, 5-axis stress tests, embedded-code audit, and runtime profiling, and exports all 7 charts plus JSON/CSV reports:

```powershell
python -m omr_eval.cli benchmark `
  --out docs/figures `
  --summary-out outputs/benchmarks/benchmark_summary.json `
  --models-dir models `
  [--skip-train]
```

Or run the formatted benchmark summary script:

```powershell
python scripts/run_benchmarks.py --out docs/figures --summary-out outputs/benchmarks/benchmark_summary.json
```

---

## Generated Output Artifacts

Running `evaluate` writes the following files into `--out`:

| Output Path | Contents |
| :--- | :--- |
| `results.csv` | Candidate-level scorecard for every sheet (`sheet_id`, `embedded_code`, `code_status`, `roll_no`, `booklet_set`, `total_score`, `percentage`, `correct_count`, `wrong_count`, `unattempted_count`, `multi_marked_count`, `registration_method`, `skew_angle_deg`, `review_required`, `flags`, `total_ms`). |
| `review_queue.csv` | Filtered subset containing only sheets where `review_required == True` for human auditing. |
| `results.json` | Full structured results including stage timings (`ms`) and question-by-question outcomes. |
| `item_analysis.csv` | Aggregated per-question statistics (`correct`, `wrong`, `unattempted`, `multi_marked`, `accuracy_pct`). |
| `annotated/<sheet_id>_graded.png` | Graded sheet image with color-coded bubble overlays and diagnostic summary banner. |
| `stages/<sheet_id>/*.png` | Intermediate pipeline images (written only when `--save-stages` is passed). |

---

## Review Flag Taxonomy

| Flag | Trigger Condition | Grading Behavior |
| :--- | :--- | :--- |
| `UNMAPPED_CODE` | Sheet code decoded cleanly, but absent from `code_to_rollno`. | Graded normally; `review_required = True`. |
| `UNREADABLE_CODE` | QR/barcode unreadable or bubble ID column blank. | Graded normally; `review_required = True`. |
| `AMBIGUOUS_ID` | One or more bubble ID columns multi-marked. | Graded normally; `review_required = True`. |
| `AMBIGUOUS_SET` | Set bubble unreadable/multi-marked or invalid set mapping. | Falls back to `default_set`; `review_required = True`. |
| `ALIGNMENT_LOW_CONFIDENCE` | Fallback Hough deskew had high line-angle variance. | Graded normally; `review_required = True`. |
| `LOW_CONTRAST_MARKS` | Advisory flag when one or more marks fell in the faint `[t_low, t_high)` band. | Graded normally; `review_required = False` unless paired with a critical flag. |

---

## Annotated Sheet Color Legend

- **Green Circle**: Candidate marked the correct option.
- **Red Circle**: Candidate marked an incorrect option.
- **Blue Circle / Ring**: True answer key option (shown when candidate was wrong, unattempted, or multi-marked).
- **Orange Circle**: Multi-marked / ambiguous question options.
- **Header Banner**: Dark green when verified (`review_required = False`), dark red/amber when flagged (`review_required = True`).
