# Dataset and Configuration Guide

## 1. Datasets

### Primary Dataset (Kaggle)
- **Bubble Patch Dataset (`zalcode/bubble-answer-dataset`)**: `656` cropped bubble images across `train/`, `valid/`, and `test/` splits with `_classes.csv` labels (`default`, `filled`, `crossed`, `invalid`). Used in Phase 3 for training and evaluating the RBF-SVM and lightweight PyTorch CNN comparison baselines.
- **Full Scanned OMR Sheets (`rafay5555/omr-image-dataset`)**: `49` real scanned 20-question (`i..xx`, `A–D`) OMR pages (`data/raw/kaggle/omr_sheets/`), including rotated landscape scans and harsh lighting/shadow variations.

### Cross-Dataset Validation Set (`Udayraj123/OMRChecker`)
- **Source**: `https://github.com/Udayraj123/OMRChecker` (`samples/`).
- **Local Path**: `data/raw/omrchecker/samples/` (`38` images across multiple layouts, including tilted mobile camera captures like `sample4/IMG_20201116_143512.jpg` with bullseye fiducial markers and multi-marked questions).

### Verified Sheet Ground Truths (`data/ground_truth/`)
- `data/ground_truth/kaggle_omr_10sheets_gt.json`: Transcribed ground-truth responses for `10` diverse `rafay5555/omr-image-dataset` scans (`Page1`, `Page2`, `Page4`, `Page8`, `Page10`, `Page14`, `Page20`, `Page27`, `Page35`, `Page45` — `200` questions / `800` bubbles), including creased, faint-pencil, multi-marked, crossed-out, and shadow-split examples.
- `data/ground_truth/omrchecker_sample4_gt.json`: Verified ground-truth labels for all `3` real mobile camera sheets in `Udayraj123/OMRChecker/samples/sample4` (`33` questions / `132` bubbles).

### Acquisition and Manifest
```powershell
python scripts/download_dataset.py
```
This populates `data/raw/`, writes `data/ground_truth/dataset_manifest.json` (image dimensions, color modes, byte counts), and generates `data/ground_truth/omrchecker_code_to_rollno.csv`.

---

## 2. JSON and CSV Configuration Reference

All configs are validated by Pydantic v2 (`src/omr_eval/config.py`) with JSON Schemas exported to `configs/schemas/`.

### `TemplateConfig` (`configs/default_template.json`, `configs/kaggle_omr_20q_template.json`, `configs/omrchecker_sample4_template.json`)
- `canonical_width`, `canonical_height`: Target aligned pixel dimensions.
- `fiducials`: `enabled`, `quadrant_search_fraction`, area/aspect bounds, optional `target_box` (canonical rectangle spanned by the 4 fiducial centroids), `fallback_to_page_contour`, `fallback_to_hough_deskew`.
- `code_region`: `mode` (`"bubble_grid" | "qr" | "barcode" | "auto"`), normalized `box`, optional `qr_box`, `num_columns`, `rows_per_column`, `alphabet`, `column_major`, `bubble_radius_ratio`, `code_prefix`.
- `set_region`: `source` (`"bubble" | "code_mapping" | "default"`), `sets` (default `["A", "B", "C", "D"]`), `default_set`, normalized `box`, `orientation`.
- `question_blocks`: Non-overlapping MCQ blocks with `start_question`, `num_questions`, `options`, normalized `box`, `bubble_radius_ratio`, and `orientation`.

### `AnswerKeyConfig` (`configs/default_answer_key.json`)
Defines multiple question paper sets (default 4 sets: `A`, `B`, `C`, `D`), `default_set`, `dropped_questions`, and `bonus_questions`.

### `ScoringConfig` (`configs/default_scoring.json`)
- `correct_marks`: Marks added for correct answers (default `4.0`).
- `negative_marks`: Signed deduction for wrong answers, enforced `<= 0.0` (default `-1.0`).
- `unattempted_marks`: Score for blank rows (default `0.0`).
- `multi_marked_marks`: Score for multi-marked rows (default `0.0`).
- `dropped_policy`: `"award_all"` or `"ignore"`.
- `bonus_marks`: Marks awarded for `bonus_questions`.

### `DIPParamsConfig` (`configs/default_dip_params.json`)
Controls denoising, morphological illumination correction (`illumination_norm: true`, `illumination_kernel_factor: 2.8`), registration/lattice toggles (`enable_registration: true`, `enable_hybrid_refinement: true`, `enable_lattice_recovery: true`), adaptive binarization (`adaptive_method: "gaussian"`, `adaptive_block_size: 51`, `adaptive_c: 18.0`), inner mask shrink (`0.65`), annular background ratios (`1.15–1.45`), feature weights (`0.15` fill ratio / `0.85` intensity drop), and dual-threshold boundaries (`t_low: 0.22`, `t_mid: 0.29`, `t_high: 0.35`, `delta_margin: 0.10`, `delta_faint: 0.20`).

### `CodeMappingTable` (`configs/sample_code_to_rollno.csv`)
Maps decoded sheet identifiers to candidate records (`sheet_code,roll_no,candidate_name,booklet_set`).
