# Datasets and Configuration Reference

## 1. Datasets

### Primary Training & Evaluation Dataset (Kaggle)
- **Bubble Patch Classification (`zalcode/bubble-answer-dataset`)**: Individual cropped bubble patches labeled by mark state (`default` [unmarked], `filled`, `crossed`, `invalid`). Used to train and evaluate the RBF-SVM and lightweight PyTorch CNN comparison baselines and calibrate bubble-level thresholds.
- **Full Scanned OMR Pages (`rafay5555/omr-image-dataset`)**: High-resolution scanned OMR document pages used for pipeline creation, alignment calibration, and end-to-end testing.
- **Local Directory**: `data/raw/kaggle/bubble_dataset/` and `data/raw/kaggle/omr_sheets/`.

### Cross-Dataset Validation Set (`Udayraj123/OMRChecker`)
- **Source**: `https://github.com/Udayraj123/OMRChecker` (`samples/` directory).
- **Local Directory**: `data/raw/omrchecker/samples/` (38 scanned/mobile-captured OMR images across multiple real layouts, including `sample1`, `sample3`, `sample4`, `sample5`, `sample6`, and `community/`).
- **Generated Mapping**: `data/ground_truth/omrchecker_code_to_rollno.csv` pairs sample sheets with deterministic `sheet_code -> roll_no` entries for end-to-end validation.

### Dataset Manifest
Running `python scripts/download_dataset.py` writes `data/ground_truth/dataset_manifest.json` with counts and image metadata (`path`, `width`, `height`, `mode`, `bytes`).

---

## 2. Configuration Files (`configs/`)

All configurations are validated by Pydantic v2 models in `src/omr_eval/config.py`, with exported JSON Schemas stored in `configs/schemas/`.

### `TemplateConfig` (`configs/default_template.json`)
Defines canonical geometry and ROI boxes in normalized coordinates (`[0.0, 1.0]`):
- `canonical_width`, `canonical_height`: Target pixel dimensions after perspective alignment.
- `fiducials`: Corner search fraction, area bounds, aspect-ratio bounds, and fallback flags (`fallback_to_page_contour`, `fallback_to_hough_deskew`).
- `code_region`: Supports `mode` in `{"bubble_grid", "qr", "barcode", "auto"}`, bounding box (`box`), optional separate `qr_box`, digit columns/rows, alphabet, and optional `code_prefix`.
- `set_region`: Booklet set identification (`A`, `B`, `C`, `D`) via `"bubble"`, `"code_mapping"`, or `"default"`.
- `question_blocks`: Non-overlapping MCQ blocks specifying `start_question`, `num_questions`, `options`, normalized `box`, `bubble_radius_ratio`, and `orientation`.

### `AnswerKeyConfig` (`configs/default_answer_key.json`)
- Supports multiple Question Paper Sets (default 4 sets: `A`, `B`, `C`, `D`).
- Includes `default_set`, `dropped_questions`, and `bonus_questions`.

### `ScoringConfig` (`configs/default_scoring.json`)
- `correct_marks` (default `4.0`)
- `negative_marks` (must be `<= 0.0`, default `-1.0`)
- `unattempted_marks` (default `0.0`)
- `multi_marked_marks` (default `0.0`)
- `dropped_policy` (`"award_all"` or `"ignore"`)
- `bonus_marks` (default `4.0`)

### `DIPParamsConfig` (`configs/default_dip_params.json`)
- Controls denoising (`gaussian`, `median`, `bilateral`, `none`), morphological illumination normalization (`illumination_kernel_factor`), adaptive binarization (`gaussian`, `mean`, `sauvola`, `otsu_block`), inner-mask ring erosion (`inner_mask_shrink: 0.72`), annular background ratios, and dual-threshold row decision boundaries (`t_low <= t_mid <= t_high`, `delta_margin`, `delta_faint`).

### `CodeMappingTable` (`configs/sample_code_to_rollno.csv`)
CSV columns: `sheet_code,roll_no,candidate_name,booklet_set`. Maps decoded sheet identifiers to candidate roll numbers.
