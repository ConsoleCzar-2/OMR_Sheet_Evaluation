# OMR Sheet Evaluation System — Technical Report

**Course:** Digital Image Processing (7th Semester, Department of CST, IIEST Shibpur)  
**Deliverable:** Assumptions, Implemented Algorithm, and Quantitative Performance Analysis

---

## Executive Summary

This report documents an end-to-end Optical Mark Recognition (OMR) evaluation system that ingests scanned or mobile-photographed OMR sheets, resolves candidate roll numbers indirectly from embedded sheet identifiers (`bubble_grid`, `QR`, or `1D barcode`) via a roster CSV, evaluates multi-set (`A..D`) answer keys under configurable marking policies, and triages anomalous sheets without discarding graded answers.

Evaluated without training on unseen real scanned Kaggle sheets (`200` questions across `10` visually ground-truthed pages), the classical DIP pipeline achieves **`95.50%` question exact-match accuracy** (`0.9730` Bubble F1, `188.4 ms/sheet` CPU latency), closely matching a trained scale-augmented PyTorch `TinyOMRCNN` (`96.50%`, `0.9766` Bubble F1) while far outperforming global HOG/PCA `RBF-SVM` (`12.00%`). On framed mobile captures (`OMRChecker/sample4`), canonical geometric stress tests (`±12°` skew, `0.12` perspective tilt, heavy shadow, faint `alpha = 0.28` shading), and `24` embedded-code triage tests (`VERIFIED`, `UNMAPPED_CODE`, `AMBIGUOUS_ID`, `UNREADABLE_CODE`), the pipeline attains **`100.00%` accuracy**.

---

## 1. System Overview

```mermaid
flowchart LR
    A["Input Sheet"] --> B["01. Orientation and Illum Norm"]
    B --> C["02. 3-Tier Perspective Alignment"]
    C --> D["03. Code ROI -> Roll Lookup"]
    C --> E["04. Set Bubble A..D"]
    C --> F["05. Lattice + Ring-Eroded Scoring"]
    D --> G["06. Grading & Review Triage"]
    E --> G
    F --> G
    G --> H["Scorecards, Flags & Annotated PNG"]
```

---

## 2. Operating Assumptions

| Category | Explicit Assumption | Handling When Violated |
| :--- | :--- | :--- |
| **Input Capture** | Standard image formats (`JPG`, `PNG`, `BMP`, `TIFF`) capturing the full question grid with reasonable DPI (downsampled if > `1.25 * canonical_dim`). | Severe out-of-frame cropping triggers `ALIGNMENT_LOW_CONFIDENCE` for operator review. |
| **Orientation & Skew** | Sheets are within `90°` step orientation plus continuous tilt up to `±12°` (or page contours visible on a contrasting desk). | `90°` portrait/landscape swaps are resolved automatically via bubble-region contour density. |
| **Photometric Field** | Shadows and lighting gradients vary spatially slower than `2.8x` bubble diameter (`k = 2.8 * d_bubble`). | High-frequency stains overlapping a single bubble are bounded by row-relative scoring and multi-mark detection. |
| **Layout Declarability** | Sheet ROIs (optional corner fiducials in `0.24` quadrants, code ROI, set ROI, question blocks) follow a declared `template.json`. | Unframed borderless scans with zoom/crop drift are recovered via 2D affine contour lattice fitting. |
| **Mark Semantics** | Filled marks darken the inner core (`0.65 R`) relative to surrounding paper (`[1.15 R, 1.45 R]`), unlike thin printed option letters (`A/B/C/D`). | Faint strokes in `[T_low, T_high)` are recovered if distinct; marginal erasures trigger `MULTI_MARKED` or `LOW_CONTRAST_MARKS`. |
| **Code Indirection** | Sheets carry a decodable bubble-ID grid, QR, or 1D barcode mapped via `code_to_rollno.csv`. | Decoding/lookup failures (`UNMAPPED_CODE`, `AMBIGUOUS_ID`, `UNREADABLE_CODE`) **preserve grading** and populate `review_queue.csv`. |

---

## 3. Algorithm Implemented

### 3.1 Preprocessing & Illumination Normalization (`preprocessing.py`)
1. **Orientation & Resolution Normalization**: EXIF metadata is applied first. If aspect ratio opposes `template.json` (`canonical_height` vs. `canonical_width`), both `90°` CW and CCW rotations are scored by counting circular contours inside expected question ROIs (`_score_question_region_ink`), selecting the true upright orientation. Multi-megapixel captures exceeding `1.10 * (1.25 * max_canonical_dim)` are area-downsampled (`cv2.INTER_AREA`).
2. **Noise Reduction & Morphological Shading Removal**: After Gaussian smoothing (`k = 3`), uneven illumination is estimated at `0.25x` scale using morphological closing with an elliptical structuring element $K$ of diameter $k \approx 2.8 \cdot d_{\text{bubble}}$:
   $$B(x, y) = \operatorname{resize}_{4\times}\!\big((I_{\downarrow 4} \bullet K_{\downarrow 4})(x, y)\big), \qquad \hat{I}(x, y) = \operatorname{clip}\!\left(255 \cdot \frac{I(x, y)}{\max(B(x, y), 1)}, \; 0, \; 255\right)$$
   All downstream DIP recognition runs strictly on warped $\hat{I}(x,y)$ (`aligned_gray`), while the oriented color frame is warped separately into `aligned_bgr` for legible human inspection.

### 3.2 Three-Tier Geometric Registration (`registration.py`)
1. **Tier 1 — Corner Fiducials (`fiducials.enabled = true`)**: Each corner search quadrant (`quadrant_search_fraction = 0.24`) is Otsu-thresholded; candidate black markers are scored by hierarchy nesting, squareness ($0.45 \le w/h \le 2.2$), fill solidity ($\ge 0.45$), and Euclidean proximity to the image corner, then refined by a 4-point homography (`cv2.getPerspectiveTransform`) whenever the warped convex area $\ge 25\%$ of the image.
2. **Tier 2 — Page-Border Contour Fallback**: On fiducial-free mobile photos over darker backgrounds, Canny edges + dilation extract the largest convex quad ($\ge 12\%$ area) for perspective rectification (or axis-aligned bounding recovery if one border edge is clipped).
3. **Tier 3 — Hough-Line Affine Deskew Fallback**: For borderless flatbed feeder scans (e.g., Kaggle scans), probabilistic Hough lines (`minLineLength = 0.14 * min(W, H)`) estimate the dominant angle $\theta \in [-18^\circ, +18^\circ]$ via weighted median, rotating around the frame center. If both markers and edges lack confidence ($< 0.60$), `ALIGNMENT_LOW_CONFIDENCE` is raised.

### 3.3 Hybrid Localization & 2D Affine Lattice Recovery (`bubble_classifier.py`)
Borderless scans exhibit global scale and crop offsets beyond fixed template boxes.
1. **Adaptive Segmentation**: Grayscale ROI patches are binarized via Gaussian adaptive thresholding (`blockSize = 51`, `C = 18.0`).
2. **2D Affine Contour Lattice Discovery**: When fiducial/page-quad alignment is absent, circular bubble candidates inside the sheet's question area are extracted and projected into `N_opt` column clusters and `N_q` row bins via median quantization; weighted least-squares fits linear column spacing $(s_x, t_x)$ and row spacing $(s_y, t_y)$, followed by per-row local `Y`-median snapping (`_refine_row_ys_locally`).
3. **Bounded Hybrid Refinement**: Around each predicted center $(c_x, c_y)$, 1D vertical projection sums estimate residual global translation $(\Delta x, \Delta y)$, and points within $0.65 R$ snap to detected circle centroids.

### 3.4 Ring-Eroded Annular Scoring & Dual-Threshold Hysteresis (`bubble_classifier.py`)
To ignore printed bubble rings and interior option text (`A/B/C/D`):
1. **Inner Core & Annular Sampling**: Pixels inside $r_{\text{in}} = 0.65 R$ form the core mask $M_{\text{in}}$, and pixels inside $[1.15 R, 1.45 R]$ form the local paper annulus $M_{\text{ann}}$:
   $$f = \operatorname{mean}\!\big(\mathbf{1}_{B_{\text{roi}} > 0}[M_{\text{in}}]\big), \qquad I_{\text{core}} = P_{80}(I_{\text{roi}}[M_{\text{in}}]), \qquad I_{\text{paper}} = P_{75}(I_{\text{roi}}[M_{\text{ann}}])$$
   Using $P_{80}$ inside the core filters out thin printed characters (`A/B/C/D`), while $P_{75}$ in the outer ring prevents adjacent printed rules from darkening the local white reference.
2. **Contrast & Weighted Decision Score**:
   $$\Delta I = \operatorname{clip}\!\left(\frac{I_{\text{paper}} - I_{\text{core}}}{\max(I_{\text{paper}}, 1)}, \; 0, \; 1\right), \qquad S_k = \frac{0.15 \, f + 0.85 \, \Delta I}{1.0}$$
3. **Row-Wise Dual-Threshold Classification**: Ordering candidates in a row as $S_{(1)} \ge S_{(2)} \ge \dots$:
   - If $S_{(1)} < T_{\text{low}}$ (`0.22`): `UNATTEMPTED`.
   - If $S_{(1)} \ge T_{\text{mid}}$ (`0.29`) and $S_{(2)} \ge T_{\text{mid}}$, or ($S_{(1)} \ge T_{\text{high}}$ and $S_{(1)} - S_{(2)} < \Delta_{\text{margin}}$ with $S_{(2)} \ge 0.85 \, T_{\text{low}}$): `MULTI_MARKED`.
   - If $S_{(1)} \ge T_{\text{high}}$ (`0.35`): crisp `MARKED`.
   - If $T_{\text{low}} \le S_{(1)} < T_{\text{high}}$ and $S_{(1)} - S_{(2)} \ge \Delta_{\text{faint}}$ (`0.20`): faint `MARKED` with `LOW_CONTRAST_MARKS` flag.

### 3.5 Embedded Code Indirection & Scoring Engine (`code_mapper.py`, `evaluator.py`)
- **`qr` / `barcode` Mode**: Crops `code_region.qr_box` (upscaling small codes $< 180\text{ px}$ `2x` bicubically) and runs `cv2.QRCodeDetector` + `pyzbar` (`QRCODE`, `CODE128`, `CODE39`, `EAN13`).
- **`bubble_grid` Mode**: Evaluates column-wise digits (`0..9`), prefixing `code_prefix` (`C`). Blank columns raise `UNREADABLE_CODE`; double-marked columns raise `AMBIGUOUS_ID`.
- **Roster Lookup & Grading**: Resolves `roll_no` via `CodeMappingTable`. Missing keys trigger `UNMAPPED_CODE`. All `1..N` responses are still scored against the selected `A..D` booklet key (`correct = +4.0`, `negative = -1.0`, `unattempted = 0.0`, `multi_marked = 0.0`, plus `dropped_questions` / `bonus_questions` overrides).

---

## 4. Machine Learning Comparison Baselines (`ml_baseline.py`)

To benchmark Classical DIP against learned models, two baselines were trained strictly on the Kaggle isolated bubble patch split (`zalcode/bubble-answer-dataset`: `489` train / `128` valid / `39` test patches, standardized to `28x28` after median denoise and Roboflow border trimming):
1. **Scaled `RBF-SVM`**: Normalized pixels + radial ring statistics + `HOG` features (`orientations=6`, `7x7` cells), `StandardScaler`, `PCA(n_components=48)`, `SVC(kernel="rbf", C=6.0, class_weight="balanced")`.
2. **`TinyOMRCNN`**: 3-block `Conv2d` (`1->16->32->64`) with `BatchNorm`, `ReLU`, `MaxPool2d`, global average pooling (`AdaptiveAvgPool2d`), and linear classifier, trained with scale jitter (`0.78–1.22`) and morphological stroke-width augmentation.
3. **Zero-Shot Full-Sheet Calibration**: Patch classifiers crop registered bubbles at `1.65 * r` and subtract each row's minimum filled probability (`score_i = p_i - min_j p_j`) before row-wise decision logic.

---

## 5. Quantitative Performance Analysis

### 5.1 Four-Stage DIP Pipeline Ablation Study

| Configuration | Synthetic Stress Q-Acc | Synthetic Bubble F1 | Kaggle Real (10 Sheets) Q-Acc | Kaggle Bubble F1 | Kaggle TP / FP / FN / TN |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A: Baseline (Raw Otsu, Fixed Box)` | `20.00%` | `0.3810` | `31.00%` | `0.3448` | `45 / 46 / 125 / 584` |
| `B: + Illumination Norm` | `22.50%` | `0.3046` | `21.50%` | `0.3364` | `54 / 97 / 116 / 533` |
| `C: + Geometric Registration` | `98.33%` | `0.9916` | `22.50%` | `0.3087` | `48 / 93 / 122 / 537` |
| **`D: Full DIP (Lattice + Ring + Dual-Thresh)`** | **`100.00%`** | **`1.0000`** | **`95.50%`** | **`0.9730`** | **`162 / 1 / 8 / 629`** |

![DIP Ablation Comparison](figures/ablation_comparison.png)

- Registration alone (`C`) resolves fiducial synthetic tilts/keystones (`22.5%` -> `98.3%`), whereas unframed feeder scans require 2D affine lattice recovery (`D`) to overcome global crop/zoom drift, raising real Kaggle exact question accuracy by **`+64.5` percentage points** (`31.0%` -> **`95.50%`**, `191/200` exact questions, only `1` FP and `8` FN out of `800` bubbles).

### 5.2 Classical DIP vs. RBF-SVM vs. TinyOMRCNN

#### Patch Classification Test Split (`zalcode/bubble-answer-dataset`, `n = 39` 4-class / `n = 16` binary)
- **4-Class (`default`, `filled`, `crossed`, `invalid`)**: `RBF-SVM` achieves `92.31%` accuracy (`0.9200` Macro F1, `0.43 ms/patch`); `TinyOMRCNN` achieves **`100.00%`** (`1.0000` Macro F1, `0.19 ms/patch`).
- **Binary (`default` vs. `filled`)**: `Classical DIP` (isolated `28x28` crops lacking sheet context) scores `68.75%` (`0.6761` F1); `RBF-SVM` scores `93.75%` (`0.9373` F1); `TinyOMRCNN` scores **`100.00%`** (`1.0000` F1).

#### Full-Sheet Cross-Dataset Zero-Shot Evaluation

| Benchmark Dataset | Model | Question Exact Acc | Bubble F1 | Mean Time (`ms/sheet`) |
| :--- | :--- | :---: | :---: | :---: |
| **Kaggle Real (`10` Sheets / `200` Qs)** | `Classical DIP` | `95.50%` | `0.9730` | **`188.36`** |
| **Kaggle Real (`10` Sheets / `200` Qs)** | `RBF-SVM (Zero-Shot)` | `12.00%` | `0.1261` | `197.38` |
| **Kaggle Real (`10` Sheets / `200` Qs)** | `TinyOMRCNN (Zero-Shot)` | **`96.50%`** | **`0.9766`** | `209.46` |
| **`OMRChecker/sample4` (Framed Capture)** | `Classical DIP` / `SVM` / `CNN` | **`100.00%`** | **`1.0000`** | `188.8` / `208.3` / `217.6` |
| **`OMRChecker/sample4` (All `3` Captures)** | `Classical DIP` / `SVM` / `CNN` | `36.36%` / `36.36%` / `39.39%` | `0.490` / `0.511` / `0.500` | `314.7` / `429.6` / `386.4` |

![Model Comparison](figures/model_comparison_bar.png)
![Confusion Matrices](figures/confusion_matrices_models.png)
![TinyOMRCNN Training Curves](figures/cnn_training_curves.png)

### 5.3 Five-Axis Stress Tests & Embedded Code Triage

- **Rotation & Perspective**: Both `Full DIP` and `TinyOMRCNN` maintain **`100.0%`** Question Accuracy up to `12°` skew and `0.12` keystone shift (`Baseline Otsu` drops to `15.0%` at `3°` skew and `5.0%` at `0.12` keystone). Beyond `12°` (`15°` unpadded tilt), corner fiducials clip the `0.24` search quadrant.
- **Photometric Perturbations**: `Full DIP` holds **`100.0%`** across shadow drops (`0.0..0.8`), Gaussian noise ($\sigma = 0..40$), and light marks down to `alpha = 0.28` (`TinyOMRCNN` reaches `alpha = 0.20`).
- **Embedded Code Audit (`24` Sheets — Bubble Grid, QR, & Adversarial Failures)**: Achieved **`100.0%` valid ID decode (`17/17`), `100.0%` roll lookup & triage accuracy (`24/24`), `100.0%` flag match (`UNMAPPED_CODE`, `AMBIGUOUS_ID`, `UNREADABLE_CODE`), and `100.0%` preserved grading accuracy**.

![Stress Test Curves](figures/stress_test_curves.png)

### 5.4 CPU Stage Runtime Profiling

| Batch Suite | Sheets | Preproc (`ms`) | Register (`ms`) | Code Map (`ms`) | Classify (`ms`) | Total Mean (`ms`) | p95 (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Kaggle Real Scans | `49` | `39.47` | `30.53` | `0.01` | `86.33` | **`160.65`** | `186.12` |
| `OMRChecker/sample4` Mobile | `3` | `121.05` | `147.02` | `0.01` | `22.43` | **`293.78`** | `401.29` |
| Canonical `20Q` + Bubble ID | `12` | `30.83` | `17.09` | `132.42` | `52.43` | **`238.01`** | `268.78` |

![Stage Runtime Breakdown](figures/runtime_breakdown.png)

---

## 6. Failure Analysis & Human Review Queue

![Diagnostic and Review Gallery](figures/failure_and_review_gallery.png)

1. **Distant Dark-Desk Mobile Captures (`OMRChecker/sample4`, `2` of `3` shots)**: When the sheet occupies a small fraction of a dark desk with low corner contrast, Tier 2 quad approximation mis-orders a clipped corner, dropping `all-3` accuracy from `100.0%` (framed shot) to `36.36%`. Crucially, registration confidence drops below `0.60`, automatically emitting `ALIGNMENT_LOW_CONFIDENCE` into `review_queue.csv` so unaligned mobile shots are never silently misgraded.
2. **Hollow Pen Loops on Dense Feeder Scans**: On Kaggle sheets where candidates circled rather than filled bubbles (`Page4`, `Page14`, `Page35`), internal annular intensity leaves a light core center, causing `8` false negatives out of `800` bubbles (`95.29%` recall, `99.39%` precision). Using a `TinyOMRCNN` head improves recall to `98.24%` (`96.50%` Q-Acc) at only `+21 ms/sheet`.
3. **Anonymous Code Faults**: Unmapped, blank, or multi-marked ID sheets are never discarded; answer scoring completes deterministically and sheets are routed to `review_queue.csv` with clear root-cause flags (`UNMAPPED_CODE`, `AMBIGUOUS_ID`, `UNREADABLE_CODE`).

---

## 7. Conclusion & Reproducibility

Classical DIP (`morphological illumination normalization + 3-tier registration + 2D affine contour lattice + ring-eroded annular contrast + dual-threshold scoring`) provides a fast (`160–188 ms/sheet`), transparent, training-free engine matching lightweight CNN accuracy (`95.5%` vs `96.5%`) on real feeder scans and attaining `100.0%` on framed sheets and embedded-code triage.

```powershell
# Run full benchmark suite & regenerate all 7 report figures
python scripts/run_benchmarks.py --out docs/figures --skip-train

# Run automated unit, CLI, and FastAPI integration tests (24/24)
pytest -v
```
