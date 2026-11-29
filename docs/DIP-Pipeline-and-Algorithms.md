# DIP Pipeline and Algorithms

This page documents the Digital Image Processing algorithms implemented across each stage of `src/omr_eval/`, along with the empirical observations from real Kaggle and `OMRChecker` sheets that motivated each design choice.

---

## 1. Preprocessing (`preprocessing.py`)

### 1.1 EXIF and Aspect-Ratio Auto-Orientation
Camera captures and mixed scanner exports frequently store 90-degree rotations either in EXIF metadata or as raw pixel buffers (e.g., `Page10.JPG` in `rafay5555/omr-image-dataset` is stored as `1936x1521` landscape).
1. `PIL.ImageOps.exif_transpose` normalizes EXIF orientation tags before converting to BGR.
2. If image aspect conflicts with `TemplateConfig` orientation (`canonical_height > canonical_width` vs. `w > 1.12 * h`), the image is rotated both `90° CW` and `90° CCW`.
3. Rather than raw ink density (which can be misled by large handwritten feedback boxes), `_score_question_region_ink` counts circular bubble-like contours inside `template.question_blocks` to select the upright orientation deterministically.
4. Multi-megapixel mobile photos exceeding `1.35x` the canonical canvas size (e.g., 13MP `OMRChecker/sample4` captures) are proportionally downsampled via `cv2.INTER_AREA` to `~1.25x` canonical resolution before denoising and registration, cutting mobile latency by ~46% (`546 ms -> 294 ms/sheet`).

### 1.2 Denoising and Fast Morphological Illumination Normalization
Uneven lighting and scanner shadows break global thresholding. To normalize reflectance:
1. Optional smoothing (`gaussian`, `median`, or `bilateral`, default `3x3` Gaussian).
2. Background estimation via morphological closing with an elliptical structuring element (`k ≈ 2.8 × bubble_diameter`). For high-resolution images (`min(h, w) >= 600`), closing is computed on a `0.25x` downsampled grayscale frame and bilinearly upsampled—reducing per-sheet illumination normalization latency from `>3.5 s` to `<80 ms` while producing a smoother illumination field.
3. Reflectance division:

$$I_{\text{norm}}(x, y) = \text{clip}\left(\frac{I_{\text{denoised}}(x, y)}{\max(B(x, y), 1)} \times 255,\; 0,\; 255\right)$$

---

## 2. 3-Tier Geometric Registration (`registration.py`)

Sheets are warped to canonical `(canonical_width, canonical_height)` coordinates using a deterministic cascade:

```mermaid
flowchart LR
    A["Normalized Grayscale"] --> B{"Tier 1: 4 Corner Fiducials Found?"}
    B -- "Yes" --> W1["Perspective Warp to Fiducial Target Box"]
    B -- "No" --> C{"Tier 2: 4-Point Page Contour Found?"}
    C -- "Yes" --> W2["Perspective Warp to Full Canvas"]
    C -- "No" --> D["Tier 3: Hough-Line Median Skew Affine Deskew + Resize"]
```

- **Tier 1 (Corner Fiducials)**: Searches four corner regions around `fiducials.target_box` (or default outer `3%` margins) for high-solidity square or true nested concentric bullseye contours (requiring grandchild contour depth `>= 2` so hollow/printed option bubbles or QR finder edges never steal fiducial priority), weights corner proximity heavily, validates convexity and spatial span (`>= 35%`), and applies `cv2.getPerspectiveTransform`.
- **Tier 2 (Outer Page Contour)**: When sheets lack corner fiducials or lie on a dark surface (e.g., `OMRChecker/sample4` mobile captures), Canny edges and Otsu bright-sheet masks extract the largest convex quadrilateral (`28%–98.5%` of image area) and warp it to the full canonical frame.
- **Tier 3 (Hough-Line Deskew)**: For borderless scans (`rafay5555/omr-image-dataset`), `cv2.HoughLinesP` aggregates horizontal and vertical segment angles folded into `[-20°, +20°]`, takes a length-weighted median skew angle, rotates the frame, and flags `ALIGNMENT_LOW_CONFIDENCE` if line spread is noisy.

---

## 3. Hybrid Bubble Localization and Mark Scoring (`bubble_classifier.py`)

### 3.1 Hybrid Grid Refinement and 2D Affine Lattice Recovery
Nominal grid centers `(cx, cy)` inside each `QuestionBlockSpec.box` are refined automatically using two complementary classical DIP mechanisms:
1. **Bounded 1D Projection Alignment**: Horizontal and vertical dark-pixel projections of the adaptive binary ROI are cross-correlated with synthetic Gaussian peaks at nominal coordinates. Shifts are strictly clamped (`<= 0.40 * cell_step`) to prevent periodic-grid row aliasing.
2. **Circular Contour Snapping**: Individual bubble centers snap within `0.65 * r` to nearby circular contours (`0.65 <= aspect <= 1.45`) to absorb local paper stretch.
3. **2D Affine Contour Lattice Recovery (for Borderless Zoom/Pan Scans)**: When a sheet could not be homography-warped by Tier 1 or Tier 2 (`hough_deskew` / `bypassed` and `enable_lattice_recovery=True`), `_discover_contour_lattice` searches an expanded margin (`±11%` width, `±10%` height) for circular contours, fits equidistant column X peaks and row Y progressions, validates `>= 55%` lattice node support, fits a least-squares 2D linear plane `(cx(r, c), cy(r, c))`, and applies a per-row median Y offset (`row_dy`) plus `0.65 * r` fine contour snapping to absorb residual barrel distortion at top/bottom rows.

### 3.2 Ring Erosion and 80th-Percentile Annular Intensity Drop
Real OMR sheets (both `OMRChecker/sample4` and `rafay5555/omr-image-dataset`) print option letters (`A`, `B`, `C`, `D`) directly inside empty circles. To separate printed glyphs from genuine pencil/pen shading:
1. **Adaptive Binarization + Morphological Opening**: Adaptive Gaussian thresholding (`blockSize >= 4.5 * r`, `C = 18.0`) followed by a `3x3` elliptical morphological opening (`r >= 8 px`) suppresses thin printed strokes while keeping solid marks intact.
2. **Inner-Mask Ring Erosion**: Evaluates pixels strictly inside `r_in = 0.65 * r`, completely excluding the dark printed outer ring.
3. **Annular Local Background**: Samples surrounding paper whiteness in `[1.15 * r, 1.45 * r]` using the 75th percentile (`P_paper`) so nearby borders/labels do not darken the background estimate.
4. **80th-Percentile Interior Drop**: Measures `P_80` inside the eroded inner mask. Unmarked bubbles with printed letters still retain bright paper pockets (`P_80 ≈ P_paper`), whereas shaded marks lower the entire interior distribution:

$$\text{intensity\_drop} = \text{clip}\left(\frac{P_{\text{paper}} - P_{80}(\text{inner})}{\max(P_{\text{paper}}, 1)},\; 0,\; 1\right)$$

$$\text{mark\_score} = 0.15 \cdot \text{fill\_ratio} + 0.85 \cdot \text{intensity\_drop}$$

### 3.3 Dual-Threshold Row-Relative Decision Logic
For each question row with bubble scores sorted descending ($s_1 \ge s_2 \ge \dots \ge s_k$):
- $s_1 < T_{\text{low}}$ (`0.22`): `UNATTEMPTED`.
- $(s_1 \ge T_{\text{high}} \land s_2 \ge T_{\text{high}})$ or $(s_2 \ge T_{\text{mid}} \land s_1 - s_2 < \Delta_{\text{margin}})$: `MULTI_MARKED`.
- $s_1 \ge T_{\text{high}}$ (`0.35`): `ANSWERED` (standard confidence).
- $T_{\text{low}} \le s_1 < T_{\text{high}}$ and $(s_1 - s_2) \ge \Delta_{\text{faint}}$ (`0.20`): `ANSWERED` with `low_contrast = True` (`LOW_CONTRAST_MARKS` advisory).
- Otherwise: `UNATTEMPTED` (rejects uniform smudges/noise).

---

## 4. Embedded Code Decoding and Roll-No Mapping (`code_mapper.py`)

Supports `qr`, `barcode`, `bubble_grid`, and `auto` modes:
- **QR / 1D Barcode**: Evaluates `pyzbar` and `cv2.QRCodeDetector` across original, `2x` upscaled, and Otsu-binarized crops of `code_region` (plus an expanded top-header fallback).
- **Bubble ID Grid**: Runs the same `classify_matrix_roi` pipeline across each digit column of `code_region.box` and prepends `code_prefix`.
- **Non-Blocking Flagging**: Mapping lookup failures (`UNMAPPED_CODE`), unreadable/blank codes (`UNREADABLE_CODE`), or multi-marked ID columns (`AMBIGUOUS_ID`) never halt answer evaluation; they set `review_required = True` so graders can audit flagged sheets separately.
