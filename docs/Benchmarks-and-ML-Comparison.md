# Benchmarks and ML Comparison

Phase 3 evaluates the Classical Digital Image Processing (DIP) pipeline quantitatively against two trained machine learning baselines (`RBF-SVM` and a lightweight PyTorch `TinyOMRCNN`), measures incremental component impact through a 4-stage ablation study, stress-tests 5 controlled geometric/photometric degradations, audits embedded-code mapping resilience, and profiles CPU runtime per stage.

All results below are reproducible via `python scripts/run_benchmarks.py --out docs/figures` (or `python -m omr_eval.cli benchmark`).

---

## 1. Datasets and Evaluation Protocol

1. **Kaggle Bubble Patch Dataset (`zalcode/bubble-answer-dataset`)**: `656` labeled `224x224` bubble crops (`train=489`, `valid=128`, `test=39`) across `default`, `filled`, `crossed`, and `invalid` classes (with `4` multi-label rows resolved deterministically by priority `invalid > crossed > filled > default`). Patches are median-denoised (`3x3`), trimmed for Roboflow white padding, and standardized to `28x28` grayscale.
2. **Kaggle Real Scanned Sheets (`data/ground_truth/kaggle_omr_10sheets_gt.json`)**: `10` visually transcribed real sheets (`Page1`, `Page2`, `Page4`, `Page8`, `Page10`, `Page14`, `Page20`, `Page27`, `Page35`, `Page45` — `200` MCQ rows, `800` bubbles) plus all `49` sheets for throughput profiling.
3. **Cross-Dataset Mobile Validation (`data/ground_truth/omrchecker_sample4_gt.json`)**: `3` real mobile captures from `Udayraj123/OMRChecker` (`33` MCQ rows, `132` bubbles), evaluated zero-shot without retraining `SVM` or `TinyOMRCNN`.
4. **Controlled Synthetic Benchmark & Code Audit**: Canonical fiducial-anchored `20Q` sheets with printed inner letters (`A/B/C/D`), booklet set selector (`A–D`), and embedded QR / 4-digit Bubble ID grids across `5` continuous degradation sweeps and `24` embedded-code triage scenarios.

---

## 2. DIP Pipeline Ablation Study

| Configuration | Synthetic Stress Q-Acc | Synthetic Bubble F1 | Kaggle 10 Real Q-Acc | Kaggle Bubble F1 |
| :--- | :---: | :---: | :---: | :---: |
| `A: Baseline (Raw Otsu, Fixed Box)` | `20.00%` | `0.3810` | `31.00%` | `0.3448` |
| `B: + Illumination Norm` | `22.50%` | `0.3046` | `21.50%` | `0.3364` |
| `C: + Geometric Registration` | `98.33%` | `0.9916` | `22.50%` | `0.3087` |
| `D: Full DIP (Ring Erosion + Row-Refined Lattice + Dual-Thresh)` | `100.00%` | `1.0000` | `95.50%` | `0.9730` |

![DIP Ablation Study](figures/ablation_comparison.png)

- Adding 3-tier registration (`C`) lifts fiducial synthetic stress accuracy from `22.5%` to `98.3%`, but unframed feeder scans in Kaggle still misalign under fixed boxes (`22.5%`) when zoom/crop offsets exceed local snapping.
- Enabling inner-mask ring erosion, 80th-percentile annular contrast, dual-threshold row scoring, and 2D affine contour lattice discovery with per-row local Y-median snapping (`D`) raises real Kaggle 10-sheet question accuracy to **`95.50%`** (**`0.9730` Bubble F1**; `6/10` sheets at `100.0%` exact) while holding **`100.00%`** on the synthetic stress batch.

---

## 3. Classical DIP vs. RBF-SVM vs. TinyOMRCNN

### 3.1 Isolated Kaggle Patch Test Split (`zalcode/bubble-answer-dataset`)

| Task | Model | Accuracy | Macro F1 | Marked F1 | CPU Latency (`ms/patch`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 4-Class (`default`, `filled`, `crossed`, `invalid`) | `RBF-SVM` (`PCA + HOG + Radial`) | `92.31%` | `0.9200` | `-` | `0.43` |
| 4-Class (`default`, `filled`, `crossed`, `invalid`) | `TinyOMRCNN` (`3-Block Conv2d`) | `100.00%` | `1.0000` | `-` | `0.19` |
| Binary (`default` vs. `filled`) | `Classical DIP` (Isolated Crop) | `68.75%` | `0.6761` | `0.6154` | `3.22` |
| Binary (`default` vs. `filled`) | `RBF-SVM` | `93.75%` | `0.9373` | `0.9412` | `0.61` |
| Binary (`default` vs. `filled`) | `TinyOMRCNN` | `100.00%` | `1.0000` | `1.0000` | `0.13` |

### 3.2 Full-Sheet Evaluation & Zero-Shot Generalization (Trained Strictly on Kaggle Patches)

| Evaluation Suite | Model | Question Exact Acc | Bubble F1 | Mean Time (`ms/sheet`) |
| :--- | :--- | :---: | :---: | :---: |
| Kaggle Real (`10` Sheets / `200` Qs) | `Classical DIP` | `95.50%` | `0.9730` | `188.4` |
| Kaggle Real (`10` Sheets / `200` Qs) | `RBF-SVM (Zero-Shot)` | `12.00%` | `0.1261` | `197.4` |
| Kaggle Real (`10` Sheets / `200` Qs) | `TinyOMRCNN (Zero-Shot)` | **`96.50%`** | **`0.9766`** | `209.5` |
| `OMRChecker/sample4` (Cleanly Framed Shot) | `Classical DIP` | **`100.00%`** | **`1.0000`** | `188.8` |
| `OMRChecker/sample4` (Cleanly Framed Shot) | `RBF-SVM (Zero-Shot)` | **`100.00%`** | **`1.0000`** | `208.3` |
| `OMRChecker/sample4` (Cleanly Framed Shot) | `TinyOMRCNN (Zero-Shot)` | **`100.00%`** | **`1.0000`** | `217.6` |
| `OMRChecker/sample4` (All `3` Shots) | `Classical DIP` / `SVM` / `CNN` | `36.36%` / `36.36%` / `39.39%` | `0.490` / `0.511` / `0.500` | `315–430` |

**Key Empirical Findings**:
- **Scale-Matched Patch Framing + Augmentation + Row-Relative Calibration**: Matching sheet crop radius (`1.65 * r`), training `TinyOMRCNN` with scale jitter (`0.78–1.22`) and stroke-width morphological augmentation, and applying row-relative baseline subtraction lifts zero-shot `TinyOMRCNN` on real unseen Kaggle sheets from `80.5%` to **`96.50%`** (`0.9766` F1) and `RBF-SVM` on `OMRChecker/sample4` (framed) from `90.9%` to **`100.00%`**.
- **Classical DIP vs. ML Trade-off**: Classical DIP achieves **`95.50%`** (`0.9730` F1) on Kaggle and **`100.00%`** on framed `sample4` with **zero training data**, faster CPU throughput (`188.4 ms/sheet`), and full human interpretability, while `RBF-SVM`'s global HOG/PCA descriptors remain brittle to printed-glyph density shifts on unseen Kaggle sheets (`12.00%`).

![Model Comparison Bar Chart](figures/model_comparison_bar.png)
![Model Confusion Matrices](figures/confusion_matrices_models.png)
![TinyOMRCNN Training Curves](figures/cnn_training_curves.png)

---

## 4. Controlled Degradation Stress Tests & Embedded Code Audit

- **Rotation & Perspective**: Full DIP maintains `100.0%` Question Accuracy through `12°` skew and `0.12` keystone perspective shift, whereas Baseline Otsu collapses to `15.0%` at `3°` skew and `5.0%` at `0.12` keystone. (At `15°` in-frame rotation without outer padding, 3%-margin corner fiducials begin clipping the `0.24` quadrant boundary.)
- **Faint Pencil Sensitivity**: At light shading opacity `alpha = 0.28`, Baseline Otsu fails (`5.0%`), Full DIP preserves **`100.0%`** via annular intensity drop (`[t_low, t_high)` band), and `TinyOMRCNN` extends down to `alpha = 0.20` when paired with DIP registration.
- **Embedded Code & Human-Review Triage (`24` Sheets)**: Clean/tilted QR codes, 4-digit Bubble IDs, and adversarial failures (`UNMAPPED_CODE`, `AMBIGUOUS_ID`, `UNREADABLE_CODE`) achieved **`100.0%` code decode, `100.0%` triage flag accuracy, and `100.0%` preserved answer grading**.

![Stress Test Curves](figures/stress_test_curves.png)

---

## 5. Stage-Wise Runtime Profiling & Diagnostic Gallery

| Benchmark Batch | Sheets | Preprocessing (`ms`) | Registration (`ms`) | Code Map (`ms`) | Classify (`ms`) | Total Mean (`ms`) | p95 (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Kaggle Feeder Scans | `49` | `39.47` | `30.53` | `0.01` | `86.33` | **`160.65`** | `186.12` |
| `OMRChecker/sample4` Mobile | `3` | `121.05` | `147.02` | `0.01` | `22.43` | **`293.78`** | `401.29` |
| Canonical `20Q` + Bubble ID | `12` | `30.83` | `17.09` | `132.42` | `52.43` | **`238.01`** | `268.78` |

![Stage Runtime Breakdown](figures/runtime_breakdown.png)
![Diagnostic and Failure Gallery](figures/failure_and_review_gallery.png)
