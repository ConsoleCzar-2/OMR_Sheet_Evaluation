# System Architecture

The OMR evaluation engine is designed as a modular, stage-isolated pipeline inside `src/omr_eval/`, driven entirely by declarative Pydantic-validated JSON and CSV configuration files.

---

## End-to-End Processing Pipeline

```mermaid
flowchart TD
    A["Input: Scanned or Captured OMR Sheet"] --> B["preprocessing.py: EXIF Transpose, Auto-Orient, Denoise, Illumination Norm"]
    B --> C["registration.py: 3-Tier Alignment Cascade to Canonical Frame"]
    C --> D1["code_mapper.py: Decode Bubble Grid or QR/Barcode"]
    C --> D2["bubble_classifier.py: Set Bubble Classification"]
    C --> D3["bubble_classifier.py: Hybrid Grid Refinement and Row Scoring"]
    D1 --> E1["CodeMappingTable: Lookup roll_no and Assign ID Flags"]
    F["AnswerKeyConfig and ScoringConfig"] --> G["evaluator.py: Multi-Set Grading and Policy Engine"]
    E1 --> G
    D2 --> G
    D3 --> G
    G --> H1["visualizer.py: Annotated Graded Image and Stage Snapshots"]
    G --> H2["pipeline.py: Export CSV, JSON, Review Queue, Item Analysis"]
```

---

## Package Module Map

| Module | Primary Responsibility | Key Data Contracts |
| :--- | :--- | :--- |
| `src/omr_eval/config.py` | Strict configuration validation and JSON/CSV serialization. | `TemplateConfig`, `AnswerKeyConfig`, `ScoringConfig`, `DIPParamsConfig`, `CodeMappingTable` |
| `src/omr_eval/preprocessing.py` | Image loading, orientation normalization, denoising, morphological background division. | `PreprocessingResult` |
| `src/omr_eval/registration.py` | Corner fiducials, page-border contour homography, and Hough-line deskew. | `RegistrationResult` |
| `src/omr_eval/bubble_classifier.py` | Adaptive binarization, hybrid grid snapping, ring erosion, and dual-threshold row decisions. | `BubbleScore`, `RowDecision` |
| `src/omr_eval/code_mapper.py` | Dual-mode embedded code extraction (`bubble_grid` / `qr` / `barcode`) and roster mapping. | `CodeDecodeResult` |
| `src/omr_eval/evaluator.py` | Booklet set resolution (`A..D`), positive/negative/dropped/bonus grading, and review tagging. | `QuestionEvaluation`, `SheetEvaluation` |
| `src/omr_eval/visualizer.py` | Color-coded bubble overlays, diagnostic header banners, and grid/stage inspection renders. | `render_annotated_sheet`, `render_grid_overlay` |
| `src/omr_eval/pipeline.py` | End-to-end single-sheet and batch orchestration with stage-wise millisecond profiling. | `PipelineOutput`, `evaluate_sheet`, `evaluate_batch` |
| `src/omr_eval/ml_baseline.py` | Standardized `28x28` patch preprocessing, `SVMBubbleClassifier`, `TinyOMRCNN` PyTorch trainer, and zero-shot sheet evaluator. | `SVMBubbleClassifier`, `CNNBubbleClassifier`, `ClassificationMetrics` |
| `src/omr_eval/benchmark.py` | Synthetic sheet renderer, 5-axis perturbation suite, 4-config ablation runner, runtime profiler, and 7-figure exporter. | `run_full_benchmark_suite` |
| `src/omr_eval/cli.py` | Strict JSON-configured command-line entry point (`python -m omr_eval.cli`). | `evaluate` and `benchmark` subcommands |

---

## Repository Directory Layout

```text
OMR_Sheet_Evaluation/
├── app/                     # Uvicorn root alias re-exporting backend.main:app (`uvicorn app.main:app --reload`)
├── backend/                 # FastAPI app (`main.py`, `schemas.py`, `routes/{configs,evaluate,benchmarks}.py`)
├── configs/                 # Production JSON templates, keys, scoring rules, and schemas
├── data/
│   ├── ground_truth/        # Dataset manifest, code-to-rollno maps, and verified sheet ground truths
│   ├── raw/                 # Downloaded Kaggle and OMRChecker datasets (gitignored)
│   └── synthetic_stress/    # Perturbed evaluation fixtures (gitignored)
├── docs/                    # Wiki documentation and exported benchmark figures (docs/figures/)
├── frontend/                # React 18 + TypeScript + Vite workbench (`npm run dev`)
├── models/                  # Tracked RBF-SVM (.joblib), TinyOMRCNN (.pt), and training_metrics.json
├── scripts/                 # Dataset download and automated benchmark runners
├── src/omr_eval/            # Core Python DIP evaluation, ML baseline, and benchmarking package
├── tests/                   # Automated pytest unit, CLI, and FastAPI integration tests
├── pyproject.toml           # Editable package configuration
└── requirements.txt         # Pinned dependencies
```
