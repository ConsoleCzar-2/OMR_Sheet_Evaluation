# OMR Sheet Evaluation System

An advanced Digital Image Processing (DIP) framework designed to evaluate scanned and photographed Optical Mark Recognition (OMR) sheets. The system automatically normalizes scan variations, aligns sheets via fiducial markers, decodes embedded identifiers (bubble grids or QR/1D barcodes), maps identifiers to student roll numbers, and grades responses against multi-set answer keys using a configurable scoring policy.

Developed for the 7th Semester Digital Image Processing Course (Department of Computer Science & Technology, IIEST Shibpur).

---

## System Overview

```mermaid
flowchart TD
    A["Scanned / Captured OMR Sheet"] --> B["1. Preprocessing: Denoising and Illumination Correction"]
    B --> C["2. Registration: Corner Fiducials and Perspective Warp"]
    C --> D1["3a. Embedded Code ROI"]
    C --> D2["3b. Booklet Set ROI"]
    C --> D3["3c. Answer Grid ROI"]
    D1 --> E1["Decoder: Bubble ID Grid or QR/Barcode"]
    E1 --> F1["Roster Lookup: Resolve Candidate Roll Number"]
    D2 --> F2["Detect Booklet Set: A, B, C, or D"]
    D3 --> E3["Hybrid Grid Refinement and Ring-Eroded Masking"]
    E3 --> F3["Dual-Threshold Row Scoring and Mark Decision"]
    G["Configuration: Answer Key and Scoring Policy"] --> H["4. Evaluation Engine and Anomaly Flagger"]
    F1 --> H
    F2 --> H
    F3 --> H
    H --> I1["Result Scorecards: CSV and JSON"]
    H --> I2["Diagnostic Annotated Sheets"]
    H --> I3["Web UI and Analytical Reports"]
```

---

## Key Features

### 1. Robust Image Processing Pipeline
- **Illumination Normalization**: Mitigates scanner gradients, shadows, and camera lighting non-uniformities via background estimation through large-kernel morphological closing.
- **Perspective Registration**: Detects four corner fiducial markers with geometric validation; automatically falls back to convex page-contour detection and Hough-line deskew when markers are cropped or damaged.
- **Ring Erosion & Annular Contrast**: Employs an eroded inner circular mask (72% radius) to eliminate false positives from printed bubble borders, paired with local annular background sampling to handle paper tint and faint pencil marks.
- **Dual-Threshold Row Scoring**: Ranks bubble mark intensities row-wise to reliably distinguish intentional marks from erasure smudges and genuine multiple marks.

### 2. Embedded Code to Roll Number Indirection
- **Multi-Modal Code Extraction**: Decodes candidate identification via bubble-encoded numeric grids, QR codes, or 1D barcodes.
- **Roster Mapping**: Resolves embedded identifiers to official candidate roll numbers via a structured mapping table (`code_to_rollno.csv`).
- **Human Review Flagging**: Never aborts answer grading on ID extraction failure; sheets with unmapped or ambiguous codes are fully graded and flagged (`UNMAPPED_CODE`, `UNREADABLE_CODE`, `AMBIGUOUS_ID`) for manual review.

### 3. Modular Configuration
- **Declarative Layout Templates**: All sheet geometries (fiducial search zones, code boxes, question blocks, bubble radii) are declared in standardized JSON templates (`template.json`).
- **Multi-Set Support**: Supports multiple question paper booklet series (default 4 sets: `A`, `B`, `C`, `D`) selectable by sheet markings or roster mapping.
- **Configurable Scoring Engine**: Granular control over positive marks, negative marking, unattempted responses, multiple marks, and bonus or dropped questions (`scoring.json`).

### 4. Dual User Interfaces
- **Command-Line Interface (CLI)**: Fast, headless batch processing driven strictly by JSON and CSV configuration files.
- **Interactive Web Workbench**: A responsive dashboard powered by a FastAPI backend and React/TypeScript frontend (via Vite and `npx`), offering live visual stage inspection, configuration editors, and flagged-sheet review queues.

### 5. Empirical Machine Learning Baseline & Benchmark Suite
- Benchmarks the primary classical DIP pipeline head-to-head against a scaled `RBF-SVM` (`PCA + HOG + Radial`) and a lightweight 3-block PyTorch CNN (`TinyOMRCNN`) trained on Kaggle bubble patches, alongside 4-stage ablations, 5-axis degradation curves, embedded-code failure audits, and per-stage CPU latency profiling.

---

## Repository Structure

```text
OMR_Sheet_Evaluation/
├── src/
│   └── omr_eval/                # Core Python package
│       ├── __init__.py
│       ├── config.py            # Pydantic v2 schemas and JSON/CSV loaders
│       ├── preprocessing.py     # Denoising and illumination normalization
│       ├── registration.py      # Fiducial detection and perspective warp
│       ├── code_mapper.py       # Bubble-ID and QR/barcode decoders
│       ├── bubble_classifier.py # Hybrid grid/lattice refinement and mark scoring
│       ├── evaluator.py         # Multi-set grading and scoring logic
│       ├── visualizer.py        # Diagnostic overlays and stage snapshots
│       ├── pipeline.py          # End-to-end evaluation orchestrator
│       ├── ml_baseline.py       # RBF-SVM and PyTorch TinyOMRCNN comparison baselines
│       ├── benchmark.py         # Metrics, ablations, stress tests, and plots
│       └── cli.py               # Headless CLI entry point (evaluate & benchmark)
├── configs/                     # Production JSON templates, keys, scoring rules, and schemas
├── models/                      # Tracked RBF-SVM (.joblib), TinyOMRCNN (.pt), and training metrics
├── data/
│   ├── raw/                     # Raw public OMR datasets (gitignored)
│   ├── ground_truth/            # Ground-truth annotations, sheet labels, and manifests
│   └── synthetic_stress/        # Generated perturbation datasets (gitignored)
├── app/                         # Uvicorn convenience alias (`uvicorn app.main:app --reload`)
├── backend/                     # FastAPI backend application
├── frontend/                    # React + TypeScript + Vite web workbench
├── scripts/
│   ├── download_dataset.py      # Dataset acquisition and cataloging
│   └── run_benchmarks.py        # Automated benchmark and plot generator
├── tests/                       # Automated pytest unit, CLI, and API tests (24/24 passing)
├── docs/                        # GitHub Wiki documentation and exported figures (docs/figures/)
├── pyproject.toml               # Package build metadata
├── requirements.txt             # Pinned Python dependencies
└── README.md
```

---

## Getting Started

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- Node.js 18+ and `npx` (for the optional web dashboard)
- Git

### Installation

1. **Clone the repository and set up a virtual environment**:
   ```powershell
   git clone <repo-url>
   cd OMR_Sheet_Evaluation

   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   pip install --no-build-isolation --no-deps -e .
   ```

3. **Verify the configuration engine**:
   ```powershell
   pytest tests/test_config.py -v
   ```

---

## Dataset Acquisition

The project is verified against real-world scanned sheets from public datasets:
- **`Udayraj123/OMRChecker` Samples**: Multi-layout collection of real scanned and photographed sheets.
- **Kaggle Datasets**: `zalcode/bubble-answer-dataset` and `rafay5555/omr-image-dataset`.

Run the automated acquisition script to fetch and catalog test sheets:
```powershell
python scripts/download_dataset.py
```

> **Note on Kaggle Downloads**: If your environment does not have Kaggle API credentials at `%USERPROFILE%\.kaggle\kaggle.json`, the script will prepare all available sample sheets and generate a detailed manifest in `data/ground_truth/dataset_manifest.json`. You can also manually drop Kaggle dataset archives into `data/raw/kaggle/` and re-run the script.

---

## Running the Application

### 1. Command-Line Batch Evaluation
Process scanned sheets headlessly using JSON configuration files:
```powershell
python -m omr_eval.cli evaluate `
  --input data/raw/omrchecker/samples/sample4 `
  --template configs/omrchecker_sample4_template.json `
  --key configs/default_answer_key.json `
  --scoring configs/default_scoring.json `
  --mapping data/ground_truth/omrchecker_code_to_rollno.csv `
  --save-stages `
  --out outputs/evaluation_run
```

### 2. Automated Benchmarks, ML/CNN Baselines, and Figures
Train/load the `RBF-SVM` and `TinyOMRCNN` baselines, run ablations, stress curves, and runtime profiling, and export charts to `docs/figures/`:
```powershell
python scripts/run_benchmarks.py --out docs/figures --summary-out outputs/benchmarks/benchmark_summary.json
```
*(Pass `--skip-train` or use `python -m omr_eval.cli benchmark --skip-train` to reuse cached weights in `models/`.)*

### 3. Interactive Web Dashboard
Run the FastAPI backend and React web client locally:

**Terminal 1 — API Backend (FastAPI)**:
```powershell
uvicorn app.main:app --reload
```

**Terminal 2 — Frontend (React + TypeScript)**:
```powershell
cd frontend
npm install
npm run dev
```
Access the dashboard at `http://localhost:5173`.
*(Alternatively, build `frontend/dist` with `npm run build` and serve both API and UI from FastAPI on `http://127.0.0.1:8000`.)*

---

## Testing

Run the test suite to validate schema models, template bounds, and scoring logic:
```powershell
pytest -v
```

---

## Documentation

Detailed architectural notes, DIP algorithms, dataset references, and CLI specifications are maintained in [`docs/`](docs/) (which also syncs to the GitHub Wiki):
- [Wiki Home](docs/Home.md) — Overview and wiki navigation index.
- [System Architecture](docs/System-Architecture.md) — Module hierarchy and processing dataflow.
- [DIP Pipeline and Algorithms](docs/DIP-Pipeline-and-Algorithms.md) — Illumination normalization, 3-tier registration, ring erosion, lattice recovery, and dual-threshold scoring.
- [Benchmarks and ML Comparison](docs/Benchmarks-and-ML-Comparison.md) — Quantitative ablations, `RBF-SVM` and `TinyOMRCNN` comparisons, stress curves, and runtime profiling.
- [API and Web UI Guide](docs/API-and-Web-UI-Guide.md) — FastAPI REST endpoints and React/TypeScript workbench reference.
- [Dataset and Configuration Guide](docs/Dataset-and-Configuration-Guide.md) — Datasets and JSON/CSV configuration schemas.
- [CLI and Output Reference](docs/CLI-and-Output-Reference.md) — Command-line flags, exported CSV/JSON schemas, and review flags.
