<div align="center">

# OMR Evaluation Studio

**An end-to-end Digital Image Processing framework that robustly evaluates scanned OMR sheets, resolves candidate roll numbers from embedded identifiers, and grades multi-set answer keys with configurable scoring policies.**

<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License MIT" />
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/OpenCV-4.9+-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV 4.9+" />
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.0+" />
  <img src="https://img.shields.io/badge/FastAPI-0.111+-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI 0.111+" />
  <img src="https://img.shields.io/badge/React-18-61DAFB?style=flat-square&logo=react&logoColor=black" alt="React 18" />
  <img src="https://img.shields.io/badge/TypeScript-5.0+-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript 5.0+" />
  <img src="https://img.shields.io/badge/IIEST%20Shibpur-7th%20Sem%20DIP-D6B37C?style=flat-square" alt="IIEST Shibpur DIP" />
</p>

[Technical Report](docs/report.md) · [Wiki & Documentation](docs/Home.md) · [System Architecture](docs/System-Architecture.md) · [API & Web UI Guide](docs/API-and-Web-UI-Guide.md)

</div>

---

## Overview

**OMR Evaluation Studio** is a complete DIP pipeline and interactive engineering workbench designed to process high-throughput scanned and smartphone-captured Optical Mark Recognition (OMR) sheets. The system overcomes severe real-world scanning defects—including non-uniform illumination gradients, perspective distortion, rotary skew ($\pm 15^\circ$), smudge marks, and partially filled bubbles—achieving **95.50%** exact question accuracy via classical DIP alone, and **96.50%** zero-shot accuracy when augmented with a lightweight `TinyOMRCNN` auxiliary classifier. Candidate identity is determined through embedded QR codes, Code128 barcodes, or bubble roll-number grids with automated triage flagging (`VERIFIED`, `UNMAPPED_CODE`, `AMBIGUOUS_ID`, `UNREADABLE_CODE`).

## Visual Overview

### 1. 6-Stage DIP Processing Pipeline
Illumination normalization, 3-tier perspective alignment, embedded code decoding (`C1003` -> `2023CSB003`), hybrid lattice refinement, adaptive thresholding, and graded output on a tilted (`6 deg`) and shadowed scan:

![6-Stage DIP Processing Pipeline](docs/screenshots/dip_pipeline_stages.png)

### 2. Multi-Dataset Graded Output & Review Flag Showcase
Real Kaggle scans (`rafay5555/omr-image-dataset`), mobile `OMRChecker/sample4` captures, and triage-flagged cases (`ALIGNMENT_LOW_CONFIDENCE`, `UNMAPPED_CODE`, `AMBIGUOUS_ID`) with preserved answer grading:

![Diagnostic Graded Sheets and Review Gallery](docs/figures/failure_and_review_gallery.png)

### 3. Quantitative Performance Summary (Classical DIP vs. ML/CNN)
Head-to-head comparison across Kaggle bubble patches and unseen real full sheets (`95.50%` Classical DIP vs. `96.50%` zero-shot `TinyOMRCNN` Question Accuracy, `100.00%` on framed `OMRChecker/sample4`):

![Classical DIP vs RBF-SVM vs TinyOMRCNN Comparison](docs/figures/model_comparison_bar.png)

---

## Installation

### Prerequisites
- Python `3.10+` (tested on Python `3.12`)
- Node.js `18+` and `npm` (for the interactive React + TypeScript web workbench)

### Setup
```powershell
git clone <repo-url>
cd OMR_Sheet_Evaluation

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

Prepare datasets (`Udayraj123/OMRChecker` samples + Kaggle sheets & patches):
```powershell
python scripts/download_dataset.py
```

---

## Usage

### 1. CLI Batch Evaluation (JSON-Driven)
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

### 2. Web Workbench (FastAPI + React/TS)

**Terminal 1 — Backend API (`http://127.0.0.1:8000`)**:
```powershell
cd backend
..\.venv\Scripts\Activate.ps1
uvicorn main:app --reload --port 8000
```
*(Or from repo root: `uvicorn app.main:app --reload --port 8000`.)*

**Terminal 2 — Frontend UI (`http://localhost:5173`)**:
```powershell
cd frontend
npm install
npm run dev
```

### 3. Benchmarks & Automated Tests
```powershell
# Re-run full ablation, stress curves, ML/CNN comparison & runtime profiling
python scripts/run_benchmarks.py --out docs/figures --skip-train

# Run unit, CLI, ML, and API tests (24/24)
pytest -v
```

---

## Documentation (`docs/`)

Detailed technical guides, mathematical derivations, schemas, and the assignment report live in [`docs/`](docs/):

- [**Technical Report (Assumptions, Algorithm & Performance Analysis)**](docs/report.md)
- [Wiki Home](docs/Home.md)
- [System Architecture](docs/System-Architecture.md)
- [DIP Pipeline and Algorithms](docs/DIP-Pipeline-and-Algorithms.md)
- [Benchmarks and ML Comparison](docs/Benchmarks-and-ML-Comparison.md)
- [API and Web UI Guide](docs/API-and-Web-UI-Guide.md)
- [Dataset and Configuration Guide](docs/Dataset-and-Configuration-Guide.md)
- [CLI and Output Reference](docs/CLI-and-Output-Reference.md)
