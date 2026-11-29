# OMR Sheet Evaluation System

A Digital Image Processing (DIP) system for evaluating scanned or photographed Optical Mark Recognition (OMR) sheets against a configurable 4-set answer key, resolving each candidate's `roll_no` from an embedded sheet code (bubble ID grid or QR/1D barcode) via a lookup table.

Built for the 7th Semester Digital Image Processing assignment defined in [details.txt](details.txt).

## Key Capabilities (Planned & In Progress)
- **Robust DIP Pipeline**: Morphological illumination normalization, corner fiducial perspective alignment (with page-contour and Hough-line deskew fallbacks), hybrid template + local projection grid refinement, ring-eroded inner masks, and dual-threshold row-relative mark classification.
- **Embedded Code to Roll-No Mapping**: Supports both bubble-encoded ID grids and QR/1D barcodes mapped through `code_to_rollno.csv`, preserving grading with explicit human-review flags (`UNMAPPED_CODE`, `UNREADABLE_CODE`, `AMBIGUOUS_ID`) when decoding fails.
- **Template & Policy Flexibility**: JSON-driven templates (`template.json`), 4-set answer keys (`A/B/C/D`), and configurable scoring rules (`scoring.json`).
- **Benchmarking & ML Comparison**: Quantitative evaluation comparing classical DIP against RBF-SVM and lightweight PyTorch CNN baselines, plus ablation and synthetic stress tests.
- **Dual Interfaces**: Strict JSON-configured CLI and an interactive React/TypeScript + FastAPI web app (`uvicorn` + `npx vite`).

## Current Implementation Status
- **Phase 1 (Complete)**: Repository layout, `Udayraj123/OMRChecker` validation samples (38 images), dataset download script for Kaggle + OMRChecker, Pydantic v2 configuration schemas (`src/omr_eval/config.py`), default JSON/CSV configs (`configs/`), and config unit tests.
- See [Implementations/progress_tracker.md](Implementations/progress_tracker.md) and [Implementation_plan.md](Implementation_plan.md) for the full roadmap.

## Setup & Running (Phase 1)

```powershell
# 1. Install package in editable mode (requires Python 3.10+)
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# 2. Download / inspect datasets
python scripts/download_dataset.py

# 3. Verify configuration schemas & loaders
python -m pytest tests/test_config.py -v
```

### Kaggle Dataset Note
`scripts/download_dataset.py` uses `kagglehub` for `rijalghodi/bubble-answer-dataset` and `rafay5555/omr-image-dataset`. If Kaggle returns `403` because no API token is configured, either place `kaggle.json` at `%USERPROFILE%\.kaggle\kaggle.json` or download the dataset ZIPs into `data/raw/kaggle/` and re-run `python scripts/download_dataset.py`.

## Documentation
- [Architecture Overview](docs/architecture.md)
- [Datasets & Configuration Schemas](docs/dataset_and_configs.md)
- [Master Implementation Plan](Implementation_plan.md)
- [Phase 1 Plan](Implementations/phase_1_plan.md)
- [Progress Tracker](Implementations/progress_tracker.md)
