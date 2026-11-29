# Architecture Overview

## Repository Layout

- `src/omr_eval/`: Core Python package containing configuration schemas, DIP stages, evaluation engine, ML/CNN comparison baselines, benchmarking suite, and CLI.
- `configs/`: Default JSON templates, 4-set answer key, scoring policy, DIP parameters, code-to-rollno CSV, and exported JSON schemas (`configs/schemas/`).
- `scripts/`: Dataset acquisition (`download_dataset.py`) and benchmark plot generation (`run_benchmarks.py`, planned in Phase 3).
- `backend/`: FastAPI application exposing evaluation, config validation, and benchmark endpoints (planned in Phase 4).
- `frontend/`: React + TypeScript + Vite web interface (planned in Phase 4).
- `data/`: Raw public datasets (`raw/`), ground-truth manifests (`ground_truth/`), and synthetic perturbations (`synthetic_stress/`).
- `tests/`: Unit and integration test suites (`pytest`).
- `docs/`: Academic report (`report.md`), architecture notes, dataset/config specs, and generated benchmark figures.
- `Implementations/`: Archived per-phase implementation plans and `progress_tracker.md`.

## Phase 1 Configuration Dataflow

```mermaid
flowchart LR
    A["JSON / CSV Config Files"] --> B["src/omr_eval/config.py"]
    B --> C["Validated Pydantic Models"]
    C --> D["CLI Batch Runner (Phase 2)"]
    C --> E["FastAPI Endpoints (Phase 4)"]
    E --> F["React/TS Interactive & JSON Workbench (Phase 4)"]
```
