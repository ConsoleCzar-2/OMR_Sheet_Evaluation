# API and Web UI Guide

The OMR Evaluation Studio provides an interactive web workbench (`frontend/`) backed by a FastAPI REST service (`backend/` + `app/main.py` re-export) sharing the exact same Pydantic v2 schemas and evaluation engine as the CLI.

---

## 1. Local Execution Commands

### Two-Terminal Development Mode (Root or Folder-Scoped)
```powershell
# Terminal 1A: Start FastAPI backend from repo root on http://127.0.0.1:8000
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000

# Terminal 1B (Alternative): Start FastAPI backend directly from backend/
cd backend
..\.venv\Scripts\Activate.ps1
uvicorn main:app --reload --port 8000

# Terminal 2: Start React + TypeScript Vite frontend from frontend/ on http://127.0.0.1:5173
cd frontend
npm install
npm run dev
```
- Web Workbench: `http://localhost:5173` (Vite proxies `/api/*` and `/static/*` to `http://127.0.0.1:8000`)
- Swagger / OpenAPI UI: `http://127.0.0.1:8000/docs`

### Single-Process Preview Mode
When `npm run build` has generated `frontend/dist/`, FastAPI serves the compiled SPA directly at `http://127.0.0.1:8000`:
```powershell
cd frontend
npm run build
cd ..
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

---

## 2. REST API Endpoints

| Method & Path | Handler | Purpose |
| :--- | :--- | :--- |
| `GET /api/health` | `backend/main.py` | Service status, package version, and cached checkpoint availability (`tiny_cnn_binary`, `svm_bubble_binary`). |
| `GET /api/configs/presets` | `backend/routes/configs.py` | Returns calibrated config bundles (`default`, `kaggle_20q`, `omrchecker_sample4`). |
| `POST /api/configs/validate` | `backend/routes/configs.py` | Validates `template`, `answer_key`, `scoring`, `dip_params`, and `mapping_entries` payloads via Pydantic v2. |
| `POST /api/configs/parse-mapping-csv` | `backend/routes/configs.py` | Parses CSV roster text into `CodeMappingEntry[]`. |
| `POST /api/configs/export-mapping-csv` | `backend/routes/configs.py` | Serializes `CodeMappingEntry[]` to normalized CSV text. |
| `GET /api/samples` | `backend/routes/evaluate.py` | Lists allowlisted real Kaggle/OMRChecker sheets, built-in canonical synthetic sheets, and batch presets. |
| `POST /api/evaluate` | `backend/routes/evaluate.py` | Evaluates an uploaded sheet or `sample_id` under `dip`, `tiny_cnn`, or `rbf_svm`, returning 6 stage PNGs (base64) and question-level scores. |
| `POST /api/evaluate-batch` | `backend/routes/evaluate.py` | Evaluates uploaded batches or a preset suite (`synthetic_triage_demo`, `kaggle_10`, `omrchecker_sample4`) and writes exports under `outputs/web_runs/<run_id>/`. |
| `GET /api/runs/{run_id}/export/{artifact}` | `backend/routes/evaluate.py` | Downloads `results.csv`, `review_queue.csv`, `item_analysis.csv`, or `results.json`. |
| `GET /api/benchmarks/summary` | `backend/routes/benchmarks.py` | Returns cached Phase 3 `benchmark_summary.json` and `/static/figures/*.png` asset URLs. |
| `POST /api/benchmarks/run` | `backend/routes/benchmarks.py` | Re-runs `run_full_benchmark_suite(skip_train=True)` to refresh metrics and charts. |

---

## 3. Web Workbench Capabilities

1. **Evaluate & Inspect**: Drag-and-drop single or batch OMR scans, pick a curated Kaggle/OMRChecker/Synthetic sheet, switch between **Classical DIP**, **TinyOMRCNN**, and **RBF-SVM**, and step chronologically through all 6 DIP pipeline stages (`00 Raw Scan` through `05 Graded Output`, defaulting to `05 Graded Output`) with millisecond latency readouts, top-right `Fit Width` and `View Larger` viewport controls, and a hazy-backdrop zoomable Lightbox carousel (up to `400%` zoom with an auto-hiding title HUD).
2. **Config Workbench (`Interactive` <-> `Raw JSON`)**: Edit Template Geometry (with unblocked numeric inputs, range sliders, and a sticky live SVG coordinate blueprint), a dense multi-column 4-Set Answer Key grid (`A..D`) with live option distribution and `DROP`/`BONUS` tags, Scoring Rules, `code_to_rollno` roster tables, and DIP thresholds either interactively or in a synchronized JSON/CSV editor with Pydantic validation and import/export.
3. **Batch & Human Review Queue**: Filter evaluated candidate batches between `All Scorecards` and `Review Queue` using formatted status badges (`Verified`, `Unmapped Code`, `Ambiguous ID`, `Unreadable Code`, `Low Alignment Confidence`, `Low Contrast Marks`, `Ambiguous Set`) with instant hover explanation popovers, inspect per-question accuracy bars, open batch sheet previews in the zoomable carousel, and download CSV/JSON scorecards.
4. **Benchmarks & ML**: Inspect Phase 3 ablation tables, patch and zero-shot sheet comparisons, and launch the compact **Result Graphs & Figures** index into the hazy overlay Lightbox carousel across all 7 exported high-DPI diagnostic charts.
