# OMR Sheet Evaluation System Wiki

Welcome to the documentation wiki for the **OMR Sheet Evaluation System**, a configurable Digital Image Processing (DIP) pipeline built to grade scanned and photographed Optical Mark Recognition (OMR) sheets against multi-set answer keys while resolving candidate roll numbers from embedded sheet identifiers.

---

## Core Capabilities

- **Illumination-Invariant Preprocessing**: Corrects scanner shadows, uneven mobile lighting, and 90-degree orientation mismatches using downsampled morphological closing and bubble-contour orientation checks.
- **3-Tier Geometric Registration**: Aligns tilted (`±15°`) and perspective-warped sheets via corner fiducials, outer page-border contours, or Hough-line affine deskew.
- **Hybrid Mark Classification**: Combines local projection-profile grid refinement, inner-mask ring erosion (`65%` radius), 80th-percentile annular intensity drop, and dual-threshold row-relative scoring to handle printed option letters (`A/B/C/D`), faint pencil marks, and multi-marked rows.
- **Embedded Code to Roll-No Indirection**: Decodes bubble-encoded ID grids or QR/1D barcodes and maps them to official candidate roll numbers via `code_to_rollno.csv`, grading sheets non-destructively with structured review flags (`UNMAPPED_CODE`, `UNREADABLE_CODE`, `AMBIGUOUS_ID`) when decoding fails.
- **Multi-Set Grading and Exports**: Evaluates 4 default question paper sets (`A`, `B`, `C`, `D`) under configurable JSON scoring policies and exports `results.csv`, `review_queue.csv`, `results.json`, `item_analysis.csv`, and annotated diagnostic sheets.
- **Empirical Benchmarks and ML/CNN Comparison**: Includes a 4-stage DIP ablation suite, 5-axis synthetic stress tests, embedded-code triage verification, and head-to-head comparison against `RBF-SVM` and a lightweight PyTorch `TinyOMRCNN` trained on Kaggle patches.
- **Interactive FastAPI + React/TS Web Workbench**: Exposes live 6-stage DIP visual inspection, synchronized `Interactive` / `Raw JSON` configuration editors with a live geometry blueprint, human-review queue filtering, and benchmark charts via `uvicorn app.main:app --reload` and `npm run dev`.

---

## Wiki Pages

| Page | Description |
| :--- | :--- |
| [Technical Report](report) | Final assignment report covering assumptions, implemented DIP/ML algorithms, and quantitative performance analysis. |
| [System Architecture](System-Architecture) | Package structure, module responsibilities, and end-to-end processing flow. |
| [DIP Pipeline and Algorithms](DIP-Pipeline-and-Algorithms) | Mathematical and algorithmic details of preprocessing, registration, bubble scoring, and ID mapping. |
| [Benchmarks and ML Comparison](Benchmarks-and-ML-Comparison) | Quantitative ablations, `RBF-SVM` and `TinyOMRCNN` comparison, stress curves, and runtime profiling. |
| [API and Web UI Guide](API-and-Web-UI-Guide) | FastAPI REST endpoints, Vite React/TypeScript workbench usage, and local run instructions. |
| [Dataset and Configuration Guide](Dataset-and-Configuration-Guide) | Kaggle and OMRChecker datasets plus JSON/CSV schemas for templates, keys, scoring, and DIP parameters. |
| [CLI and Output Reference](CLI-and-Output-Reference) | Command-line flags (`evaluate` and `benchmark`), output file schemas, review flags, and visual legend. |
