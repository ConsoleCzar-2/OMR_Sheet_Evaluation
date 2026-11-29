"""FastAPI application entry point serving OMR evaluation APIs, static figures, and optional UI bundle."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"

# Ensure repo root and src/ are in sys.path even when launched without pip -e .
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.routes import benchmarks, configs, evaluate
from backend.schemas import HealthResponse
from omr_eval import __version__
FIGURES_DIR = REPO_ROOT / "docs" / "figures"
WEB_RUNS_DIR = REPO_ROOT / "outputs" / "web_runs"
MODELS_DIR = REPO_ROOT / "models"
FRONTEND_DIST_DIR = REPO_ROOT / "frontend" / "dist"


def create_app() -> FastAPI:
    app = FastAPI(
        title="OMR Sheet Evaluation System API",
        version=__version__,
        description="DIP & ML Optical Mark Recognition backend with config validation, stage inspection, and benchmarking.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(configs.router)
    app.include_router(evaluate.router)
    app.include_router(benchmarks.router)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    WEB_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/static/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")
    app.mount("/static/runs", StaticFiles(directory=str(WEB_RUNS_DIR)), name="web_runs")

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health_check() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            models_available={
                "tiny_cnn_binary": (MODELS_DIR / "tiny_cnn_binary.pt").exists(),
                "svm_bubble_binary": (MODELS_DIR / "svm_bubble_binary.joblib").exists(),
            },
        )

    # Single-process static frontend serving when `frontend/dist` has been built
    if FRONTEND_DIST_DIR.exists():
        assets_dir = FRONTEND_DIST_DIR / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend_assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            candidate = (FRONTEND_DIST_DIR / full_path).resolve()
            if full_path and candidate.is_file() and FRONTEND_DIST_DIR.resolve() in candidate.parents:
                return FileResponse(str(candidate))
            return FileResponse(str(FRONTEND_DIST_DIR / "index.html"))

    return app


app = create_app()
