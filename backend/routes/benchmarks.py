"""Endpoints for retrieving and refreshing Phase 3 quantitative benchmarks and figures."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter

from backend.routes.configs import REPO_ROOT
from backend.schemas import BenchmarkFigureItem, BenchmarkSummaryResponse
from omr_eval.benchmark import run_full_benchmark_suite

SUMMARY_JSON = REPO_ROOT / "outputs" / "benchmarks" / "benchmark_summary.json"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

router = APIRouter(prefix="/api/benchmarks", tags=["benchmarks"])

_FIGURE_TITLES: list[tuple[str, str]] = [
    ("ablation_comparison.png", "DIP Pipeline Component Ablation Study"),
    ("model_comparison_bar.png", "Classical DIP vs. RBF-SVM vs. TinyOMRCNN"),
    ("confusion_matrices_models.png", "Confusion Matrices (Patch Split & Real Sheets)"),
    ("cnn_training_curves.png", "TinyOMRCNN Training & Validation Curves"),
    ("stress_test_curves.png", "5-Axis Degradation Stress Curves & Code Audit"),
    ("runtime_breakdown.png", "Stage-Wise CPU Runtime Breakdown"),
    ("failure_and_review_gallery.png", "Diagnostic & Review-Flagged Showcase"),
]


def _list_figures() -> list[BenchmarkFigureItem]:
    items: list[BenchmarkFigureItem] = []
    for fname, title in _FIGURE_TITLES:
        if (FIGURES_DIR / fname).exists():
            items.append(BenchmarkFigureItem(name=fname, title=title, url=f"/static/figures/{fname}"))
    return items


@router.get("/summary", response_model=BenchmarkSummaryResponse)
def get_benchmark_summary() -> BenchmarkSummaryResponse:
    """Return cached benchmark JSON results and static PNG figure links."""
    figures = _list_figures()
    if not SUMMARY_JSON.exists():
        return BenchmarkSummaryResponse(available=False, summary=None, figures=figures)

    payload = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    return BenchmarkSummaryResponse(available=True, summary=payload, figures=figures)


@router.post("/run", response_model=BenchmarkSummaryResponse)
def trigger_benchmark_refresh() -> BenchmarkSummaryResponse:
    """Re-run benchmark suite reusing cached models in models/ and return refreshed results."""
    summary = run_full_benchmark_suite(
        figures_dir=FIGURES_DIR,
        summary_out=SUMMARY_JSON,
        models_dir=REPO_ROOT / "models",
        skip_train=True,
    )
    return BenchmarkSummaryResponse(available=True, summary=summary, figures=_list_figures())
