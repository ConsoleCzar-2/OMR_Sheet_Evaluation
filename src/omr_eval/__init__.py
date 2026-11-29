"""OMR Sheet Evaluation System package."""

from omr_eval.benchmark import run_full_benchmark_suite
from omr_eval.pipeline import PipelineOutput, evaluate_batch, evaluate_sheet

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "PipelineOutput",
    "evaluate_sheet",
    "evaluate_batch",
    "run_full_benchmark_suite",
]
