"""OMR Sheet Evaluation System package."""

from omr_eval.pipeline import PipelineOutput, evaluate_batch, evaluate_sheet

__version__ = "0.2.0"

__all__ = ["__version__", "PipelineOutput", "evaluate_sheet", "evaluate_batch"]
