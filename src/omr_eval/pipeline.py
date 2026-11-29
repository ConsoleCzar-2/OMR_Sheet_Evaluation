"""End-to-end OMR evaluation orchestrator and batch export utilities."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

from omr_eval.bubble_classifier import (
    RowDecision,
    classify_question_blocks,
    classify_set_bubble,
)
from omr_eval.code_mapper import extract_and_map_code
from omr_eval.config import (
    AnswerKeyConfig,
    CodeMappingTable,
    DIPParamsConfig,
    ScoringConfig,
    TemplateConfig,
)
from omr_eval.evaluator import SheetEvaluation, evaluate_responses
from omr_eval.preprocessing import preprocess_image
from omr_eval.registration import register_sheet
from omr_eval.visualizer import render_annotated_sheet, render_grid_overlay

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class PipelineOutput:
    """Complete artifacts, timings, and evaluation results for a single OMR sheet."""

    evaluation: SheetEvaluation
    stage_timings_ms: dict[str, float]
    registration_method: str
    skew_angle_deg: float
    alignment_confidence: float
    question_decisions: dict[int, RowDecision]
    stages: dict[str, np.ndarray]


def evaluate_sheet(
    source: Union[str, Path, np.ndarray],
    template: TemplateConfig,
    answer_key: AnswerKeyConfig,
    scoring: ScoringConfig,
    mapping_table: Optional[CodeMappingTable] = None,
    dip_params: Optional[DIPParamsConfig] = None,
    sheet_id: Optional[str] = None,
    include_stages: bool = True,
) -> PipelineOutput:
    """Run the full DIP OMR evaluation pipeline on one sheet image."""
    params = dip_params or DIPParamsConfig()
    image_path_str = str(source) if not isinstance(source, np.ndarray) else "<array>"
    resolved_sheet_id = sheet_id or (
        Path(source).stem if not isinstance(source, np.ndarray) else "sheet_001"
    )

    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    prep = preprocess_image(source, template, params)
    timings["preprocessing_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    reg = register_sheet(
        prep.normalized,
        prep.gray,
        prep.oriented_bgr,
        template,
        enable_registration=params.enable_registration,
    )
    timings["registration_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

    t2 = time.perf_counter()
    code_res = extract_and_map_code(reg.aligned_gray, template, params, mapping_table)
    timings["code_mapping_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)

    t3 = time.perf_counter()
    detected_set, set_ambiguous, _, set_scores = classify_set_bubble(
        reg.aligned_gray, template, params
    )
    q_decisions, full_mask = classify_question_blocks(
        reg.aligned_gray,
        template,
        params,
        allow_lattice_discovery=(reg.method_used not in ("fiducials", "page_contour")),
    )
    timings["classification_ms"] = round((time.perf_counter() - t3) * 1000.0, 2)

    t4 = time.perf_counter()
    evaluation = evaluate_responses(
        sheet_id=resolved_sheet_id,
        image_path=image_path_str,
        template=template,
        answer_key=answer_key,
        scoring=scoring,
        code_result=code_res,
        question_decisions=q_decisions,
        detected_set=detected_set,
        set_ambiguous=set_ambiguous,
        extra_flags=reg.flags,
    )
    timings["evaluation_ms"] = round((time.perf_counter() - t4) * 1000.0, 2)

    t5 = time.perf_counter()
    annotated = render_annotated_sheet(
        reg.aligned_bgr,
        evaluation,
        q_decisions,
        set_scores,
        code_res.bubble_scores,
        reg.method_used,
    )
    stages: dict[str, np.ndarray] = {"annotated": annotated}
    if include_stages:
        stages["original"] = prep.original_bgr
        stages["normalized"] = prep.normalized
        stages["aligned"] = reg.aligned_bgr
        stages["grid_overlay"] = render_grid_overlay(
            reg.aligned_bgr, template, q_decisions, set_scores, code_res.bubble_scores
        )
        stages["binary_mask"] = full_mask
    timings["visualization_ms"] = round((time.perf_counter() - t5) * 1000.0, 2)
    timings["total_ms"] = round(sum(timings.values()), 2)

    return PipelineOutput(
        evaluation=evaluation,
        stage_timings_ms=timings,
        registration_method=reg.method_used,
        skew_angle_deg=round(reg.skew_angle_deg, 3),
        alignment_confidence=round(reg.confidence, 3),
        question_decisions=q_decisions,
        stages=stages,
    )


def _evaluation_to_flat_row(out: PipelineOutput) -> dict[str, object]:
    ev = out.evaluation
    return {
        "sheet_id": ev.sheet_id,
        "image_path": ev.image_path,
        "embedded_code": ev.code_result.raw_code or "",
        "decode_mode": ev.code_result.decode_mode_used,
        "code_status": ev.code_result.status,
        "roll_no": ev.code_result.roll_no or "",
        "candidate_name": ev.code_result.candidate_name,
        "booklet_set": ev.booklet_set,
        "set_source": ev.set_source,
        "total_score": ev.total_score,
        "max_possible_score": ev.max_possible_score,
        "percentage": ev.percentage,
        "correct_count": ev.correct_count,
        "wrong_count": ev.wrong_count,
        "unattempted_count": ev.unattempted_count,
        "multi_marked_count": ev.multi_marked_count,
        "low_contrast_count": ev.low_contrast_count,
        "registration_method": out.registration_method,
        "skew_angle_deg": out.skew_angle_deg,
        "review_required": ev.review_required,
        "flags": ";".join(ev.flags),
        "total_ms": out.stage_timings_ms.get("total_ms", 0.0),
    }


def _evaluation_to_json_dict(out: PipelineOutput) -> dict[str, object]:
    ev = out.evaluation
    return {
        **_evaluation_to_flat_row(out),
        "flags": ev.flags,
        "alignment_confidence": out.alignment_confidence,
        "stage_timings_ms": out.stage_timings_ms,
        "questions": {
            str(q): {
                "selected": qe.selected,
                "correct_answer": qe.correct_answer,
                "outcome": qe.outcome,
                "marks_awarded": qe.marks_awarded,
                "low_contrast": qe.low_contrast,
            }
            for q, qe in sorted(ev.question_results.items())
        },
    }


def export_batch_outputs(
    outputs: list[PipelineOutput],
    out_dir: Union[str, Path],
    save_stages: bool = False,
) -> Path:
    """Write results.csv, review_queue.csv, results.json, item_analysis.csv, and PNGs."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    annotated_dir = out_path / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    rows = [_evaluation_to_flat_row(o) for o in outputs]
    fieldnames = list(rows[0].keys()) if rows else [
        "sheet_id", "image_path", "embedded_code", "decode_mode", "code_status",
        "roll_no", "candidate_name", "booklet_set", "set_source", "total_score",
        "max_possible_score", "percentage", "correct_count", "wrong_count",
        "unattempted_count", "multi_marked_count", "low_contrast_count",
        "registration_method", "skew_angle_deg", "review_required", "flags", "total_ms",
    ]

    with (out_path / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    review_rows = [r for r in rows if r["review_required"]]
    with (out_path / "review_queue.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(review_rows)

    json_payload = [_evaluation_to_json_dict(o) for o in outputs]
    (out_path / "results.json").write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    # Item-wise statistics
    item_stats: dict[int, dict[str, int]] = {}
    for o in outputs:
        for q_num, qe in o.evaluation.question_results.items():
            bucket = item_stats.setdefault(
                q_num, {"correct": 0, "wrong": 0, "unattempted": 0, "multi_marked": 0, "total": 0}
            )
            bucket["total"] += 1
            if qe.outcome in ("CORRECT", "BONUS", "DROPPED_AWARDED"):
                bucket["correct"] += 1
            elif qe.outcome == "WRONG":
                bucket["wrong"] += 1
            elif qe.outcome == "MULTI_MARKED":
                bucket["multi_marked"] += 1
            else:
                bucket["unattempted"] += 1

    with (out_path / "item_analysis.csv").open("w", encoding="utf-8", newline="") as f:
        item_fields = [
            "question_number", "total_sheets", "correct", "wrong",
            "unattempted", "multi_marked", "accuracy_pct",
        ]
        writer = csv.DictWriter(f, fieldnames=item_fields)
        writer.writeheader()
        for q_num in sorted(item_stats):
            st = item_stats[q_num]
            acc = (st["correct"] / st["total"] * 100.0) if st["total"] > 0 else 0.0
            writer.writerow(
                {
                    "question_number": q_num,
                    "total_sheets": st["total"],
                    "correct": st["correct"],
                    "wrong": st["wrong"],
                    "unattempted": st["unattempted"],
                    "multi_marked": st["multi_marked"],
                    "accuracy_pct": round(acc, 2),
                }
            )

    for idx, o in enumerate(outputs, start=1):
        stem = o.evaluation.sheet_id or f"sheet_{idx:03d}"
        cv2.imwrite(str(annotated_dir / f"{stem}_graded.png"), o.stages["annotated"])
        if save_stages:
            stage_dir = out_path / "stages" / stem
            stage_dir.mkdir(parents=True, exist_ok=True)
            for s_name, img in o.stages.items():
                cv2.imwrite(str(stage_dir / f"{s_name}.png"), img)

    return out_path


def evaluate_batch(
    input_path: Union[str, Path],
    template: TemplateConfig,
    answer_key: AnswerKeyConfig,
    scoring: ScoringConfig,
    mapping_table: Optional[CodeMappingTable] = None,
    dip_params: Optional[DIPParamsConfig] = None,
    out_dir: Optional[Union[str, Path]] = None,
    save_stages: bool = False,
) -> list[PipelineOutput]:
    """Evaluate a single image file or all image files inside a directory."""
    src = Path(input_path)
    if src.is_file():
        image_paths = [src]
    elif src.is_dir():
        image_paths = sorted(
            p for p in src.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    else:
        raise FileNotFoundError(f"Input path does not exist: {src}")

    if not image_paths:
        raise ValueError(f"No supported image files found at: {src}")

    outputs: list[PipelineOutput] = []
    for img_path in image_paths:
        outputs.append(
            evaluate_sheet(
                source=img_path,
                template=template,
                answer_key=answer_key,
                scoring=scoring,
                mapping_table=mapping_table,
                dip_params=dip_params,
                sheet_id=img_path.stem,
                include_stages=save_stages,
            )
        )

    if out_dir is not None:
        export_batch_outputs(outputs, out_dir, save_stages=save_stages)

    return outputs
