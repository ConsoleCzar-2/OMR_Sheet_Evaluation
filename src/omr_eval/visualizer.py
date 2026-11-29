"""Diagnostic visualization: stage snapshots, grid overlays, and graded OMR annotations."""

from __future__ import annotations

import cv2
import numpy as np

from omr_eval.bubble_classifier import BubbleScore, RowDecision
from omr_eval.config import TemplateConfig
from omr_eval.evaluator import SheetEvaluation


def render_grid_overlay(
    aligned_bgr: np.ndarray,
    template: TemplateConfig,
    question_decisions: dict[int, RowDecision],
    set_scores: list[BubbleScore],
    code_scores: list[BubbleScore],
) -> np.ndarray:
    """Draw ROI bounding boxes and refined bubble centers on the aligned sheet."""
    canvas = aligned_bgr.copy()
    h, w = canvas.shape[:2]

    if template.code_region.enabled:
        x1, y1, x2, y2 = template.code_region.box.to_pixels(w, h)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 120, 0), 2)
        if template.code_region.qr_box is not None:
            qx1, qy1, qx2, qy2 = template.code_region.qr_box.to_pixels(w, h)
            cv2.rectangle(canvas, (qx1, qy1), (qx2, qy2), (180, 0, 180), 2)

    if template.set_region.enabled and template.set_region.box is not None:
        sx1, sy1, sx2, sy2 = template.set_region.box.to_pixels(w, h)
        cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), (0, 165, 255), 2)

    for block in template.question_blocks:
        bx1, by1, bx2, by2 = block.box.to_pixels(w, h)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (200, 160, 0), 2)

    for b in code_scores + set_scores:
        cv2.circle(canvas, (int(round(b.cx)), int(round(b.cy))), int(round(b.radius_px)), (200, 100, 0), 1)

    for dec in question_decisions.values():
        for b in dec.bubble_scores:
            cv2.circle(canvas, (int(round(b.cx)), int(round(b.cy))), int(round(b.radius_px)), (0, 180, 180), 1)

    return canvas


def render_annotated_sheet(
    aligned_bgr: np.ndarray,
    evaluation: SheetEvaluation,
    question_decisions: dict[int, RowDecision],
    set_scores: list[BubbleScore],
    code_scores: list[BubbleScore],
    registration_method: str,
) -> np.ndarray:
    """Render color-coded question evaluations and a diagnostic summary banner."""
    body = aligned_bgr.copy()

    # Highlight code & set bubbles subtly
    for b in code_scores:
        if b.mark_score >= 0.35:
            cv2.circle(body, (int(round(b.cx)), int(round(b.cy))), int(round(b.radius_px)), (180, 0, 180), 2)
    for b in set_scores:
        if b.label == evaluation.booklet_set:
            cv2.circle(body, (int(round(b.cx)), int(round(b.cy))), int(round(b.radius_px)), (180, 120, 0), 2)

    # Color code question bubbles: Green=correct, Red=wrong, Blue=true key, Orange=multi-mark
    for q_num, q_eval in evaluation.question_results.items():
        dec = question_decisions.get(q_num)
        if not dec:
            continue
        score_by_label = {b.label: b for b in dec.bubble_scores}

        if q_eval.outcome == "CORRECT" and q_eval.selected:
            b = score_by_label.get(q_eval.selected[0])
            if b:
                cv2.circle(body, (int(round(b.cx)), int(round(b.cy))), int(round(b.radius_px)), (0, 180, 0), 3)
        elif q_eval.outcome == "WRONG":
            for sel in q_eval.selected:
                b = score_by_label.get(sel)
                if b:
                    cv2.circle(body, (int(round(b.cx)), int(round(b.cy))), int(round(b.radius_px)), (0, 0, 220), 3)
            if q_eval.correct_answer and q_eval.correct_answer in score_by_label:
                tb = score_by_label[q_eval.correct_answer]
                cv2.circle(body, (int(round(tb.cx)), int(round(tb.cy))), int(round(tb.radius_px + 3)), (220, 110, 0), 2)
        elif q_eval.outcome == "MULTI_MARKED":
            for sel in q_eval.selected:
                b = score_by_label.get(sel)
                if b:
                    cv2.circle(body, (int(round(b.cx)), int(round(b.cy))), int(round(b.radius_px)), (0, 140, 255), 3)
            if q_eval.correct_answer and q_eval.correct_answer in score_by_label:
                tb = score_by_label[q_eval.correct_answer]
                cv2.circle(body, (int(round(tb.cx)), int(round(tb.cy))), int(round(tb.radius_px + 3)), (220, 110, 0), 2)
        elif q_eval.outcome == "UNATTEMPTED":
            if q_eval.correct_answer and q_eval.correct_answer in score_by_label:
                tb = score_by_label[q_eval.correct_answer]
                cv2.circle(body, (int(round(tb.cx)), int(round(tb.cy))), int(round(tb.radius_px)), (220, 110, 0), 2)

    # Prepend summary banner so original sheet content is never occluded
    h, w = body.shape[:2]
    banner_h = 84
    banner_color = (40, 45, 130) if evaluation.review_required else (35, 95, 45)
    banner = np.full((banner_h, w, 3), banner_color, dtype=np.uint8)

    code_txt = evaluation.code_result.raw_code or "NONE"
    roll_txt = evaluation.code_result.roll_no or "UNMAPPED"
    line1 = (
        f"Code: {code_txt} -> Roll No: {roll_txt} | Set: {evaluation.booklet_set} | "
        f"Score: {evaluation.total_score}/{evaluation.max_possible_score} ({evaluation.percentage:.1f}%)"
    )
    flags_txt = ", ".join(evaluation.flags) if evaluation.flags else "NONE"
    line2 = (
        f"Align: {registration_method} | ID Status: {evaluation.code_result.status} | "
        f"C:{evaluation.correct_count} W:{evaluation.wrong_count} "
        f"U:{evaluation.unattempted_count} M:{evaluation.multi_marked_count} | Flags: {flags_txt}"
    )

    font_scale = max(0.48, min(0.75, w / 1800.0))
    cv2.putText(banner, line1, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(banner, line2, (18, 66), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, (230, 240, 255), 1, cv2.LINE_AA)

    return np.vstack([banner, body])
