"""Hybrid bubble localization, ring-eroded scoring, and dual-threshold row classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

from omr_eval.config import DIPParamsConfig, NormalizedBox, QuestionBlockSpec, TemplateConfig


@dataclass
class BubbleScore:
    """Computed geometric and photometric features for a single bubble ROI."""

    label: str
    cx: float
    cy: float
    radius_px: float
    fill_ratio: float
    intensity_drop: float
    mark_score: float


@dataclass
class RowDecision:
    """Decision for one MCQ row, code column, or set selector."""

    index: int
    status: Literal["ANSWERED", "UNATTEMPTED", "MULTI_MARKED"]
    selected_options: list[str]
    low_contrast: bool
    bubble_scores: list[BubbleScore] = field(default_factory=list)


def binarize_roi(
    roi_gray: np.ndarray, dip_params: DIPParamsConfig, radius_px: float = 14.0
) -> np.ndarray:
    """Binarize a grayscale ROI such that dark marks are 255 and paper background is 0."""
    h, w = roi_gray.shape[:2]
    # Ensure adaptive window spans ~2.5x bubble diameter so paper surrounds the bubble
    target_block = max(dip_params.adaptive_block_size, int(round(radius_px * 4.5)))
    if target_block % 2 == 0:
        target_block += 1
    block_size = min(target_block, max(3, (min(h, w) // 2) * 2 - 1))
    if block_size % 2 == 0:
        block_size = max(3, block_size - 1)

    method = dip_params.adaptive_method
    if method == "gaussian":
        return cv2.adaptiveThreshold(
            roi_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            dip_params.adaptive_c,
        )
    if method == "mean":
        return cv2.adaptiveThreshold(
            roi_gray,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            dip_params.adaptive_c,
        )
    if method == "sauvola":
        thresh = threshold_sauvola(roi_gray, window_size=block_size, k=0.2)
        return np.where(roi_gray < thresh, 255, 0).astype(np.uint8)
    if method == "otsu_block":
        _, binary = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return binary
    raise ValueError(f"Unsupported adaptive_method: {method}")


def _estimate_axis_shift(
    profile: np.ndarray,
    nominal_positions: list[float],
    radius_px: float,
    max_shift_px: int,
) -> int:
    """Find bounded 1D translation maximizing correlation between dark projection and grid centers."""
    if max_shift_px <= 0 or len(profile) == 0 or not nominal_positions:
        return 0

    length = len(profile)
    # Build synthetic expected peaks at nominal positions
    expected = np.zeros(length, dtype=np.float32)
    sigma = max(2.0, radius_px * 0.55)
    xs = np.arange(length, dtype=np.float32)
    for pos in nominal_positions:
        expected += np.exp(-0.5 * ((xs - pos) / sigma) ** 2)

    prof_f = profile.astype(np.float32)
    prof_f = prof_f - float(np.mean(prof_f))
    if float(np.std(prof_f)) < 1e-5:
        return 0

    best_shift = 0
    best_corr = -1e18
    for shift in range(-max_shift_px, max_shift_px + 1):
        if shift == 0:
            shifted_prof = prof_f
        elif shift > 0:
            shifted_prof = np.pad(prof_f[shift:], (0, shift), mode="constant")
        else:
            s = -shift
            shifted_prof = np.pad(prof_f[:-s], (s, 0), mode="constant")
        corr = float(np.dot(shifted_prof, expected))
        if corr > best_corr:
            best_corr = corr
            best_shift = shift
    return best_shift


def _refine_centers_hybrid(
    roi_bin: np.ndarray,
    nominal_grid: list[list[tuple[float, float]]],
    radius_px: float,
    max_shift_ratio: float,
) -> list[list[tuple[float, float]]]:
    """Refine bubble centers locally via 1D projection alignment + small contour snapping."""
    h, w = roi_bin.shape[:2]
    if not nominal_grid or not nominal_grid[0]:
        return nominal_grid

    num_rows = len(nominal_grid)
    num_cols = len(nominal_grid[0])

    # Estimate spacing to keep shift safely inside a fraction of cell spacing
    if num_cols > 1:
        col_step = abs(nominal_grid[0][1][0] - nominal_grid[0][0][0])
    else:
        col_step = w
    if num_rows > 1:
        row_step = abs(nominal_grid[1][0][1] - nominal_grid[0][0][1])
    else:
        row_step = h

    max_dx = int(round(min(radius_px * 1.4, col_step * min(max_shift_ratio, 0.40))))
    max_dy = int(round(min(radius_px * 1.1, row_step * min(max_shift_ratio, 0.40))))

    x_nominal = [pt[0] for pt in nominal_grid[0]]
    y_nominal = [row[0][1] for row in nominal_grid]

    proj_x = np.mean(roi_bin > 0, axis=0)
    proj_y = np.mean(roi_bin > 0, axis=1)

    dx = _estimate_axis_shift(proj_x, x_nominal, radius_px, max_dx)
    dy = _estimate_axis_shift(proj_y, y_nominal, radius_px, max_dy)

    # Extract circular contours for fine per-bubble snapping
    contours, _ = cv2.findContours(roi_bin, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    circle_centers: list[tuple[float, float]] = []
    min_a = np.pi * (radius_px * 0.45) ** 2
    max_a = np.pi * (radius_px * 1.65) ** 2
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if not (min_a <= area <= max_a):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh == 0:
            continue
        aspect = bw / float(bh)
        if not (0.65 <= aspect <= 1.45):
            continue
        m = cv2.moments(cnt)
        if m["m00"] > 1e-5:
            circle_centers.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))

    snap_radius = radius_px * 0.65
    refined: list[list[tuple[float, float]]] = []
    for row in nominal_grid:
        refined_row: list[tuple[float, float]] = []
        for cx, cy in row:
            ncx = float(np.clip(cx + dx, 0, w - 1))
            ncy = float(np.clip(cy + dy, 0, h - 1))
            if circle_centers:
                best_d = snap_radius
                snap_pt = (ncx, ncy)
                for ccx, ccy in circle_centers:
                    d = float(np.hypot(ccx - ncx, ccy - ncy))
                    if d < best_d:
                        best_d = d
                        snap_pt = (ccx, ccy)
                ncx, ncy = snap_pt
            refined_row.append((ncx, ncy))
        refined.append(refined_row)
    return refined


def score_bubble(
    roi_gray: np.ndarray,
    roi_bin: np.ndarray,
    cx: float,
    cy: float,
    radius_px: float,
    label: str,
    dip_params: DIPParamsConfig,
) -> BubbleScore:
    """Compute ring-eroded fill ratio and local annular intensity drop for a single bubble."""
    h, w = roi_gray.shape[:2]
    r_in = max(2, int(round(radius_px * dip_params.inner_mask_shrink)))
    r_ann_in = max(r_in + 1, int(round(radius_px * dip_params.annulus_inner_ratio)))
    r_ann_out = max(r_ann_in + 2, int(round(radius_px * dip_params.annulus_outer_ratio)))

    x0 = max(0, int(np.floor(cx - r_ann_out)))
    y0 = max(0, int(np.floor(cy - r_ann_out)))
    x1 = min(w, int(np.ceil(cx + r_ann_out + 1)))
    y1 = min(h, int(np.ceil(cy + r_ann_out + 1)))

    patch_gray = roi_gray[y0:y1, x0:x1]
    patch_bin = roi_bin[y0:y1, x0:x1]
    if patch_gray.size == 0:
        return BubbleScore(label, cx, cy, radius_px, 0.0, 0.0, 0.0)

    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2

    inner_mask = dist_sq <= (r_in**2)
    annulus_mask = (dist_sq >= (r_ann_in**2)) & (dist_sq <= (r_ann_out**2))

    if not np.any(inner_mask):
        return BubbleScore(label, cx, cy, radius_px, 0.0, 0.0, 0.0)

    fill_ratio = float(np.mean(patch_bin[inner_mask] > 0))
    inner_vals = patch_gray[inner_mask]
    # 80th percentile interior intensity ignores thin printed glyphs (A/B/C/D) inside empty bubbles
    # while dropping sharply when the bubble interior is genuinely shaded.
    inner_repr = float(np.percentile(inner_vals, 80))

    if np.any(annulus_mask):
        # Use upper-75% pixels in annulus so nearby lines/text do not darken local paper estimate
        ann_vals = patch_gray[annulus_mask]
        paper_mean = float(np.percentile(ann_vals, 75))
    else:
        paper_mean = 245.0

    intensity_drop = float(np.clip((paper_mean - inner_repr) / max(paper_mean, 1.0), 0.0, 1.0))

    w_sum = dip_params.weight_fill_ratio + dip_params.weight_intensity_drop
    mark_score = (
        dip_params.weight_fill_ratio * fill_ratio
        + dip_params.weight_intensity_drop * intensity_drop
    ) / w_sum

    return BubbleScore(
        label=label,
        cx=cx,
        cy=cy,
        radius_px=radius_px,
        fill_ratio=fill_ratio,
        intensity_drop=intensity_drop,
        mark_score=float(mark_score),
    )


def classify_row(
    scores: list[BubbleScore],
    dip_params: DIPParamsConfig,
    row_index: int,
) -> RowDecision:
    """Apply dual-threshold row-relative scoring to classify a row of bubbles."""
    if not scores:
        return RowDecision(
            index=row_index, status="UNATTEMPTED", selected_options=[], low_contrast=False
        )

    ranked = sorted(scores, key=lambda b: b.mark_score, reverse=True)
    s1 = ranked[0].mark_score
    s2 = ranked[1].mark_score if len(ranked) > 1 else 0.0

    if s1 < dip_params.t_low:
        return RowDecision(
            index=row_index,
            status="UNATTEMPTED",
            selected_options=[],
            low_contrast=False,
            bubble_scores=scores,
        )

    is_double_high = len(ranked) > 1 and s1 >= dip_params.t_high and s2 >= dip_params.t_high
    is_ambiguous_close = (
        len(ranked) > 1 and s2 >= dip_params.t_mid and (s1 - s2) < dip_params.delta_margin
    )
    if is_double_high or is_ambiguous_close:
        thresh_sel = dip_params.t_high if is_double_high else dip_params.t_mid
        selected = [b.label for b in scores if b.mark_score >= thresh_sel]
        if len(selected) < 2 and len(ranked) >= 2:
            selected = [ranked[0].label, ranked[1].label]
        return RowDecision(
            index=row_index,
            status="MULTI_MARKED",
            selected_options=selected,
            low_contrast=False,
            bubble_scores=scores,
        )

    if s1 >= dip_params.t_high:
        return RowDecision(
            index=row_index,
            status="ANSWERED",
            selected_options=[ranked[0].label],
            low_contrast=False,
            bubble_scores=scores,
        )

    # Faint band: [t_low, t_high) requires clear dominance over second-highest bubble
    if (s1 - s2) >= dip_params.delta_faint:
        return RowDecision(
            index=row_index,
            status="ANSWERED",
            selected_options=[ranked[0].label],
            low_contrast=True,
            bubble_scores=scores,
        )

    return RowDecision(
        index=row_index,
        status="UNATTEMPTED",
        selected_options=[],
        low_contrast=False,
        bubble_scores=scores,
    )


def classify_matrix_roi(
    aligned_gray: np.ndarray,
    box: NormalizedBox,
    num_rows: int,
    num_cols: int,
    labels_per_decision: list[str],
    bubble_radius_ratio: float,
    dip_params: DIPParamsConfig,
    orientation: Literal["row_per_question", "col_per_question"] = "row_per_question",
    start_index: int = 1,
) -> tuple[list[RowDecision], np.ndarray, tuple[int, int, int, int]]:
    """Classify an entire bubble matrix inside `box` and return decisions + ROI binary mask."""
    img_h, img_w = aligned_gray.shape[:2]
    x1, y1, x2, y2 = box.to_pixels(img_w, img_h)
    roi_gray = aligned_gray[y1:y2, x1:x2]
    roi_h, roi_w = roi_gray.shape[:2]

    radius_px = max(4.0, bubble_radius_ratio * float(img_w))
    roi_bin = binarize_roi(roi_gray, dip_params, radius_px=radius_px)
    if radius_px >= 8.0:
        roi_bin = cv2.morphologyEx(
            roi_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )

    cell_w = roi_w / float(num_cols)
    cell_h = roi_h / float(num_rows)

    nominal_grid: list[list[tuple[float, float]]] = []
    for r_idx in range(num_rows):
        row_pts: list[tuple[float, float]] = []
        for c_idx in range(num_cols):
            cx = (c_idx + 0.5) * cell_w
            cy = (r_idx + 0.5) * cell_h
            row_pts.append((cx, cy))
        nominal_grid.append(row_pts)

    if dip_params.enable_hybrid_refinement:
        centers = _refine_centers_hybrid(
            roi_bin, nominal_grid, radius_px, dip_params.refinement_max_shift_ratio
        )
    else:
        centers = nominal_grid

    decisions: list[RowDecision] = []
    if orientation == "row_per_question":
        for r_idx in range(num_rows):
            row_scores: list[BubbleScore] = []
            for c_idx in range(num_cols):
                cx, cy = centers[r_idx][c_idx]
                b_score = score_bubble(
                    roi_gray, roi_bin, cx, cy, radius_px, labels_per_decision[c_idx], dip_params
                )
                # Shift coordinates back to full canonical frame for visual overlays
                b_score.cx += x1
                b_score.cy += y1
                row_scores.append(b_score)
            decisions.append(classify_row(row_scores, dip_params, start_index + r_idx))
    else:
        for c_idx in range(num_cols):
            col_scores: list[BubbleScore] = []
            for r_idx in range(num_rows):
                cx, cy = centers[r_idx][c_idx]
                b_score = score_bubble(
                    roi_gray, roi_bin, cx, cy, radius_px, labels_per_decision[r_idx], dip_params
                )
                b_score.cx += x1
                b_score.cy += y1
                col_scores.append(b_score)
            decisions.append(classify_row(col_scores, dip_params, start_index + c_idx))

    return decisions, roi_bin, (x1, y1, x2, y2)


def classify_question_blocks(
    aligned_gray: np.ndarray,
    template: TemplateConfig,
    dip_params: DIPParamsConfig,
) -> tuple[dict[int, RowDecision], np.ndarray]:
    """Classify all MCQ blocks defined in `template` and assemble full binary mask."""
    decisions_by_q: dict[int, RowDecision] = {}
    full_mask = np.zeros_like(aligned_gray, dtype=np.uint8)

    for block in template.question_blocks:
        if block.orientation == "row_per_question":
            num_rows = block.num_questions
            num_cols = len(block.options)
        else:
            num_rows = len(block.options)
            num_cols = block.num_questions

        block_decisions, roi_bin, (x1, y1, x2, y2) = classify_matrix_roi(
            aligned_gray=aligned_gray,
            box=block.box,
            num_rows=num_rows,
            num_cols=num_cols,
            labels_per_decision=block.options,
            bubble_radius_ratio=block.bubble_radius_ratio,
            dip_params=dip_params,
            orientation=block.orientation,
            start_index=block.start_question,
        )
        full_mask[y1:y2, x1:x2] = roi_bin
        for dec in block_decisions:
            decisions_by_q[dec.index] = dec

    return decisions_by_q, full_mask


def classify_set_bubble(
    aligned_gray: np.ndarray,
    template: TemplateConfig,
    dip_params: DIPParamsConfig,
) -> tuple[str, bool, list[str], list[BubbleScore]]:
    """Detect marked Question Paper Set (A, B, C, D) from `template.set_region`."""
    spec = template.set_region
    if not spec.enabled or spec.source != "bubble" or spec.box is None:
        return spec.default_set, False, [], []

    if spec.orientation == "horizontal":
        num_rows, num_cols = 1, len(spec.sets)
        orientation: Literal["row_per_question", "col_per_question"] = "row_per_question"
    else:
        num_rows, num_cols = len(spec.sets), 1
        orientation = "col_per_question"

    decisions, _, _ = classify_matrix_roi(
        aligned_gray=aligned_gray,
        box=spec.box,
        num_rows=num_rows,
        num_cols=num_cols,
        labels_per_decision=spec.sets,
        bubble_radius_ratio=spec.bubble_radius_ratio,
        dip_params=dip_params,
        orientation=orientation,
        start_index=0,
    )
    dec = decisions[0]
    if dec.status == "ANSWERED" and len(dec.selected_options) == 1:
        return dec.selected_options[0], False, [], dec.bubble_scores
    return spec.default_set, True, ["AMBIGUOUS_SET"], dec.bubble_scores
