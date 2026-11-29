"""Geometric registration: corner fiducial markers, page contour homography, and Hough deskew."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import cv2
import numpy as np

from omr_eval.config import NormalizedBox, TemplateConfig


@dataclass
class RegistrationResult:
    """Aligned canonical OMR image and geometric transformation metadata."""

    aligned_gray: np.ndarray
    aligned_bgr: np.ndarray
    method_used: Literal["fiducials", "page_contour", "hough_deskew", "resize_only"]
    src_corners: Optional[np.ndarray]
    skew_angle_deg: float
    confidence: float
    flags: list[str] = field(default_factory=list)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 2D points into [top-left, top-right, bottom-right, bottom-left]."""
    pts_arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)

    s = pts_arr.sum(axis=1)
    diff = np.diff(pts_arr, axis=1).reshape(-1)

    ordered[0] = pts_arr[np.argmin(s)]      # Top-left
    ordered[2] = pts_arr[np.argmax(s)]      # Bottom-right
    ordered[1] = pts_arr[np.argmin(diff)]   # Top-right
    ordered[3] = pts_arr[np.argmax(diff)]   # Bottom-left
    return ordered


def _corners_from_box(box: NormalizedBox, width: int, height: int) -> np.ndarray:
    x1, y1, x2, y2 = box.to_pixels(width, height)
    return np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=np.float32,
    )


def _is_valid_quad(corners: np.ndarray, img_w: int, img_h: int, min_span_ratio: float = 0.35) -> bool:
    """Check convexity, non-degeneracy, and minimum spatial span of 4 ordered corners."""
    pts = corners.reshape(-1, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(pts):
        return False

    top_w = float(np.linalg.norm(corners[1] - corners[0]))
    bot_w = float(np.linalg.norm(corners[2] - corners[3]))
    left_h = float(np.linalg.norm(corners[3] - corners[0]))
    right_h = float(np.linalg.norm(corners[2] - corners[1]))

    if min(top_w, bot_w) < img_w * min_span_ratio:
        return False
    if min(left_h, right_h) < img_h * min_span_ratio:
        return False

    area = cv2.contourArea(pts)
    return area >= (img_w * img_h * (min_span_ratio**2) * 0.7)


def _warp_images(
    gray: np.ndarray,
    bgr: np.ndarray,
    src_corners: np.ndarray,
    dst_corners: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = cv2.getPerspectiveTransform(src_corners.astype(np.float32), dst_corners.astype(np.float32))
    aligned_gray = cv2.warpPerspective(
        gray, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=255
    )
    aligned_bgr = cv2.warpPerspective(
        bgr, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)
    )
    return aligned_gray, aligned_bgr


def _detect_corner_fiducials(
    normalized_gray: np.ndarray,
    template: TemplateConfig,
) -> Optional[np.ndarray]:
    """Detect 4 corner fiducial markers (squares or concentric bullseye circles)."""
    spec = template.fiducials
    if not spec.enabled:
        return None

    h, w = normalized_gray.shape[:2]
    img_area = float(h * w)
    _, thresh = cv2.threshold(normalized_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return None

    hier = hierarchy[0]
    target_box = spec.target_box or NormalizedBox(x=0.03, y=0.03, w=0.94, h=0.94)
    expected_pts = np.array(
        [
            [target_box.x * w, target_box.y * h],
            [(target_box.x + target_box.w) * w, target_box.y * h],
            [(target_box.x + target_box.w) * w, (target_box.y + target_box.h) * h],
            [target_box.x * w, (target_box.y + target_box.h) * h],
        ],
        dtype=np.float32,
    )

    search_rx = spec.quadrant_search_fraction * w
    search_ry = spec.quadrant_search_fraction * h

    candidates: list[tuple[float, float, float]] = []  # (cx, cy, quality_score)
    for idx, cnt in enumerate(contours):
        # Skip inner child rings of bullseyes; evaluate outer or top-level contours
        parent_idx = hier[idx][3]
        if parent_idx != -1:
            continue

        area = float(cv2.contourArea(cnt))
        area_ratio = area / img_area
        if not (spec.min_area_ratio <= area_ratio <= spec.max_area_ratio):
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh <= 0 or bw <= 0:
            continue
        aspect = bw / float(bh)
        if not (spec.aspect_ratio_min <= aspect <= spec.aspect_ratio_max):
            continue

        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / max(hull_area, 1.0)
        if solidity < 0.55:
            continue

        moments = cv2.moments(cnt)
        if moments["m00"] <= 1e-5:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        # Bonus only for genuine concentric bullseye markers (nested inner dot: child has child)
        child_idx = hier[idx][2]
        has_bullseye = child_idx != -1 and hier[child_idx][2] != -1
        aspect_score = 1.0 - min(abs(1.0 - aspect), 0.9)
        quality = solidity * aspect_score + (0.25 if has_bullseye else 0.0)
        candidates.append((cx, cy, quality))

    if len(candidates) < 4:
        return None

    chosen: list[np.ndarray] = []
    for corner_xy in expected_pts:
        best_pt: Optional[np.ndarray] = None
        best_score = -1e9
        for cx, cy, qual in candidates:
            dx = abs(cx - corner_xy[0])
            dy = abs(cy - corner_xy[1])
            if dx > search_rx or dy > search_ry:
                continue
            dist_norm = float(np.hypot(dx / max(search_rx, 1.0), dy / max(search_ry, 1.0)))
            score = qual - 1.25 * dist_norm
            if score > best_score:
                best_score = score
                best_pt = np.array([cx, cy], dtype=np.float32)
        if best_pt is None:
            return None
        chosen.append(best_pt)

    ordered = order_corners(np.array(chosen, dtype=np.float32))
    # Reject duplicates
    for i in range(4):
        for j in range(i + 1, 4):
            if np.linalg.norm(ordered[i] - ordered[j]) < min(w, h) * 0.15:
                return None

    if not _is_valid_quad(ordered, w, h, min_span_ratio=0.35):
        return None
    return ordered


def _detect_page_contour(raw_gray: np.ndarray) -> Optional[np.ndarray]:
    """Detect outer 4-corner paper boundary when sheet sits on a contrasting background."""
    h, w = raw_gray.shape[:2]
    img_area = float(h * w)
    blurred = cv2.GaussianBlur(raw_gray, (5, 5), 0)

    candidates: list[np.ndarray] = []

    # Branch A: Canny edges + dilation
    edges = cv2.Canny(blurred, 40, 140)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    cnts_edge, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates.extend(cnts_edge)

    # Branch B: Otsu bright sheet mask (1-px dark frame closes polygons when 1 paper edge touches image frame)
    _, bright_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright_mask = cv2.morphologyEx(
        bright_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    )
    if float(np.mean(bright_mask > 0)) < 0.85:
        bright_framed = cv2.copyMakeBorder(bright_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        cnts_otsu, _ = cv2.findContours(bright_framed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts_otsu = [np.clip(c - 1, [0, 0], [w - 1, h - 1]) for c in cnts_otsu]
    else:
        cnts_otsu, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates.extend(cnts_otsu)

    best_quad: Optional[np.ndarray] = None
    best_area = 0.0

    for cnt in sorted(candidates, key=cv2.contourArea, reverse=True)[:15]:
        area = float(cv2.contourArea(cnt))
        if area < img_area * 0.25 or area > img_area * 0.985:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = None
        for eps_f in (0.025, 0.035):
            cand_approx = cv2.approxPolyDP(cnt, eps_f * peri, True)
            if len(cand_approx) == 4:
                approx = cand_approx
                break
        if approx is None:
            continue
        ordered = order_corners(approx.reshape(4, 2))
        if not _is_valid_quad(ordered, w, h, min_span_ratio=0.35):
            continue
        if area > best_area:
            best_area = area
            best_quad = ordered

    return best_quad


def _estimate_hough_skew(normalized_gray: np.ndarray) -> tuple[float, float]:
    """Estimate dominant skew angle in [-20, 20] degrees and consistency confidence."""
    edges = cv2.Canny(normalized_gray, 50, 150, apertureSize=3)
    min_len = max(30, int(min(normalized_gray.shape[:2]) * 0.06))
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180.0, threshold=60, minLineLength=min_len, maxLineGap=12
    )
    if lines is None or len(lines) == 0:
        return 0.0, 0.35

    angles: list[float] = []
    weights: list[float] = []
    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = line
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 1e-3:
            continue
        deg = float(np.degrees(np.arctan2(dy, dx)))
        # Fold angle into [-45, 45] around horizontal or vertical axis
        while deg > 45.0:
            deg -= 90.0
        while deg < -45.0:
            deg += 90.0
        if abs(deg) <= 20.0:
            angles.append(deg)
            weights.append(length)

    if len(angles) < 3:
        return 0.0, 0.45

    arr = np.array(angles, dtype=np.float32)
    w_arr = np.array(weights, dtype=np.float32)
    order = np.argsort(arr)
    arr_s = arr[order]
    w_s = w_arr[order]
    cum_w = np.cumsum(w_s)
    median_idx = int(np.searchsorted(cum_w, cum_w[-1] * 0.5))
    median_angle = float(arr_s[min(median_idx, len(arr_s) - 1)])

    spread = float(np.std(arr))
    confidence = float(np.clip(1.0 - (spread / 10.0), 0.4, 0.95))
    return median_angle, confidence


def _compute_skew_from_corners(corners: np.ndarray) -> float:
    top_edge = corners[1] - corners[0]
    return float(np.degrees(np.arctan2(top_edge[1], top_edge[0])))


def register_sheet(
    normalized_gray: np.ndarray,
    raw_gray: np.ndarray,
    oriented_bgr: np.ndarray,
    template: TemplateConfig,
    enable_registration: bool = True,
) -> RegistrationResult:
    """Align OMR sheet to canonical dimensions using a 3-tier registration cascade."""
    w_out = template.canonical_width
    h_out = template.canonical_height
    h_in, w_in = normalized_gray.shape[:2]

    if not enable_registration:
        interp = cv2.INTER_AREA if (w_in > w_out or h_in > h_out) else cv2.INTER_LINEAR
        aligned_gray = cv2.resize(normalized_gray, (w_out, h_out), interpolation=interp)
        aligned_bgr = cv2.resize(oriented_bgr, (w_out, h_out), interpolation=interp)
        src_corners = np.array(
            [[0.0, 0.0], [w_in - 1.0, 0.0], [w_in - 1.0, h_in - 1.0], [0.0, h_in - 1.0]],
            dtype=np.float32,
        )
        return RegistrationResult(
            aligned_gray=aligned_gray,
            aligned_bgr=aligned_bgr,
            method_used="bypassed",
            src_corners=src_corners,
            skew_angle_deg=0.0,
            confidence=0.25,
            flags=[],
        )

    # Tier 1: Corner fiducial markers
    fid_corners = _detect_corner_fiducials(normalized_gray, template)
    if fid_corners is not None:
        target_box = template.fiducials.target_box or NormalizedBox(x=0.03, y=0.03, w=0.94, h=0.94)
        dst_corners = _corners_from_box(target_box, w_out, h_out)
        aligned_gray, aligned_bgr = _warp_images(
            normalized_gray, oriented_bgr, fid_corners, dst_corners, w_out, h_out
        )
        skew_deg = _compute_skew_from_corners(fid_corners)
        return RegistrationResult(
            aligned_gray=aligned_gray,
            aligned_bgr=aligned_bgr,
            method_used="fiducials",
            src_corners=fid_corners,
            skew_angle_deg=skew_deg,
            confidence=0.98,
            flags=[],
        )

    # Tier 2: Outer page-border contour homography
    if template.fiducials.fallback_to_page_contour:
        page_corners = _detect_page_contour(raw_gray)
        if page_corners is not None:
            dst_corners = np.array(
                [[0, 0], [w_out - 1, 0], [w_out - 1, h_out - 1], [0, h_out - 1]],
                dtype=np.float32,
            )
            aligned_gray, aligned_bgr = _warp_images(
                normalized_gray, oriented_bgr, page_corners, dst_corners, w_out, h_out
            )
            skew_deg = _compute_skew_from_corners(page_corners)
            return RegistrationResult(
                aligned_gray=aligned_gray,
                aligned_bgr=aligned_bgr,
                method_used="page_contour",
                src_corners=page_corners,
                skew_angle_deg=skew_deg,
                confidence=0.90,
                flags=[],
            )

    # Tier 3: Hough-line affine deskew + canonical resize
    if template.fiducials.fallback_to_hough_deskew:
        skew_deg, confidence = _estimate_hough_skew(normalized_gray)
        if abs(skew_deg) >= 0.35:
            center = (w_in / 2.0, h_in / 2.0)
            rot_mat = cv2.getRotationMatrix2D(center, skew_deg, 1.0)
            deskewed_gray = cv2.warpAffine(
                normalized_gray, rot_mat, (w_in, h_in), flags=cv2.INTER_LINEAR, borderValue=255
            )
            deskewed_bgr = cv2.warpAffine(
                oriented_bgr,
                rot_mat,
                (w_in, h_in),
                flags=cv2.INTER_LINEAR,
                borderValue=(255, 255, 255),
            )
        else:
            deskewed_gray = normalized_gray
            deskewed_bgr = oriented_bgr

        aligned_gray = cv2.resize(deskewed_gray, (w_out, h_out), interpolation=cv2.INTER_LINEAR)
        aligned_bgr = cv2.resize(deskewed_bgr, (w_out, h_out), interpolation=cv2.INTER_LINEAR)
        flags = ["ALIGNMENT_LOW_CONFIDENCE"] if confidence < 0.6 else []
        return RegistrationResult(
            aligned_gray=aligned_gray,
            aligned_bgr=aligned_bgr,
            method_used="hough_deskew",
            src_corners=None,
            skew_angle_deg=skew_deg,
            confidence=confidence,
            flags=flags,
        )

    aligned_gray = cv2.resize(normalized_gray, (w_out, h_out), interpolation=cv2.INTER_LINEAR)
    aligned_bgr = cv2.resize(oriented_bgr, (w_out, h_out), interpolation=cv2.INTER_LINEAR)
    return RegistrationResult(
        aligned_gray=aligned_gray,
        aligned_bgr=aligned_bgr,
        method_used="resize_only",
        src_corners=None,
        skew_angle_deg=0.0,
        confidence=0.5,
        flags=["ALIGNMENT_LOW_CONFIDENCE"],
    )
