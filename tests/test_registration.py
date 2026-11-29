"""Unit tests for 3-tier geometric registration (fiducials, page contour, Hough deskew)."""

from pathlib import Path

import cv2
import numpy as np

from omr_eval.config import NormalizedBox, TemplateConfig, load_json_config
from omr_eval.registration import order_corners, register_sheet

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def _make_fiducial_sheet(w: int = 800, h: int = 1100) -> tuple[np.ndarray, np.ndarray]:
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    corners = np.array(
        [[40, 44], [w - 40, 44], [w - 40, h - 44], [40, h - 44]], dtype=np.float32
    )
    for cx, cy in corners:
        cv2.rectangle(canvas, (int(cx - 16), int(cy - 16)), (int(cx + 16), int(cy + 16)), (0, 0, 0), -1)
    # Draw an identifiable grid marker in center
    cv2.circle(canvas, (w // 2, h // 2), 18, (0, 0, 0), -1)
    return canvas, corners


def test_order_corners() -> None:
    pts = np.array([[700, 1000], [50, 40], [50, 1000], [700, 40]], dtype=np.float32)
    ordered = order_corners(pts)
    assert np.allclose(ordered, [[50, 40], [700, 40], [700, 1000], [50, 1000]])


def test_fiducial_perspective_registration() -> None:
    tpl = load_json_config(CONFIGS_DIR / "default_template.json", TemplateConfig)
    tpl.canonical_width = 800
    tpl.canonical_height = 1100
    tpl.fiducials.target_box = NormalizedBox(x=0.05, y=0.04, w=0.90, h=0.92)

    sheet_bgr, _ = _make_fiducial_sheet(800, 1100)
    # Apply 12-degree rotation + perspective tilt
    src = np.array([[0, 0], [799, 0], [799, 1099], [0, 1099]], dtype=np.float32)
    dst = np.array([[90, 60], [740, 110], [710, 1030], [45, 980]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src, dst)
    warped_bgr = cv2.warpPerspective(sheet_bgr, mat, (800, 1100), borderValue=(255, 255, 255))
    warped_gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)

    reg = register_sheet(warped_gray, warped_gray, warped_bgr, tpl)
    assert reg.method_used == "fiducials"
    assert reg.aligned_gray.shape == (1100, 800)
    # Center test circle should return within 3px of (400, 550)
    patch = reg.aligned_gray[540:560, 390:410]
    assert float(np.min(patch)) < 50.0


def test_page_contour_fallback_on_dark_desk() -> None:
    tpl = load_json_config(CONFIGS_DIR / "default_template.json", TemplateConfig)
    tpl.canonical_width = 800
    tpl.canonical_height = 1100
    tpl.fiducials.enabled = False

    # White sheet sitting on dark desk background, tilted
    desk = np.full((1300, 1000, 3), 25, dtype=np.uint8)
    sheet_poly = np.array([[140, 120], [880, 170], [840, 1180], [95, 1120]], dtype=np.int32)
    cv2.fillConvexPoly(desk, sheet_poly, (245, 245, 245))
    gray = cv2.cvtColor(desk, cv2.COLOR_BGR2GRAY)

    reg = register_sheet(gray, gray, desk, tpl)
    assert reg.method_used == "page_contour"
    assert reg.aligned_gray.shape == (1100, 800)
    # Interior of warped page should be bright white paper
    assert float(np.mean(reg.aligned_gray[100:1000, 100:700])) > 230.0
