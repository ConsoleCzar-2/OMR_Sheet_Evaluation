"""Unit tests for preprocessing: illumination normalization, denoising, and orientation."""

from pathlib import Path

import cv2
import numpy as np

from omr_eval.config import DIPParamsConfig, TemplateConfig, load_json_config
from omr_eval.preprocessing import correct_illumination, preprocess_image

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_illumination_normalization_flattens_shadow_gradient() -> None:
    h, w = 800, 600
    # Steep illumination ramp from 245 (top-left) down to 110 (bottom-right)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gradient = 245.0 - 135.0 * (0.5 * (yy / h) + 0.5 * (xx / w))
    img = gradient.astype(np.uint8)
    # Draw a dark bubble circle in the shadowed region
    cv2.circle(img, (450, 600), 14, 25, -1)

    normalized, _ = correct_illumination(img, kernel_size=45)
    # Background corners should now both be near white (> 235) while bubble stays dark (< 80)
    assert float(np.mean(normalized[20:60, 20:60])) > 235.0
    assert float(np.mean(normalized[720:760, 520:560])) > 235.0
    assert float(normalized[600, 450]) < 80.0


def test_landscape_to_portrait_auto_orientation() -> None:
    tpl = load_json_config(CONFIGS_DIR / "default_template.json", TemplateConfig)
    dip = DIPParamsConfig()

    # Build synthetic portrait sheet matching default_template.json question blocks
    w, h = tpl.canonical_width, tpl.canonical_height
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    for block in tpl.question_blocks:
        x1, y1, x2, y2 = block.box.to_pixels(w, h)
        cw = (x2 - x1) / len(block.options)
        ch = (y2 - y1) / block.num_questions
        for r in range(block.num_questions):
            for c in range(len(block.options)):
                cv2.circle(
                    canvas,
                    (int(x1 + (c + 0.5) * cw), int(y1 + (r + 0.5) * ch)),
                    16,
                    (20, 20, 20),
                    2,
                )

    # Rotate 90 deg CCW so image becomes landscape
    rotated_landscape = cv2.rotate(canvas, cv2.ROTATE_90_COUNTERCLOCKWISE)
    prep = preprocess_image(rotated_landscape, tpl, dip)
    assert prep.oriented_bgr.shape[0] > prep.oriented_bgr.shape[1]
    assert prep.rotation_applied_deg == 90
