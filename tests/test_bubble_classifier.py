"""Unit tests for hybrid bubble localization and dual-threshold row classification."""

from pathlib import Path

import cv2
import numpy as np

from omr_eval.bubble_classifier import classify_question_blocks
from omr_eval.config import DIPParamsConfig, TemplateConfig, load_json_config

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_bubble_classifier_clean_faint_smudge_and_multimark() -> None:
    tpl = load_json_config(CONFIGS_DIR / "omrchecker_sample4_template.json", TemplateConfig)
    dip = DIPParamsConfig()

    w, h = tpl.canonical_width, tpl.canonical_height
    gray = np.full((h, w), 248, dtype=np.uint8)
    block = tpl.question_blocks[0]
    x1, y1, x2, y2 = block.box.to_pixels(w, h)
    cw = (x2 - x1) / len(block.options)
    ch = (y2 - y1) / block.num_questions
    r = int(round(block.bubble_radius_ratio * w))

    # Draw printed bubbles with inner option letters (A, B, C, D)
    for row in range(block.num_questions):
        for col, opt in enumerate(block.options):
            cx = int(round(x1 + (col + 0.5) * cw))
            cy = int(round(y1 + (row + 0.5) * ch))
            cv2.circle(gray, (cx, cy), r, 35, 2)
            cv2.putText(gray, opt, (cx - 6, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 50, 1)

    # Q1: Clean solid dark mark on B
    cx1, cy1 = int(round(x1 + 1.5 * cw)), int(round(y1 + 0.5 * ch))
    cv2.circle(gray, (cx1, cy1), r - 2, 25, -1)

    # Q2: Faint pencil mark on D (gray ~180 on 248 background -> in [t_low, t_high) band)
    cx2, cy2 = int(round(x1 + 3.5 * cw)), int(round(y1 + 1.5 * ch))
    cv2.circle(gray, (cx2, cy2), r - 2, 180, -1)

    # Q3: Genuine multi-mark on A and C
    for col in (0, 2):
        cx3 = int(round(x1 + (col + 0.5) * cw))
        cy3 = int(round(y1 + 2.5 * ch))
        cv2.circle(gray, (cx3, cy3), r - 2, 30, -1)

    # Q4: Very light uniform erasure smudge on B (intensity 225 -> should stay UNATTEMPTED)
    cx4, cy4 = int(round(x1 + 1.5 * cw)), int(round(y1 + 3.5 * ch))
    cv2.circle(gray, (cx4, cy4), r - 2, 225, -1)

    # Q5..Q11 left unattempted

    decisions, _ = classify_question_blocks(gray, tpl, dip)
    assert decisions[1].status == "ANSWERED"
    assert decisions[1].selected_options == ["B"]

    assert decisions[2].status == "ANSWERED"
    assert decisions[2].selected_options == ["D"]
    assert decisions[2].low_contrast is True

    assert decisions[3].status == "MULTI_MARKED"
    assert set(decisions[3].selected_options) == {"A", "C"}

    assert decisions[4].status == "UNATTEMPTED"
    assert decisions[5].status == "UNATTEMPTED"
