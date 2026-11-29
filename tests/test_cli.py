"""End-to-end CLI integration tests on synthetic and real OMR sheets."""

from pathlib import Path

import cv2
import numpy as np

from omr_eval.cli import main as cli_main
from omr_eval.config import AnswerKeyConfig, TemplateConfig, load_json_config

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


def _render_synthetic_default_sheet(tpl: TemplateConfig, key: AnswerKeyConfig) -> np.ndarray:
    w, h = tpl.canonical_width, tpl.canonical_height
    img = np.full((h, w, 3), 248, dtype=np.uint8)

    # Corner fiducials
    for cx, cy in [
        (int(0.03 * w), int(0.03 * h)),
        (int(0.97 * w), int(0.03 * h)),
        (int(0.97 * w), int(0.97 * h)),
        (int(0.03 * w), int(0.97 * h)),
    ]:
        cv2.rectangle(img, (cx - 18, cy - 18), (cx + 18, cy + 18), (15, 15, 15), -1)

    # Embedded code C1002 -> digits [1, 0, 0, 2]
    spec = tpl.code_region
    x1, y1, x2, y2 = spec.box.to_pixels(w, h)
    cw = (x2 - x1) / spec.num_columns
    ch = (y2 - y1) / spec.rows_per_column
    r_code = int(round(spec.bubble_radius_ratio * w))
    target_digits = [1, 0, 0, 2]
    for col in range(spec.num_columns):
        for row in range(spec.rows_per_column):
            cx = int(round(x1 + (col + 0.5) * cw))
            cy = int(round(y1 + (row + 0.5) * ch))
            cv2.circle(img, (cx, cy), r_code, (40, 40, 40), 2)
            if row == target_digits[col]:
                cv2.circle(img, (cx, cy), r_code - 3, (20, 20, 20), -1)

    # Booklet Set B
    sx1, sy1, sx2, sy2 = tpl.set_region.box.to_pixels(w, h)
    scw = (sx2 - sx1) / len(tpl.set_region.sets)
    sr = int(round(tpl.set_region.bubble_radius_ratio * w))
    for col, s_label in enumerate(tpl.set_region.sets):
        cx = int(round(sx1 + (col + 0.5) * scw))
        cy = int(round((sy1 + sy2) / 2))
        cv2.circle(img, (cx, cy), sr, (40, 40, 40), 2)
        if s_label == "B":
            cv2.circle(img, (cx, cy), sr - 3, (20, 20, 20), -1)

    # Answer all 20 questions matching Set B key
    _, set_b_key, _ = key.get_set_key("B")
    for block in tpl.question_blocks:
        bx1, by1, bx2, by2 = block.box.to_pixels(w, h)
        bcw = (bx2 - bx1) / len(block.options)
        bch = (by2 - by1) / block.num_questions
        br = int(round(block.bubble_radius_ratio * w))
        for r_idx in range(block.num_questions):
            q_num = block.start_question + r_idx
            ans = set_b_key[q_num]
            for c_idx, opt in enumerate(block.options):
                cx = int(round(bx1 + (c_idx + 0.5) * bcw))
                cy = int(round(by1 + (r_idx + 0.5) * bch))
                cv2.circle(img, (cx, cy), br, (40, 40, 40), 2)
                if opt == ans:
                    cv2.circle(img, (cx, cy), br - 3, (20, 20, 20), -1)
    return img


def test_cli_end_to_end_synthetic_and_real_sample4(tmp_path: Path) -> None:
    tpl = load_json_config(CONFIGS_DIR / "default_template.json", TemplateConfig)
    key = load_json_config(CONFIGS_DIR / "default_answer_key.json", AnswerKeyConfig)
    synth_dir = tmp_path / "inputs"
    synth_dir.mkdir()
    sheet_img = _render_synthetic_default_sheet(tpl, key)
    cv2.imwrite(str(synth_dir / "student_002.png"), sheet_img)

    out_dir = tmp_path / "cli_out"
    rc = cli_main(
        [
            "evaluate",
            "--input",
            str(synth_dir),
            "--template",
            str(CONFIGS_DIR / "default_template.json"),
            "--key",
            str(CONFIGS_DIR / "default_answer_key.json"),
            "--scoring",
            str(CONFIGS_DIR / "default_scoring.json"),
            "--mapping",
            str(CONFIGS_DIR / "sample_code_to_rollno.csv"),
            "--dip-params",
            str(CONFIGS_DIR / "default_dip_params.json"),
            "--save-stages",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "results.csv").exists()
    assert (out_dir / "results.json").exists()
    assert (out_dir / "review_queue.csv").exists()
    assert (out_dir / "item_analysis.csv").exists()
    assert (out_dir / "annotated" / "student_002_graded.png").exists()
    assert (out_dir / "stages" / "student_002" / "aligned.png").exists()

    csv_text = (out_dir / "results.csv").read_text(encoding="utf-8")
    assert "C1002" in csv_text
    assert "2023CSB002" in csv_text
    assert "80.0" in csv_text

    # Also verify CLI works on real OMRChecker sample4 image if present
    real_img = REPO_ROOT / "data" / "raw" / "omrchecker" / "samples" / "sample4" / "IMG_20201116_143512.jpg"
    if real_img.exists():
        real_out = tmp_path / "real_out"
        rc_real = cli_main(
            [
                "evaluate",
                "--input",
                str(real_img),
                "--template",
                str(CONFIGS_DIR / "omrchecker_sample4_template.json"),
                "--key",
                str(CONFIGS_DIR / "default_answer_key.json"),
                "--scoring",
                str(CONFIGS_DIR / "default_scoring.json"),
                "--out",
                str(real_out),
            ]
        )
        assert rc_real == 0
        assert (real_out / "annotated" / "IMG_20201116_143512_graded.png").exists()
