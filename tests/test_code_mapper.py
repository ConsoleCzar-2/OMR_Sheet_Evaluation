"""Unit tests for embedded code decoding (bubble ID grid and QR) and roll_no mapping."""

from pathlib import Path

import cv2
import numpy as np

from omr_eval.code_mapper import extract_and_map_code
from omr_eval.config import CodeMappingTable, DIPParamsConfig, TemplateConfig, load_code_mapping, load_json_config

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def _draw_bubble_code_sheet(tpl: TemplateConfig, digits: list[list[int]]) -> np.ndarray:
    w, h = tpl.canonical_width, tpl.canonical_height
    gray = np.full((h, w), 250, dtype=np.uint8)
    spec = tpl.code_region
    x1, y1, x2, y2 = spec.box.to_pixels(w, h)
    cw = (x2 - x1) / spec.num_columns
    ch = (y2 - y1) / spec.rows_per_column
    r = int(round(spec.bubble_radius_ratio * w))

    for col in range(spec.num_columns):
        for row in range(spec.rows_per_column):
            cx = int(round(x1 + (col + 0.5) * cw))
            cy = int(round(y1 + (row + 0.5) * ch))
            cv2.circle(gray, (cx, cy), r, 40, 2)
            if row in digits[col]:
                cv2.circle(gray, (cx, cy), r - 2, 20, -1)
    return gray


def test_bubble_code_verified_unmapped_ambiguous_and_unreadable() -> None:
    tpl = load_json_config(CONFIGS_DIR / "default_template.json", TemplateConfig)
    tpl.code_region.mode = "bubble_grid"
    dip = DIPParamsConfig()
    mapping = load_code_mapping(CONFIGS_DIR / "sample_code_to_rollno.csv")

    # Verified: C1003 -> 2023CSB003
    sheet_ok = _draw_bubble_code_sheet(tpl, [[1], [0], [0], [3]])
    res_ok = extract_and_map_code(sheet_ok, tpl, dip, mapping)
    assert res_ok.status == "VERIFIED"
    assert res_ok.raw_code == "C1003"
    assert res_ok.roll_no == "2023CSB003"
    assert res_ok.review_required is False

    # Unmapped: C9999 not in CSV
    sheet_unmapped = _draw_bubble_code_sheet(tpl, [[9], [9], [9], [9]])
    res_unmapped = extract_and_map_code(sheet_unmapped, tpl, dip, mapping)
    assert res_unmapped.status == "UNMAPPED_CODE"
    assert res_unmapped.raw_code == "C9999"
    assert res_unmapped.review_required is True
    assert "UNMAPPED_CODE" in res_unmapped.flags

    # Ambiguous: multi-mark in column 2
    sheet_amb = _draw_bubble_code_sheet(tpl, [[1], [0, 5], [0], [3]])
    res_amb = extract_and_map_code(sheet_amb, tpl, dip, mapping)
    assert res_amb.status == "AMBIGUOUS_ID"
    assert res_amb.review_required is True
    assert "AMBIGUOUS_ID" in res_amb.flags

    # Unreadable: blank column 3
    sheet_blank = _draw_bubble_code_sheet(tpl, [[1], [0], [], [3]])
    res_blank = extract_and_map_code(sheet_blank, tpl, dip, mapping)
    assert res_blank.status == "UNREADABLE_CODE"
    assert res_blank.review_required is True
    assert "UNREADABLE_CODE" in res_blank.flags


def test_qr_or_barcode_decoding_if_qrcode_or_synthetic() -> None:
    # Build a synthetic QR code via qrcode if available, otherwise skip gracefully
    pytest_qr = None
    try:
        import qrcode  # type: ignore

        pytest_qr = qrcode
    except ImportError:
        pass

    if pytest_qr is None:
        return

    tpl = load_json_config(CONFIGS_DIR / "default_template.json", TemplateConfig)
    tpl.code_region.mode = "qr"
    dip = DIPParamsConfig()
    mapping = CodeMappingTable.from_records([])
    w, h = tpl.canonical_width, tpl.canonical_height
    gray = np.full((h, w), 255, dtype=np.uint8)

    qr_img = np.asarray(pytest_qr.make("C1001").convert("L"), dtype=np.uint8)
    x1, y1, x2, y2 = tpl.code_region.box.to_pixels(w, h)
    side = min(x2 - x1, y2 - y1)
    qr_resized = cv2.resize(qr_img, (side, side), interpolation=cv2.INTER_NEAREST)
    gray[y1 : y1 + side, x1 : x1 + side] = qr_resized

    table = load_code_mapping(CONFIGS_DIR / "sample_code_to_rollno.csv")
    res = extract_and_map_code(gray, tpl, dip, table)
    assert res.status == "VERIFIED"
    assert res.decode_mode_used == "qr_barcode"
    assert res.roll_no == "2023CSB001"
