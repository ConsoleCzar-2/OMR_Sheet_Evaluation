"""Embedded sheet code decoding (bubble ID grid and QR/1D barcode) and roll_no mapping."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import cv2
import numpy as np
from pyzbar.pyzbar import ZBarSymbol, decode as pyzbar_decode

from omr_eval.bubble_classifier import BubbleScore, classify_matrix_roi
from omr_eval.config import CodeMappingEntry, CodeMappingTable, DIPParamsConfig, TemplateConfig


@dataclass
class CodeDecodeResult:
    """Result of decoding the sheet's embedded code and resolving candidate roll number."""

    enabled: bool
    decode_mode_used: Literal["bubble_grid", "qr_barcode", "none"]
    raw_code: Optional[str]
    roll_no: Optional[str]
    candidate_name: str
    booklet_set_from_mapping: Optional[str]
    status: Literal["VERIFIED", "UNMAPPED_CODE", "UNREADABLE_CODE", "AMBIGUOUS_ID", "DISABLED"]
    review_required: bool
    flags: list[str] = field(default_factory=list)
    bubble_scores: list[BubbleScore] = field(default_factory=list)


def _decode_qr_or_barcode_crop(crop_gray: np.ndarray) -> Optional[str]:
    """Attempt decoding QR or 1D barcode from a grayscale crop using multiple scales."""
    if crop_gray.size == 0:
        return None

    detector = cv2.QRCodeDetector()
    variants: list[np.ndarray] = [crop_gray]
    if min(crop_gray.shape[:2]) < 320:
        variants.append(cv2.resize(crop_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))
    _, otsu = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(otsu)

    for img_var in variants:
        try:
            results = pyzbar_decode(
                img_var,
                symbols=[ZBarSymbol.QRCODE, ZBarSymbol.CODE128, ZBarSymbol.CODE39, ZBarSymbol.EAN13],
            )
            for res in results:
                text = res.data.decode("utf-8", errors="ignore").strip()
                if text:
                    return text
        except Exception:
            pass

        try:
            text, _, _ = detector.detectAndDecode(img_var)
            if text and text.strip():
                return text.strip()
        except Exception:
            pass

    return None


def _decode_qr_or_barcode(
    aligned_gray: np.ndarray,
    template: TemplateConfig,
) -> Optional[str]:
    """Try configured QR/barcode ROI first, then expanded header fallback."""
    spec = template.code_region
    h, w = aligned_gray.shape[:2]
    target_box = spec.qr_box or spec.box
    x1, y1, x2, y2 = target_box.to_pixels(w, h)

    pad_x = max(8, int((x2 - x1) * 0.12))
    pad_y = max(8, int((y2 - y1) * 0.12))
    crop = aligned_gray[max(0, y1 - pad_y) : min(h, y2 + pad_y), max(0, x1 - pad_x) : min(w, x2 + pad_x)]
    decoded = _decode_qr_or_barcode_crop(crop)
    if decoded:
        return decoded

    # Header fallback when QR/barcode shifted slightly outside tight box
    header_crop = aligned_gray[: int(h * 0.45), :]
    return _decode_qr_or_barcode_crop(header_crop)


def _decode_bubble_id_grid(
    aligned_gray: np.ndarray,
    template: TemplateConfig,
    dip_params: DIPParamsConfig,
) -> tuple[Optional[str], Literal["OK", "UNREADABLE", "AMBIGUOUS"], list[BubbleScore]]:
    """Decode multi-digit/multi-char embedded code from a bubble matrix."""
    spec = template.code_region
    labels = list(spec.alphabet[: spec.rows_per_column])

    if spec.column_major:
        num_rows = spec.rows_per_column
        num_cols = spec.num_columns
        orientation: Literal["row_per_question", "col_per_question"] = "col_per_question"
    else:
        num_rows = spec.num_columns
        num_cols = spec.rows_per_column
        orientation = "row_per_question"

    decisions, _, _ = classify_matrix_roi(
        aligned_gray=aligned_gray,
        box=spec.box,
        num_rows=num_rows,
        num_cols=num_cols,
        labels_per_decision=labels,
        bubble_radius_ratio=spec.bubble_radius_ratio,
        dip_params=dip_params,
        orientation=orientation,
        start_index=0,
    )

    all_scores: list[BubbleScore] = []
    chars: list[str] = []
    has_ambiguous = False
    has_blank = False

    for dec in decisions:
        all_scores.extend(dec.bubble_scores)
        if dec.status == "ANSWERED" and len(dec.selected_options) == 1:
            chars.append(dec.selected_options[0])
        elif dec.status == "MULTI_MARKED":
            has_ambiguous = True
            chars.append("?")
        else:
            has_blank = True
            chars.append("_")

    if has_ambiguous:
        return "".join(chars), "AMBIGUOUS", all_scores
    if has_blank:
        return None if all(c == "_" for c in chars) else "".join(chars), "UNREADABLE", all_scores

    full_code = f"{spec.code_prefix}{''.join(chars)}"
    return full_code, "OK", all_scores


def extract_and_map_code(
    aligned_gray: np.ndarray,
    template: TemplateConfig,
    dip_params: DIPParamsConfig,
    mapping_table: Optional[CodeMappingTable],
) -> CodeDecodeResult:
    """Decode embedded sheet code and resolve candidate roll_no without blocking grading."""
    spec = template.code_region
    if not spec.enabled:
        return CodeDecodeResult(
            enabled=False,
            decode_mode_used="none",
            raw_code=None,
            roll_no=None,
            candidate_name="",
            booklet_set_from_mapping=None,
            status="DISABLED",
            review_required=False,
            flags=[],
        )

    raw_code: Optional[str] = None
    decode_mode: Literal["bubble_grid", "qr_barcode", "none"] = "none"
    grid_state: Literal["OK", "UNREADABLE", "AMBIGUOUS"] = "UNREADABLE"
    bubble_scores: list[BubbleScore] = []

    if spec.mode in ("qr", "barcode"):
        raw_code = _decode_qr_or_barcode(aligned_gray, template)
        decode_mode = "qr_barcode"
        grid_state = "OK" if raw_code else "UNREADABLE"
    elif spec.mode == "bubble_grid":
        raw_code, grid_state, bubble_scores = _decode_bubble_id_grid(
            aligned_gray, template, dip_params
        )
        decode_mode = "bubble_grid"
    else:  # "auto": prefer QR/barcode if readable, else bubble ID grid
        qr_code = _decode_qr_or_barcode(aligned_gray, template)
        if qr_code:
            raw_code = qr_code
            decode_mode = "qr_barcode"
            grid_state = "OK"
        else:
            raw_code, grid_state, bubble_scores = _decode_bubble_id_grid(
                aligned_gray, template, dip_params
            )
            decode_mode = "bubble_grid"

    if grid_state == "AMBIGUOUS":
        return CodeDecodeResult(
            enabled=True,
            decode_mode_used=decode_mode,
            raw_code=raw_code,
            roll_no=None,
            candidate_name="",
            booklet_set_from_mapping=None,
            status="AMBIGUOUS_ID",
            review_required=True,
            flags=["AMBIGUOUS_ID"],
            bubble_scores=bubble_scores,
        )

    if grid_state == "UNREADABLE" or not raw_code:
        return CodeDecodeResult(
            enabled=True,
            decode_mode_used=decode_mode,
            raw_code=raw_code,
            roll_no=None,
            candidate_name="",
            booklet_set_from_mapping=None,
            status="UNREADABLE_CODE",
            review_required=True,
            flags=["UNREADABLE_CODE"],
            bubble_scores=bubble_scores,
        )

    entry: Optional[CodeMappingEntry] = (
        mapping_table.resolve(raw_code) if mapping_table is not None else None
    )
    if entry is None:
        return CodeDecodeResult(
            enabled=True,
            decode_mode_used=decode_mode,
            raw_code=raw_code,
            roll_no=None,
            candidate_name="",
            booklet_set_from_mapping=None,
            status="UNMAPPED_CODE",
            review_required=True,
            flags=["UNMAPPED_CODE"],
            bubble_scores=bubble_scores,
        )

    return CodeDecodeResult(
        enabled=True,
        decode_mode_used=decode_mode,
        raw_code=raw_code,
        roll_no=entry.roll_no,
        candidate_name=entry.candidate_name,
        booklet_set_from_mapping=entry.booklet_set,
        status="VERIFIED",
        review_required=False,
        flags=[],
        bubble_scores=bubble_scores,
    )
