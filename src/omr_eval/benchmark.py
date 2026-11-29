"""Automated DIP ablation, ML/CNN head-to-head benchmarking, stress testing, and figure generation."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Union

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qrcode
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from omr_eval.bubble_classifier import RowDecision
from omr_eval.config import (
    AnswerKeyConfig,
    CodeMappingEntry,
    CodeMappingTable,
    DIPParamsConfig,
    ScoringConfig,
    TemplateConfig,
    load_json_config,
)
from omr_eval.ml_baseline import (
    CNNBubbleClassifier,
    SVMBubbleClassifier,
    classify_sheet_with_patch_model,
    train_and_evaluate_all_baselines,
)
from omr_eval.pipeline import evaluate_sheet


def _draw_printed_bubble(
    img: np.ndarray,
    cx: int,
    cy: int,
    r: int,
    letter: str,
    fill_alpha: float = 0.0,
) -> None:
    """Draw a realistic printed OMR bubble with an inner letter glyph and optional shading alpha."""
    cv2.circle(img, (cx, cy), r, (45, 45, 45), 2, lineType=cv2.LINE_AA)
    # Printed option glyph inside the empty bubble (replicates Kaggle & OMRChecker sheets)
    font_scale = max(0.32, r / 34.0)
    (tw, th), _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.putText(
        img,
        letter,
        (cx - tw // 2, cy + th // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (75, 75, 75),
        1,
        cv2.LINE_AA,
    )
    if fill_alpha > 0.0:
        overlay = img.copy()
        cv2.circle(overlay, (cx, cy), max(2, r - 2), (20, 20, 20), -1, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, float(fill_alpha), img, 1.0 - float(fill_alpha), 0, dst=img)


def render_synthetic_sheet(
    template: TemplateConfig,
    answer_key: AnswerKeyConfig,
    booklet_set: str = "A",
    sheet_code: str = "C1001",
    code_mode: Literal["bubble_grid", "qr"] = "bubble_grid",
    mark_alpha: float = 0.88,
    multi_mark_questions: Sequence[int] = (),
    unattempted_questions: Sequence[int] = (),
    smudge_questions: Sequence[int] = (),
    code_fault: Literal["ok", "unmapped", "ambiguous_id", "unreadable_blank"] = "ok",
    with_inner_letters: bool = True,
) -> tuple[np.ndarray, dict[int, list[str]], str]:
    """Render a crisp canonical OMR sheet image and return `(bgr_img, ground_truth_answers, effective_code)`."""
    w, h = template.canonical_width, template.canonical_height
    img = np.full((h, w, 3), 248, dtype=np.uint8)

    # 1. Corner fiducials matching default_template corners
    for cx, cy in [
        (int(0.03 * w), int(0.03 * h)),
        (int(0.97 * w), int(0.03 * h)),
        (int(0.97 * w), int(0.97 * h)),
        (int(0.03 * w), int(0.97 * h)),
    ]:
        cv2.rectangle(img, (cx - 22, cy - 22), (cx + 22, cy + 22), (15, 15, 15), -1)

    # 2. Embedded code (either Bubble-ID grid or QR code)
    eff_code = sheet_code if code_fault != "unmapped" else "C9999"
    if template.code_region.enabled:
        spec = template.code_region
        if code_mode == "qr" and spec.qr_box is not None and code_fault != "unreadable_blank":
            qx1, qy1, qx2, qy2 = spec.qr_box.to_pixels(w, h)
            qr = qrcode.QRCode(border=2, box_size=8)
            qr.add_data(eff_code)
            qr.make(fit=True)
            qr_pil = qr.make_image(fill_color="black", back_color="white").convert("RGB")
            qr_arr = cv2.resize(np.asarray(qr_pil, dtype=np.uint8), (qx2 - qx1, qy2 - qy1), interpolation=cv2.INTER_NEAREST)
            img[qy1:qy2, qx1:qx2] = qr_arr
        elif code_mode == "bubble_grid":
            bx1, by1, bx2, by2 = spec.box.to_pixels(w, h)
            cw = (bx2 - bx1) / float(spec.num_columns)
            ch = (by2 - by1) / float(spec.rows_per_column)
            r_c = max(5, int(round(spec.bubble_radius_ratio * w)))
            digits_str = eff_code[len(spec.code_prefix) :]
            digits = [int(ch_d) if ch_d.isdigit() else 0 for ch_d in digits_str[: spec.num_columns]]
            while len(digits) < spec.num_columns:
                digits.append(0)
            for col in range(spec.num_columns):
                for row in range(spec.rows_per_column):
                    cx = int(round(bx1 + (col + 0.5) * cw))
                    cy = int(round(by1 + (row + 0.5) * ch))
                    label = spec.alphabet[row] if row < len(spec.alphabet) else str(row)
                    shaded = False
                    if code_fault != "unreadable_blank":
                        if row == digits[col]:
                            shaded = True
                        if code_fault == "ambiguous_id" and col == 1 and row == (digits[col] + 2) % spec.rows_per_column:
                            shaded = True
                    _draw_printed_bubble(
                        img,
                        cx,
                        cy,
                        r_c,
                        label if with_inner_letters else "",
                        fill_alpha=0.90 if shaded else 0.0,
                    )

    # 3. Booklet Set selector bubbles
    if template.set_region.enabled and template.set_region.box is not None:
        sx1, sy1, sx2, sy2 = template.set_region.box.to_pixels(w, h)
        scw = (sx2 - sx1) / float(len(template.set_region.sets))
        sr = max(5, int(round(template.set_region.bubble_radius_ratio * w)))
        for col, s_lbl in enumerate(template.set_region.sets):
            cx = int(round(sx1 + (col + 0.5) * scw))
            cy = int(round((sy1 + sy2) / 2.0))
            _draw_printed_bubble(
                img,
                cx,
                cy,
                sr,
                s_lbl if with_inner_letters else "",
                fill_alpha=0.90 if s_lbl == booklet_set else 0.0,
            )

    # 4. Question Blocks
    _, key_dict, _ = answer_key.get_set_key(booklet_set)
    gt_answers: dict[int, list[str]] = {}
    multi_set = set(multi_mark_questions)
    blank_set = set(unattempted_questions)
    smudge_set = set(smudge_questions)

    for block in template.question_blocks:
        bx1, by1, bx2, by2 = block.box.to_pixels(w, h)
        bcw = (bx2 - bx1) / float(len(block.options))
        bch = (by2 - by1) / float(block.num_questions)
        br = max(6, int(round(block.bubble_radius_ratio * w)))

        for r_idx in range(block.num_questions):
            q_num = block.start_question + r_idx
            true_opt = key_dict.get(q_num, block.options[0])
            alt_opt = block.options[(block.options.index(true_opt) + 1) % len(block.options)]

            if q_num in blank_set:
                marked_opts: list[str] = []
            elif q_num in multi_set:
                marked_opts = sorted([true_opt, alt_opt])
            else:
                marked_opts = [true_opt]
            gt_answers[q_num] = marked_opts

            for c_idx, opt in enumerate(block.options):
                cx = int(round(bx1 + (c_idx + 0.5) * bcw))
                cy = int(round(by1 + (r_idx + 0.5) * bch))
                alpha = 0.0
                if opt in marked_opts:
                    alpha = mark_alpha
                elif q_num in smudge_set and opt == alt_opt:
                    alpha = 0.14  # light erasure smudge that must stay unmarked
                _draw_printed_bubble(img, cx, cy, br, opt if with_inner_letters else "", fill_alpha=alpha)

    return img, gt_answers, ("" if code_fault == "unreadable_blank" else eff_code)


def perturb_rotation(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate sheet cleanly around center preserving all 4 corner fiducials inside frame bounds."""
    if abs(angle_deg) < 1e-3:
        return img.copy()
    h, w = img.shape[:2]
    # Scale slightly with angle so corners at 3% margin never clip out of canonical image bounds up to +/-15 deg
    scale = max(0.70, 1.0 - abs(angle_deg) * 0.022)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, scale)
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=(242, 242, 242))


def perturb_perspective(img: np.ndarray, shift_ratio: float) -> np.ndarray:
    """Apply controlled projective keystone tilt onto a dark-gray studio backdrop."""
    if shift_ratio <= 1e-4:
        return img.copy()
    h, w = img.shape[:2]
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dx = shift_ratio * w
    dy = shift_ratio * h
    dst = np.array(
        [[dx, dy * 0.6], [w - 1 - dx * 0.4, dy * 1.1], [w - 1 - dx * 0.9, h - 1 - dy * 0.5], [dx * 0.5, h - 1 - dy * 0.9]],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, mat, (w, h), borderValue=(232, 232, 232))


def perturb_shadow(
    img: np.ndarray, drop_fraction: float, mode: Literal["linear", "radial"] = "linear"
) -> np.ndarray:
    """Multiply image illumination by a smooth asymmetric linear or radial shadow field."""
    if drop_fraction <= 1e-4:
        return img.copy()
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if mode == "linear":
        ramp = 0.65 * (xx / max(w - 1, 1)) + 0.35 * (yy / max(h - 1, 1))
    else:
        dist = np.sqrt(((xx - 0.25 * w) / w) ** 2 + ((yy - 0.35 * h) / h) ** 2)
        ramp = np.clip(dist / 0.95, 0.0, 1.0)
    illum = 1.0 - np.clip(drop_fraction, 0.0, 0.9) * ramp
    shaded = np.clip(img.astype(np.float32) * illum[:, :, None], 0, 255).astype(np.uint8)
    return shaded


def perturb_gaussian_noise(img: np.ndarray, sigma: float, seed: int = 42) -> np.ndarray:
    """Add zero-mean Gaussian sensor noise."""
    if sigma <= 1e-4:
        return img.copy()
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _score_decisions_vs_gt(
    decisions: dict[int, RowDecision],
    gt_answers: dict[int, list[str]],
    options: Sequence[str],
) -> tuple[int, int, list[int], list[int]]:
    """Return `(exact_q, total_q, y_true_bubbles, y_pred_bubbles)` for one sheet."""
    exact_q = 0
    total_q = len(gt_answers)
    y_true_b: list[int] = []
    y_pred_b: list[int] = []

    for q_num, exp_opts in sorted(gt_answers.items()):
        dec = decisions.get(q_num)
        pred_opts = sorted(dec.selected_options) if dec else []
        if pred_opts == sorted(exp_opts):
            exact_q += 1
        exp_set = set(exp_opts)
        pred_set = set(pred_opts)
        for opt in options:
            y_true_b.append(1 if opt in exp_set else 0)
            y_pred_b.append(1 if opt in pred_set else 0)
    return exact_q, total_q, y_true_b, y_pred_b


def _aggregate_sheet_metrics(
    sheet_records: Sequence[tuple[Union[str, np.ndarray], dict[int, list[str]]]],
    template: TemplateConfig,
    answer_key: AnswerKeyConfig,
    scoring: ScoringConfig,
    dip_params: Optional[DIPParamsConfig] = None,
    patch_model: Optional[Union[SVMBubbleClassifier, CNNBubbleClassifier]] = None,
) -> dict[str, Any]:
    """Run either DIP pipeline or zero-shot patch classifier over a batch of `(img, gt)` items."""
    options = template.question_blocks[0].options
    exact_total = 0
    q_total = 0
    yb_true_all: list[int] = []
    yb_pred_all: list[int] = []
    latencies_ms: list[float] = []

    for img, gt in sheet_records:
        t0 = time.perf_counter()
        if patch_model is None:
            out = evaluate_sheet(
                img,
                template,
                answer_key,
                scoring,
                dip_params=dip_params or DIPParamsConfig(),
                include_stages=False,
            )
            decisions = out.question_decisions
        else:
            decisions, _ = classify_sheet_with_patch_model(
                img,
                template,
                patch_model,
                dip_params=dip_params or DIPParamsConfig(),
            )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        eq, tq, yt, yp = _score_decisions_vs_gt(decisions, gt, options)
        exact_total += eq
        q_total += tq
        yb_true_all.extend(yt)
        yb_pred_all.extend(yp)

    yt_arr = np.array(yb_true_all, dtype=np.int64)
    yp_arr = np.array(yb_pred_all, dtype=np.int64)
    b_acc = float(accuracy_score(yt_arr, yp_arr)) if len(yt_arr) else 0.0
    b_prec, b_rec, b_f1, _ = precision_recall_fscore_support(
        yt_arr, yp_arr, average="binary", zero_division=0
    )
    cm = confusion_matrix(yt_arr, yp_arr, labels=[0, 1]).tolist()
    return {
        "question_exact_accuracy": round(exact_total / max(q_total, 1), 4),
        "exact_questions": exact_total,
        "total_questions": q_total,
        "bubble_accuracy": round(b_acc, 4),
        "bubble_precision": round(float(b_prec), 4),
        "bubble_recall": round(float(b_rec), 4),
        "bubble_f1": round(float(b_f1), 4),
        "confusion_matrix_binary": cm,
        "mean_ms_per_sheet": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
        "p95_ms_per_sheet": round(float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0, 2),
    }


def _build_default_synth_template_with_target() -> TemplateConfig:
    tpl = load_json_config("configs/default_template.json", TemplateConfig)
    # Corners drawn at 0.03..0.97 on canonical sheet
    tpl.fiducials.target_box = tpl.fiducials.target_box or type(tpl.code_region.box)(
        x=0.03, y=0.03, w=0.94, h=0.94
    )
    tpl.fiducials.quadrant_search_fraction = max(tpl.fiducials.quadrant_search_fraction, 0.24)
    return tpl


def run_ablation_benchmark(
    kaggle_gt_path: Union[str, Path] = "data/ground_truth/kaggle_omr_10sheets_gt.json",
) -> list[dict[str, Any]]:
    """Run 4-configuration ablation across Synthetic Mixed Stress Sheets and Real Kaggle 10 Sheets."""
    tpl_synth = _build_default_synth_template_with_target()
    key = load_json_config("configs/default_answer_key.json", AnswerKeyConfig)
    scoring = load_json_config("configs/default_scoring.json", ScoringConfig)

    # Construct 8 challenging synthetic mixed-degradation sheets (skew + shadow + faint + printed letters)
    synth_cases: list[tuple[np.ndarray, dict[int, list[str]]]] = []
    configs_spec = [
        (0.0, 0.0, 0.0, 0.85, ()),
        (7.5, 0.0, 0.45, 0.78, (3,)),
        (-10.0, 0.04, 0.55, 0.70, (8,)),
        (12.0, 0.06, 0.60, 0.42, (5, 14)),
        (-6.0, 0.05, 0.65, 0.36, ()),
        (4.0, 0.0, 0.50, 0.88, (2, 11)),
    ]
    for idx, (ang, persp, shd, alpha, multi_qs) in enumerate(configs_spec):
        raw, gt, _ = render_synthetic_sheet(
            tpl_synth,
            key,
            booklet_set=("A", "B", "C", "D")[idx % 4],
            sheet_code=f"C100{idx + 1}",
            mark_alpha=alpha,
            multi_mark_questions=multi_qs,
            unattempted_questions=[19],
            smudge_questions=[10],
        )
        img = perturb_shadow(raw, shd, mode="linear" if idx % 2 == 0 else "radial")
        img = perturb_perspective(img, persp)
        img = perturb_rotation(img, ang)
        img = perturb_gaussian_noise(img, 10.0 if idx % 2 else 4.0, seed=100 + idx)
        synth_cases.append((img, gt))

    # Load 10 real Kaggle transcribed sheets
    k_gt = json.loads(Path(kaggle_gt_path).read_text(encoding="utf-8"))
    k_tpl = load_json_config(k_gt["template"], TemplateConfig)
    k_cases = [(s["image_path"], {int(k): v for k, v in s["answers"].items()}) for s in k_gt["sheets"]]

    ablation_configs: list[tuple[str, DIPParamsConfig]] = [
        (
            "A: Baseline (Raw Otsu, Fixed Box)",
            DIPParamsConfig(
                denoise_method="none",
                illumination_norm=False,
                enable_registration=False,
                adaptive_method="otsu_block",
                inner_mask_shrink=0.95,
                weight_fill_ratio=0.85,
                weight_intensity_drop=0.15,
                enable_hybrid_refinement=False,
                enable_lattice_recovery=False,
            ),
        ),
        (
            "B: + Illumination Norm",
            DIPParamsConfig(
                denoise_method="gaussian",
                illumination_norm=True,
                enable_registration=False,
                adaptive_method="otsu_block",
                inner_mask_shrink=0.95,
                weight_fill_ratio=0.85,
                weight_intensity_drop=0.15,
                enable_hybrid_refinement=False,
                enable_lattice_recovery=False,
            ),
        ),
        (
            "C: + Geometric Registration",
            DIPParamsConfig(
                denoise_method="gaussian",
                illumination_norm=True,
                enable_registration=True,
                adaptive_method="otsu_block",
                inner_mask_shrink=0.95,
                weight_fill_ratio=0.85,
                weight_intensity_drop=0.15,
                enable_hybrid_refinement=False,
                enable_lattice_recovery=False,
            ),
        ),
        (
            "D: Full DIP (Ring Erosion + Lattice + Dual-Thresh)",
            DIPParamsConfig(),
        ),
    ]

    results: list[dict[str, Any]] = []
    for label, d_params in ablation_configs:
        res_synth = _aggregate_sheet_metrics(synth_cases, tpl_synth, key, scoring, dip_params=d_params)
        res_kaggle = _aggregate_sheet_metrics(k_cases, k_tpl, key, scoring, dip_params=d_params)
        results.append(
            {
                "config": label,
                "synthetic_stress": res_synth,
                "kaggle_10sheets_real": res_kaggle,
            }
        )
    return results


def run_cross_dataset_model_comparison(
    svm_binary: SVMBubbleClassifier,
    cnn_binary: CNNBubbleClassifier,
    kaggle_gt_path: Union[str, Path] = "data/ground_truth/kaggle_omr_10sheets_gt.json",
    sample4_gt_path: Union[str, Path] = "data/ground_truth/omrchecker_sample4_gt.json",
) -> dict[str, Any]:
    """Compare Classical DIP vs. Zero-Shot RBF-SVM vs. Zero-Shot TinyOMRCNN on real full sheets."""
    key = load_json_config("configs/default_answer_key.json", AnswerKeyConfig)
    scoring = load_json_config("configs/default_scoring.json", ScoringConfig)
    dip_params = DIPParamsConfig()

    k_gt = json.loads(Path(kaggle_gt_path).read_text(encoding="utf-8"))
    k_tpl = load_json_config(k_gt["template"], TemplateConfig)
    k_cases = [(s["image_path"], {int(k): v for k, v in s["answers"].items()}) for s in k_gt["sheets"]]

    s4_gt = json.loads(Path(sample4_gt_path).read_text(encoding="utf-8"))
    s4_tpl = load_json_config(s4_gt["template"], TemplateConfig)
    s4_all = [(s["image_path"], {int(k): v for k, v in s["answers"].items()}) for s in s4_gt["sheets"]]
    s4_framed = s4_all[:1]  # IMG_20201116_143512 cleanly inside camera frame

    models_spec: list[tuple[str, Optional[Union[SVMBubbleClassifier, CNNBubbleClassifier]]]] = [
        ("Classical DIP", None),
        ("RBF-SVM (Zero-Shot)", svm_binary),
        ("TinyOMRCNN (Zero-Shot)", cnn_binary),
    ]

    comparison: dict[str, Any] = {
        "kaggle_real_10sheets": [],
        "omrchecker_sample4_framed": [],
        "omrchecker_sample4_all3": [],
    }
    for name, mdl in models_spec:
        res_k = _aggregate_sheet_metrics(k_cases, k_tpl, key, scoring, dip_params=dip_params, patch_model=mdl)
        res_k["model"] = name
        comparison["kaggle_real_10sheets"].append(res_k)

        res_s4f = _aggregate_sheet_metrics(s4_framed, s4_tpl, key, scoring, dip_params=dip_params, patch_model=mdl)
        res_s4f["model"] = name
        comparison["omrchecker_sample4_framed"].append(res_s4f)

        res_s4a = _aggregate_sheet_metrics(s4_all, s4_tpl, key, scoring, dip_params=dip_params, patch_model=mdl)
        res_s4a["model"] = name
        comparison["omrchecker_sample4_all3"].append(res_s4a)

    return comparison


def run_stress_tests(
    cnn_binary: Optional[CNNBubbleClassifier] = None,
) -> dict[str, list[dict[str, Any]]]:
    """Run controlled 5-axis synthetic degradation curves for Baseline Otsu, Full DIP, and TinyOMRCNN."""
    tpl = _build_default_synth_template_with_target()
    key = load_json_config("configs/default_answer_key.json", AnswerKeyConfig)
    scoring = load_json_config("configs/default_scoring.json", ScoringConfig)

    baseline_params = DIPParamsConfig(
        denoise_method="none",
        illumination_norm=False,
        enable_registration=False,
        adaptive_method="otsu_block",
        inner_mask_shrink=0.95,
        weight_fill_ratio=0.85,
        weight_intensity_drop=0.15,
        enable_hybrid_refinement=False,
        enable_lattice_recovery=False,
    )
    full_params = DIPParamsConfig()

    base_raw, base_gt, _ = render_synthetic_sheet(
        tpl,
        key,
        booklet_set="C",
        sheet_code="C1003",
        mark_alpha=0.88,
        multi_mark_questions=[7],
        unattempted_questions=[18],
        smudge_questions=[12],
    )

    def _eval_img(img: np.ndarray, gt: dict[int, list[str]]) -> dict[str, Any]:
        m_base = _aggregate_sheet_metrics([(img, gt)], tpl, key, scoring, dip_params=baseline_params)
        m_full = _aggregate_sheet_metrics([(img, gt)], tpl, key, scoring, dip_params=full_params)
        row: dict[str, Any] = {
            "baseline_otsu_q_acc": m_base["question_exact_accuracy"],
            "baseline_otsu_f1": m_base["bubble_f1"],
            "full_dip_q_acc": m_full["question_exact_accuracy"],
            "full_dip_f1": m_full["bubble_f1"],
        }
        if cnn_binary is not None:
            m_cnn = _aggregate_sheet_metrics(
                [(img, gt)], tpl, key, scoring, dip_params=full_params, patch_model=cnn_binary
            )
            row["tiny_cnn_q_acc"] = m_cnn["question_exact_accuracy"]
            row["tiny_cnn_f1"] = m_cnn["bubble_f1"]
        return row

    axes: dict[str, list[dict[str, Any]]] = {
        "rotation_deg": [],
        "perspective_shift": [],
        "shadow_drop": [],
        "gaussian_noise_sigma": [],
        "faint_mark_alpha": [],
    }

    for ang in [0, 3, 6, 10, 12, 15]:
        r = _eval_img(perturb_rotation(base_raw, float(ang)), base_gt)
        r["level"] = ang
        axes["rotation_deg"].append(r)

    for shift in [0.0, 0.03, 0.06, 0.09, 0.12]:
        r = _eval_img(perturb_perspective(base_raw, shift), base_gt)
        r["level"] = shift
        axes["perspective_shift"].append(r)

    for drop in [0.0, 0.25, 0.45, 0.65, 0.80]:
        r = _eval_img(perturb_shadow(base_raw, drop, mode="linear"), base_gt)
        r["level"] = drop
        axes["shadow_drop"].append(r)

    for sigma in [0, 8, 16, 24, 32, 40]:
        r = _eval_img(perturb_gaussian_noise(base_raw, float(sigma), seed=42), base_gt)
        r["level"] = sigma
        axes["gaussian_noise_sigma"].append(r)

    for alpha in [0.90, 0.70, 0.55, 0.40, 0.28, 0.20]:
        faint_img, faint_gt, _ = render_synthetic_sheet(
            tpl,
            key,
            booklet_set="C",
            sheet_code="C1003",
            mark_alpha=alpha,
            unattempted_questions=[18],
        )
        r = _eval_img(faint_img, faint_gt)
        r["level"] = alpha
        axes["faint_mark_alpha"].append(r)

    return axes


def run_code_mapping_benchmark(
    out_synthetic_dir: Union[str, Path] = "data/synthetic_stress/code_benchmark",
) -> dict[str, Any]:
    """Benchmark embedded Bubble-ID and QR decoding, roll-no lookup, and non-blocking review flags."""
    out_dir = Path(out_synthetic_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tpl = _build_default_synth_template_with_target()
    key = load_json_config("configs/default_answer_key.json", AnswerKeyConfig)
    scoring = load_json_config("configs/default_scoring.json", ScoringConfig)

    # Build deterministic 16-entry code_to_rollno mapping
    entries = [
        CodeMappingEntry(
            sheet_code=f"C10{i:02d}",
            roll_no=f"2023CSB{i:03d}",
            candidate_name=f"Student_{i:03d}",
            booklet_set=("A", "B", "C", "D")[i % 4],
        )
        for i in range(1, 17)
    ]
    mapping = CodeMappingTable.from_records(entries)

    cases = [
        # 8 clean sheets (4 bubble_grid, 4 qr)
        *[(f"clean_bg_{i}", f"C10{i:02d}", "bubble_grid", 0.0, 0.0, "ok") for i in range(1, 5)],
        *[(f"clean_qr_{i}", f"C10{i:02d}", "qr", 0.0, 0.0, "ok") for i in range(5, 9)],
        # 6 perturbed sheets (skewed & shadowed)
        *[(f"stress_bg_{i}", f"C10{i:02d}", "bubble_grid", 9.0 if i % 2 else -8.0, 0.45, "ok") for i in range(9, 12)],
        *[(f"stress_qr_{i}", f"C10{i:02d}", "qr", -10.0 if i % 2 else 7.0, 0.35, "ok") for i in range(12, 15)],
        # 10 adversarial ID failures where grading MUST still succeed
        *[(f"adv_unmapped_{i}", "C1001", "bubble_grid", 0.0, 0.0, "unmapped") for i in range(1, 4)],
        *[(f"adv_ambig_{i}", "C1002", "bubble_grid", 0.0, 0.0, "ambiguous_id") for i in range(1, 4)],
        *[(f"adv_unread_{i}", "C1003", "bubble_grid", 0.0, 0.0, "unreadable_blank") for i in range(1, 5)],
    ]

    total = len(cases)
    code_ok = 0
    roll_ok = 0
    flag_ok = 0
    graded_q_exact = 0
    graded_q_total = 0
    per_category: dict[str, dict[str, int]] = {}
    sample_gallery_paths: dict[str, str] = {}

    for idx, (cid, scode, mode, rot, shd, fault) in enumerate(cases):
        bset = ("A", "B", "C", "D")[idx % 4]
        raw, gt, _ = render_synthetic_sheet(
            tpl,
            key,
            booklet_set=bset,
            sheet_code=scode,
            code_mode=mode,  # type: ignore[arg-type]
            code_fault=fault,  # type: ignore[arg-type]
        )
        img = perturb_shadow(raw, shd)
        img = perturb_rotation(img, rot)

        tpl_case = tpl.model_copy(deep=True)
        tpl_case.code_region.mode = "qr" if mode == "qr" else "bubble_grid"

        out = evaluate_sheet(
            img,
            tpl_case,
            key,
            scoring,
            mapping_table=mapping,
            sheet_id=cid,
            include_stages=True,
        )
        ev = out.evaluation
        cat = f"{mode}_{fault}" if fault != "ok" else (f"stress_{mode}" if abs(rot) > 0 else f"clean_{mode}")
        per_category.setdefault(cat, {"total": 0, "roll_or_flag_ok": 0})
        per_category[cat]["total"] += 1

        # Save one visual example per adversarial case for the Failure Gallery
        if fault in ("unmapped", "ambiguous_id", "unreadable_blank") and fault not in sample_gallery_paths:
            gp = out_dir / f"{cid}_graded.png"
            cv2.imwrite(str(gp), out.stages["annotated"])
            sample_gallery_paths[fault] = str(gp)

        if fault == "ok":
            expected_entry = mapping.resolve(scode)
            if ev.code_result.raw_code == scode:
                code_ok += 1
            if expected_entry and ev.code_result.roll_no == expected_entry.roll_no:
                roll_ok += 1
            if ev.code_result.status == "VERIFIED" and not ev.review_required:
                flag_ok += 1
                per_category[cat]["roll_or_flag_ok"] += 1
        elif fault == "unmapped":
            if ev.code_result.raw_code == "C9999":
                code_ok += 1
            if ev.code_result.roll_no is None and "UNMAPPED_CODE" in ev.flags and ev.review_required:
                roll_ok += 1
                flag_ok += 1
                per_category[cat]["roll_or_flag_ok"] += 1
        elif fault == "ambiguous_id":
            if "AMBIGUOUS_ID" in ev.flags and ev.review_required:
                roll_ok += 1
                flag_ok += 1
                per_category[cat]["roll_or_flag_ok"] += 1
        elif fault == "unreadable_blank":
            if "UNREADABLE_CODE" in ev.flags and ev.review_required:
                roll_ok += 1
                flag_ok += 1
                per_category[cat]["roll_or_flag_ok"] += 1

        eq, tq, _, _ = _score_decisions_vs_gt(out.question_decisions, gt, tpl.question_blocks[0].options)
        graded_q_exact += eq
        graded_q_total += tq

    clean_stress_total = 14
    return {
        "total_sheets": total,
        "valid_id_decode_accuracy": round(code_ok / 17.0, 4),  # 14 clean/stress + 3 unmapped
        "roll_lookup_and_triage_accuracy": round(roll_ok / total, 4),
        "review_flag_accuracy": round(flag_ok / total, 4),
        "preserved_answer_grading_accuracy": round(graded_q_exact / max(graded_q_total, 1), 4),
        "clean_and_stress_subset_total": clean_stress_total,
        "per_category": per_category,
        "gallery_paths": sample_gallery_paths,
    }


def run_runtime_profiling(
    kaggle_sheets_dir: Union[str, Path] = "data/raw/kaggle/omr_sheets",
    sample4_dir: Union[str, Path] = "data/raw/omrchecker/samples/sample4",
) -> dict[str, Any]:
    """Profile per-stage DIP runtime across 49 Kaggle sheets, 3 OMRChecker sample4 sheets, and 12 synthetic sheets."""
    key = load_json_config("configs/default_answer_key.json", AnswerKeyConfig)
    scoring = load_json_config("configs/default_scoring.json", ScoringConfig)
    dip_params = DIPParamsConfig()

    def _profile_batch(items: Sequence[Union[str, Path, np.ndarray]], tpl: TemplateConfig) -> dict[str, Any]:
        stage_keys = [
            "preprocessing_ms",
            "registration_ms",
            "code_mapping_ms",
            "classification_ms",
            "evaluation_ms",
            "visualization_ms",
            "total_ms",
        ]
        bucket: dict[str, list[float]] = {k: [] for k in stage_keys}
        for item in items:
            out = evaluate_sheet(item, tpl, key, scoring, dip_params=dip_params, include_stages=False)
            for k in stage_keys:
                bucket[k].append(float(out.stage_timings_ms.get(k, 0.0)))
        summary = {}
        for k, vals in bucket.items():
            summary[k] = {
                "mean": round(float(np.mean(vals)), 2) if vals else 0.0,
                "std": round(float(np.std(vals)), 2) if vals else 0.0,
                "p95": round(float(np.percentile(vals, 95)), 2) if vals else 0.0,
            }
        return {"count": len(items), "stages": summary}

    k_tpl = load_json_config("configs/kaggle_omr_20q_template.json", TemplateConfig)
    k_files = sorted(Path(kaggle_sheets_dir).glob("*.JPG")) + sorted(Path(kaggle_sheets_dir).glob("*.jpg"))
    # Deduplicate on case-insensitive Windows filesystem
    seen_paths: dict[str, Path] = {str(p).lower(): p for p in k_files}
    k_unique = sorted(seen_paths.values(), key=lambda p: p.name)

    s4_tpl = load_json_config("configs/omrchecker_sample4_template.json", TemplateConfig)
    s4_files = sorted(Path(sample4_dir).glob("*.jpg"))

    syn_tpl = _build_default_synth_template_with_target()
    syn_imgs = [
        render_synthetic_sheet(syn_tpl, key, sheet_code=f"C10{i:02d}")[0] for i in range(1, 13)
    ]

    return {
        "kaggle_49sheets": _profile_batch(k_unique, k_tpl),
        "omrchecker_sample4_3sheets": _profile_batch(s4_files, s4_tpl),
        "canonical_synthetic_12sheets": _profile_batch(syn_imgs, syn_tpl),
    }


def export_benchmark_figures(
    summary: dict[str, Any],
    figures_dir: Union[str, Path] = "docs/figures",
) -> list[str]:
    """Render all 7 high-DPI benchmark figures into `docs/figures/`."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[str] = []

    # 1. Ablation Comparison Bar Chart
    ablation = summary["ablation"]
    labels = ["A: Baseline\nOtsu", "B: + Illum\nNorm", "C: + Geometric\nReg", "D: Full DIP\n(Final)"]
    synth_f1 = [r["synthetic_stress"]["bubble_f1"] * 100 for r in ablation]
    synth_q = [r["synthetic_stress"]["question_exact_accuracy"] * 100 for r in ablation]
    kag_f1 = [r["kaggle_10sheets_real"]["bubble_f1"] * 100 for r in ablation]
    kag_q = [r["kaggle_10sheets_real"]["question_exact_accuracy"] * 100 for r in ablation]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    x = np.arange(len(labels))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, synth_q, w, label="Question Exact Acc (%)", color="#2563eb")
    b2 = axes[0].bar(x + w / 2, synth_f1, w, label="Bubble F1 (%)", color="#10b981")
    axes[0].set_title("Ablation on Synthetic Mixed Stress Sheets")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Score (%)")
    axes[0].legend(loc="lower right")
    axes[0].bar_label(b1, fmt="%.1f", padding=2, fontsize=8.5)
    axes[0].bar_label(b2, fmt="%.1f", padding=2, fontsize=8.5)

    b3 = axes[1].bar(x - w / 2, kag_q, w, label="Question Exact Acc (%)", color="#2563eb")
    b4 = axes[1].bar(x + w / 2, kag_f1, w, label="Bubble F1 (%)", color="#10b981")
    axes[1].set_title("Ablation on Real Kaggle 10 Sheets (200 Qs)")
    axes[1].set_xticks(x, labels)
    axes[1].legend(loc="lower right")
    axes[1].bar_label(b3, fmt="%.1f", padding=2, fontsize=8.5)
    axes[1].bar_label(b4, fmt="%.1f", padding=2, fontsize=8.5)

    fig.suptitle("DIP Pipeline Component Ablation Study", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p1 = fig_dir / "ablation_comparison.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    created.append(str(p1))

    # 2. Model Comparison Bar Chart (Patches vs Zero-Shot Real Sheets)
    patch_bin = summary["ml_baselines"]["patch_test_binary"]
    cross = summary["cross_dataset_comparison"]
    model_names = ["Classical DIP", "RBF-SVM", "TinyOMRCNN"]
    patch_f1s = [m["macro_f1"] * 100 for m in patch_bin]
    kag_accs = [r["question_exact_accuracy"] * 100 for r in cross["kaggle_real_10sheets"]]
    s4_accs = [r["question_exact_accuracy"] * 100 for r in cross["omrchecker_sample4_framed"]]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    xm = np.arange(len(model_names))
    bw = 0.25
    bars_a = ax.bar(xm - bw, patch_f1s, bw, label="Kaggle Patch Test F1 (%)", color="#6366f1")
    bars_b = ax.bar(xm, kag_accs, bw, label="Kaggle 10 Real Sheets Q-Acc (%)", color="#0ea5e9")
    bars_c = ax.bar(xm + bw, s4_accs, bw, label="OMRChecker sample4 (Zero-Shot Framed Q-Acc %)", color="#14b8a6")
    ax.set_xticks(xm, model_names)
    ax.set_ylim(0, 126)
    ax.set_ylabel("Accuracy / F1 (%)")
    ax.set_title("Classical DIP vs. ML & CNN Baselines: Patch Split vs. Zero-Shot Real Sheets", fontweight="bold")
    ax.legend(loc="upper center", ncol=3, fontsize=9)
    for grp in (bars_a, bars_b, bars_c):
        ax.bar_label(grp, fmt="%.1f", padding=2, fontsize=8.5)
    fig.tight_layout()
    p2 = fig_dir / "model_comparison_bar.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    created.append(str(p2))

    # 3. Confusion Matrices (4-Class RBF-SVM, 4-Class TinyOMRCNN, Real-Sheet Full DIP)
    svm4_m = summary["ml_baselines"]["patch_test_4class"][0]
    cnn4_m = summary["ml_baselines"]["patch_test_4class"][1]
    dip_kag = cross["kaggle_real_10sheets"][0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    sns.heatmap(
        svm4_m["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=svm4_m["class_names"],
        yticklabels=svm4_m["class_names"],
        ax=axes[0],
        cbar=False,
    )
    axes[0].set_title(f"RBF-SVM 4-Class Patch Test\n(Acc={svm4_m['accuracy']*100:.1f}%)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    sns.heatmap(
        cnn4_m["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=cnn4_m["class_names"],
        yticklabels=cnn4_m["class_names"],
        ax=axes[1],
        cbar=False,
    )
    axes[1].set_title(f"TinyOMRCNN 4-Class Patch Test\n(Acc={cnn4_m['accuracy']*100:.1f}%)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    sns.heatmap(
        dip_kag["confusion_matrix_binary"],
        annot=True,
        fmt="d",
        cmap="PuBuGn",
        xticklabels=["unmarked", "marked"],
        yticklabels=["unmarked", "marked"],
        ax=axes[2],
        cbar=False,
    )
    axes[2].set_title(f"Full DIP on Kaggle 10 Sheets (800 Bubbles)\n(Bubble F1={dip_kag['bubble_f1']*100:.1f}%)")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("True")

    fig.suptitle("Confusion Matrices Across Patch Classification and Real-Sheet Evaluation", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p3 = fig_dir / "confusion_matrices_models.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    created.append(str(p3))

    # 4. TinyOMRCNN Training Curves (Loss and Validation F1)
    h4 = summary["ml_baselines"]["cnn_4class_history"]
    h2 = summary["ml_baselines"]["cnn_binary_history"]
    epochs_4 = np.arange(1, len(h4["train_loss"]) + 1)
    epochs_2 = np.arange(1, len(h2["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].plot(epochs_4, h4["train_loss"], label="4-Class Train Loss", color="#2563eb")
    axes[0].plot(epochs_4, h4["valid_loss"], label="4-Class Valid Loss", color="#60a5fa", linestyle="--")
    axes[0].plot(epochs_2, h2["train_loss"], label="Binary Train Loss", color="#059669")
    axes[0].plot(epochs_2, h2["valid_loss"], label="Binary Valid Loss", color="#34d399", linestyle="--")
    axes[0].set_title("TinyOMRCNN Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs_4, [v * 100 for v in h4["valid_macro_f1"]], label="4-Class Valid Macro F1 (%)", color="#2563eb", marker="o", markersize=3)
    axes[1].plot(epochs_2, [v * 100 for v in h2["valid_macro_f1"]], label="Binary Valid Macro F1 (%)", color="#059669", marker="s", markersize=3)
    axes[1].set_title("TinyOMRCNN Validation Macro F1 Trajectory")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1 (%)")
    axes[1].set_ylim(40, 104)
    axes[1].legend(loc="lower right")

    fig.suptitle("Lightweight PyTorch CNN (TinyOMRCNN) Training Convergence", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p4 = fig_dir / "cnn_training_curves.png"
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    created.append(str(p4))

    # 5. Five-Axis Stress-Test Curves
    stress = summary["stress_tests"]
    panels = [
        ("rotation_deg", "Rotation Angle (deg)", "Skew / Rotation Stress"),
        ("perspective_shift", "Keystone Shift Ratio", "Perspective Tilt Stress"),
        ("shadow_drop", "Shadow Brightness Drop", "Uneven Illumination Stress"),
        ("gaussian_noise_sigma", "Gaussian Noise Sigma", "Additive Sensor Noise Stress"),
        ("faint_mark_alpha", "Pencil Mark Alpha (Darkness)", "Faint Mark Sensitivity"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    flat_axes = axes.ravel()
    for idx, (ax_key, xlabel, title) in enumerate(panels):
        ax = flat_axes[idx]
        rows = stress[ax_key]
        xs = [r["level"] for r in rows]
        ax.plot(xs, [r["baseline_otsu_q_acc"] * 100 for r in rows], "o--", label="Baseline Otsu", color="#ef4444")
        ax.plot(xs, [r["full_dip_q_acc"] * 100 for r in rows], "s-", linewidth=2.2, label="Full DIP", color="#10b981")
        if "tiny_cnn_q_acc" in rows[0]:
            ax.plot(xs, [r["tiny_cnn_q_acc"] * 100 for r in rows], "^-.", label="TinyOMRCNN (Full Reg)", color="#6366f1")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Question Exact Acc (%)")
        ax.set_ylim(-5, 108)
        if ax_key == "faint_mark_alpha":
            ax.invert_xaxis()
        ax.legend(fontsize=8)

    # Use 6th subplot for Embedded Code & Triage Summary bar
    code_res = summary["code_mapping_benchmark"]
    ax_code = flat_axes[5]
    c_labels = ["ID Decode\nAccuracy", "Roll Lookup &\nTriage Acc", "Review Flag\nAccuracy", "Preserved\nGrading Acc"]
    c_vals = [
        code_res["valid_id_decode_accuracy"] * 100,
        code_res["roll_lookup_and_triage_accuracy"] * 100,
        code_res["review_flag_accuracy"] * 100,
        code_res["preserved_answer_grading_accuracy"] * 100,
    ]
    bars_code = ax_code.bar(c_labels, c_vals, color=["#0284c7", "#0d9488", "#d97706", "#16a34a"])
    ax_code.set_ylim(0, 114)
    ax_code.set_title(f"Embedded Code & Flag Benchmark ({code_res['total_sheets']} Sheets)")
    ax_code.set_ylabel("Accuracy (%)")
    ax_code.bar_label(bars_code, fmt="%.1f", padding=2, fontsize=8.5)

    fig.suptitle("Controlled Degradation Stress Curves & Embedded-Code Robustness", fontsize=14, fontweight="bold")
    fig.tight_layout()
    p5 = fig_dir / "stress_test_curves.png"
    fig.savefig(p5, dpi=200)
    plt.close(fig)
    created.append(str(p5))

    # 6. Runtime Stage Breakdown Chart
    rt = summary["runtime_profiling"]
    datasets_rt = [
        ("Kaggle Feeder Scans\n(49 Sheets)", rt["kaggle_49sheets"]),
        ("OMRChecker sample4\n(3 Mobile Photos)", rt["omrchecker_sample4_3sheets"]),
        ("Canonical 20Q Synth\n(12 Sheets)", rt["canonical_synthetic_12sheets"]),
    ]
    stage_names = [
        ("preprocessing_ms", "Preprocessing", "#3b82f6"),
        ("registration_ms", "Registration", "#8b5cf6"),
        ("code_mapping_ms", "Code Mapping", "#f59e0b"),
        ("classification_ms", "Classification", "#10b981"),
        ("evaluation_ms", "Evaluation", "#ec4899"),
        ("visualization_ms", "Visualization", "#64748b"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    y_pos = np.arange(len(datasets_rt))
    lefts = np.zeros(len(datasets_rt))
    for skey, s_label, col in stage_names:
        vals = np.array([d[1]["stages"][skey]["mean"] for d in datasets_rt])
        ax.barh(y_pos, vals, left=lefts, height=0.5, label=s_label, color=col)
        lefts += vals
    for idx, (dlabel, ddata) in enumerate(datasets_rt):
        tot_mean = ddata["stages"]["total_ms"]["mean"]
        tot_p95 = ddata["stages"]["total_ms"]["p95"]
        ax.text(lefts[idx] + 6, idx, f"Mean: {tot_mean:.1f} ms | p95: {tot_p95:.1f} ms", va="center", fontsize=9)

    ax.set_yticks(y_pos, [d[0] for d in datasets_rt])
    ax.set_xlim(0, max(lefts) * 1.48 if len(lefts) else 100)
    ax.set_ylim(-0.5, len(datasets_rt) - 0.1)
    ax.set_xlabel("Latency per Sheet (ms)")
    ax.set_title("Stage-Wise Pipeline Runtime Breakdown (CPU Wall-Clock Time)", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    fig.tight_layout()
    p6 = fig_dir / "runtime_breakdown.png"
    fig.savefig(p6, dpi=200)
    plt.close(fig)
    created.append(str(p6))

    # 7. Failure & Diagnostic Review Gallery (Visual Grid)
    key = load_json_config("configs/default_answer_key.json", AnswerKeyConfig)
    scoring = load_json_config("configs/default_scoring.json", ScoringConfig)
    tiles: list[tuple[str, np.ndarray]] = []

    kaggle_p10 = Path("data/raw/kaggle/omr_sheets/Page10.JPG")
    if kaggle_p10.exists():
        t_k = load_json_config("configs/kaggle_omr_20q_template.json", TemplateConfig)
        o10 = evaluate_sheet(kaggle_p10, t_k, key, scoring, include_stages=True)
        tiles.append(("Kaggle Page10 (Shadow + 90-deg Rot)", o10.stages["annotated"]))

    kaggle_p4 = Path("data/raw/kaggle/omr_sheets/Page4.JPG")
    if kaggle_p4.exists():
        t_k = load_json_config("configs/kaggle_omr_20q_template.json", TemplateConfig)
        o4 = evaluate_sheet(kaggle_p4, t_k, key, scoring, include_stages=True)
        tiles.append(("Kaggle Page4 (Hollow Blue Pen Edge Case)", o4.stages["annotated"]))

    s4_good = Path("data/raw/omrchecker/samples/sample4/IMG_20201116_143512.jpg")
    if s4_good.exists():
        t_s4 = load_json_config("configs/omrchecker_sample4_template.json", TemplateConfig)
        o_s4g = evaluate_sheet(s4_good, t_s4, key, scoring, include_stages=True)
        tiles.append(("OMRChecker sample4 (Aligned + Q7 Multi-Mark)", o_s4g.stages["annotated"]))

    s4_bad = Path("data/raw/omrchecker/samples/sample4/IMG_20201116_150717658.jpg")
    if s4_bad.exists():
        t_s4 = load_json_config("configs/omrchecker_sample4_template.json", TemplateConfig)
        o_s4b = evaluate_sheet(s4_bad, t_s4, key, scoring, include_stages=True)
        tiles.append(("OMRChecker sample4 (ALIGNMENT_LOW_CONFIDENCE)", o_s4b.stages["annotated"]))

    g_paths = summary["code_mapping_benchmark"].get("gallery_paths", {})
    for fault_k, title_k in [("unmapped", "Flagged: UNMAPPED_CODE (Graded)"), ("ambiguous_id", "Flagged: AMBIGUOUS_ID (Graded)")]:
        if fault_k in g_paths and Path(g_paths[fault_k]).exists():
            im = cv2.imread(g_paths[fault_k])
            if im is not None:
                tiles.append((title_k, im))

    if tiles:
        cols_g = 3
        rows_g = (len(tiles) + cols_g - 1) // cols_g
        fig, axes = plt.subplots(rows_g, cols_g, figsize=(15, 6.4 * rows_g))
        ax_list = np.array(axes).reshape(-1)
        for i, ax in enumerate(ax_list):
            ax.axis("off")
            if i < len(tiles):
                title_t, bgr = tiles[i]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ax.imshow(rgb)
                ax.set_title(title_t, fontsize=10.5, fontweight="bold")
        fig.suptitle("Diagnostic Showcase: Challenging Real Scans and Review-Flagged Cases", fontsize=14, fontweight="bold")
        fig.tight_layout()
        p7 = fig_dir / "failure_and_review_gallery.png"
        fig.savefig(p7, dpi=160)
        plt.close(fig)
        created.append(str(p7))

    return created


def run_full_benchmark_suite(
    figures_dir: Union[str, Path] = "docs/figures",
    summary_out: Union[str, Path] = "outputs/benchmarks/benchmark_summary.json",
    models_dir: Union[str, Path] = "models",
    skip_train: bool = False,
) -> dict[str, Any]:
    """Execute complete Phase 3 ML training, ablation, cross-eval, stress tests, profiling, and plotting."""
    ml_bundle = train_and_evaluate_all_baselines(models_dir=models_dir, skip_train=skip_train)
    svm_bin = ml_bundle["models"]["svm2"]
    cnn_bin = ml_bundle["models"]["cnn2"]

    ablation = run_ablation_benchmark()
    cross_eval = run_cross_dataset_model_comparison(svm_bin, cnn_bin)
    stress = run_stress_tests(cnn_binary=cnn_bin)
    code_bench = run_code_mapping_benchmark()
    runtime = run_runtime_profiling()

    summary: dict[str, Any] = {
        "ml_baselines": ml_bundle["metrics"],
        "ablation": ablation,
        "cross_dataset_comparison": cross_eval,
        "stress_tests": stress,
        "code_mapping_benchmark": code_bench,
        "runtime_profiling": runtime,
        "figures": [],
    }

    figures = export_benchmark_figures(summary, figures_dir=figures_dir)
    summary["figures"] = figures

    out_path = Path(summary_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Also export a crisp CSV summary table for easy inclusion in academic docs
    csv_path = out_path.parent / "ablation_and_models_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Category", "Name", "Dataset", "QuestionExactAcc", "BubbleF1", "MeanMsPerSheet"])
        for row in ablation:
            writer.writerow(
                [
                    "Ablation",
                    row["config"],
                    "Synthetic Mixed Stress",
                    row["synthetic_stress"]["question_exact_accuracy"],
                    row["synthetic_stress"]["bubble_f1"],
                    row["synthetic_stress"]["mean_ms_per_sheet"],
                ]
            )
            writer.writerow(
                [
                    "Ablation",
                    row["config"],
                    "Kaggle Real 10 Sheets",
                    row["kaggle_10sheets_real"]["question_exact_accuracy"],
                    row["kaggle_10sheets_real"]["bubble_f1"],
                    row["kaggle_10sheets_real"]["mean_ms_per_sheet"],
                ]
            )
        for row in cross_eval["kaggle_real_10sheets"]:
            writer.writerow(
                [
                    "CrossModel",
                    row["model"],
                    "Kaggle Real 10 Sheets",
                    row["question_exact_accuracy"],
                    row["bubble_f1"],
                    row["mean_ms_per_sheet"],
                ]
            )
        for row in cross_eval["omrchecker_sample4_framed"]:
            writer.writerow(
                [
                    "CrossModel",
                    row["model"],
                    "OMRChecker sample4 Framed",
                    row["question_exact_accuracy"],
                    row["bubble_f1"],
                    row["mean_ms_per_sheet"],
                ]
            )

    return summary
