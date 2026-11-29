"""Single-sheet and batch OMR evaluation endpoints, sample picker, and artifact downloads."""

from __future__ import annotations

import base64
import csv
import functools
import json
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import ValidationError

from backend.routes.configs import CONFIGS_DIR, REPO_ROOT, parse_mapping_payload
from backend.schemas import (
    BatchSummaryDTO,
    EvaluateBatchResponse,
    EvaluateSingleResponse,
    ItemStatDTO,
    QuestionOutcomeDTO,
    SampleBatchPreset,
    SampleSheetItem,
    SamplesListResponse,
    SheetEvaluationDTO,
)
from omr_eval.benchmark import perturb_rotation, perturb_shadow, render_synthetic_sheet
from omr_eval.bubble_classifier import classify_question_blocks, classify_set_bubble
from omr_eval.code_mapper import extract_and_map_code
from omr_eval.config import (
    AnswerKeyConfig,
    CodeMappingTable,
    DIPParamsConfig,
    ScoringConfig,
    TemplateConfig,
    load_code_mapping,
    load_json_config,
)
from omr_eval.evaluator import evaluate_responses
from omr_eval.ml_baseline import (
    CNNBubbleClassifier,
    SVMBubbleClassifier,
    classify_sheet_with_patch_model,
)
from omr_eval.pipeline import PipelineOutput, evaluate_sheet, export_batch_outputs
from omr_eval.preprocessing import preprocess_image
from omr_eval.registration import register_sheet
from omr_eval.visualizer import render_annotated_sheet, render_grid_overlay

MODELS_DIR = REPO_ROOT / "models"
WEB_RUNS_DIR = REPO_ROOT / "outputs" / "web_runs"

router = APIRouter(prefix="/api", tags=["evaluate"])


_FILE_SAMPLE_SPECS: list[dict[str, str]] = [
    {
        "id": "kaggle_page1",
        "label": "Kaggle Page 1 (Clean Feeder Scan)",
        "dataset": "Kaggle 20Q",
        "path": "data/raw/kaggle/omr_sheets/Page1.JPG",
        "recommended_preset": "kaggle_20q",
        "notes": "Clean ink fill scan from rafay5555/omr-image-dataset.",
    },
    {
        "id": "kaggle_page10",
        "label": "Kaggle Page 10 (Landscape + Heavy Shadow)",
        "dataset": "Kaggle 20Q",
        "path": "data/raw/kaggle/omr_sheets/Page10.JPG",
        "recommended_preset": "kaggle_20q",
        "notes": "Stored 90 deg rotated with harsh illumination shadow across the grid.",
    },
    {
        "id": "kaggle_page4",
        "label": "Kaggle Page 4 (Sparse Ink + Q13 Multi-Mark)",
        "dataset": "Kaggle 20Q",
        "path": "data/raw/kaggle/omr_sheets/Page4.JPG",
        "recommended_preset": "kaggle_20q",
        "notes": "Tests hollow pen loops, lattice scaling, and Q13 multi-marked detection.",
    },
    {
        "id": "kaggle_page27",
        "label": "Kaggle Page 27 (Dense Pencil Fills)",
        "dataset": "Kaggle 20Q",
        "path": "data/raw/kaggle/omr_sheets/Page27.JPG",
        "recommended_preset": "kaggle_20q",
        "notes": "All 20 questions answered with graphite pencil shading.",
    },
    {
        "id": "omrchecker_sample4_framed",
        "label": "OMRChecker Sample4 (Tilted Mobile Shot)",
        "dataset": "OMRChecker",
        "path": "data/raw/omrchecker/samples/sample4/IMG_20201116_143512.jpg",
        "recommended_preset": "omrchecker_sample4",
        "notes": "Mobile capture on dark desk (~6 deg skew) with Q7 multi-marked (B, C).",
    },
    {
        "id": "omrchecker_sample4_clipped",
        "label": "OMRChecker Sample4 (Clipped Edge / Review Flag)",
        "dataset": "OMRChecker",
        "path": "data/raw/omrchecker/samples/sample4/IMG_20201116_150717658.jpg",
        "recommended_preset": "omrchecker_sample4",
        "notes": "Off-center capture triggering ALIGNMENT_LOW_CONFIDENCE review triage.",
    },
]

_SYNTH_SAMPLE_SPECS: list[dict[str, str]] = [
    {
        "id": "synthetic_qr_C1003",
        "label": "Synthetic Canonical QR (C1003, Set C, -8 deg + Shadow)",
        "dataset": "Synthetic Canonical",
        "recommended_preset": "default",
        "notes": "Corner-fiducial sheet with QR code mapped to roll 2023CSB003, skew, and shadow.",
    },
    {
        "id": "synthetic_bubble_C1002",
        "label": "Synthetic Canonical Bubble-ID (C1002, Set B)",
        "dataset": "Synthetic Canonical",
        "recommended_preset": "default",
        "notes": "Corner-fiducial sheet with 4-digit bubble grid decoded to roll 2023CSB002.",
    },
    {
        "id": "synthetic_ambiguous_id",
        "label": "Synthetic Adversarial AMBIGUOUS_ID (Graded + Flagged)",
        "dataset": "Synthetic Canonical",
        "recommended_preset": "default",
        "notes": "Deliberately multi-marked ID column preserving answer grading under review flag.",
    },
]


@functools.lru_cache(maxsize=2)
def _load_cached_cnn() -> Optional[CNNBubbleClassifier]:
    p = MODELS_DIR / "tiny_cnn_binary.pt"
    return CNNBubbleClassifier.load(p) if p.exists() else None


@functools.lru_cache(maxsize=2)
def _load_cached_svm() -> Optional[SVMBubbleClassifier]:
    p = MODELS_DIR / "svm_bubble_binary.joblib"
    return SVMBubbleClassifier.load(p) if p.exists() else None


def _encode_png_b64(img: np.ndarray, max_dim: int = 1100) -> str:
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(
            img,
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Failed to encode intermediate stage PNG")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _parse_runtime_configs(
    template_json: Optional[str],
    answer_key_json: Optional[str],
    scoring_json: Optional[str],
    dip_params_json: Optional[str],
    mapping_json: Optional[str],
    mapping_csv: Optional[str],
) -> tuple[TemplateConfig, AnswerKeyConfig, ScoringConfig, DIPParamsConfig, CodeMappingTable]:
    try:
        if template_json:
            tpl = TemplateConfig.model_validate(json.loads(template_json))
        else:
            tpl = load_json_config(CONFIGS_DIR / "default_template.json", TemplateConfig)

        if answer_key_json:
            key = AnswerKeyConfig.model_validate(json.loads(answer_key_json))
        else:
            key = load_json_config(CONFIGS_DIR / "default_answer_key.json", AnswerKeyConfig)

        if scoring_json:
            scoring = ScoringConfig.model_validate(json.loads(scoring_json))
        else:
            scoring = load_json_config(CONFIGS_DIR / "default_scoring.json", ScoringConfig)

        if dip_params_json:
            dip_params = DIPParamsConfig.model_validate(json.loads(dip_params_json))
        else:
            dip_params = load_json_config(CONFIGS_DIR / "default_dip_params.json", DIPParamsConfig)

        if mapping_json:
            mapping = parse_mapping_payload(json.loads(mapping_json), None)
        elif mapping_csv:
            mapping = parse_mapping_payload(None, mapping_csv)
        else:
            mapping = load_code_mapping(CONFIGS_DIR / "sample_code_to_rollno.csv")

        return tpl, key, scoring, dip_params, mapping
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid configuration payload: {exc}") from exc


def _render_named_synthetic_sample(sample_id: str) -> np.ndarray:
    tpl = load_json_config(CONFIGS_DIR / "default_template.json", TemplateConfig)
    tpl.fiducials.target_box = tpl.fiducials.target_box or type(tpl.code_region.box)(
        x=0.03, y=0.03, w=0.94, h=0.94
    )
    tpl.fiducials.quadrant_search_fraction = max(tpl.fiducials.quadrant_search_fraction, 0.24)
    key = load_json_config(CONFIGS_DIR / "default_answer_key.json", AnswerKeyConfig)

    if sample_id == "synthetic_qr_C1003":
        raw, _, _ = render_synthetic_sheet(
            tpl,
            key,
            booklet_set="C",
            sheet_code="C1003",
            code_mode="qr",
            mark_alpha=0.82,
            multi_mark_questions=[6],
            unattempted_questions=[18],
        )
        return perturb_rotation(perturb_shadow(raw, 0.42), -8.0)

    if sample_id == "synthetic_bubble_C1002":
        raw, _, _ = render_synthetic_sheet(
            tpl,
            key,
            booklet_set="B",
            sheet_code="C1002",
            code_mode="bubble_grid",
            mark_alpha=0.85,
            smudge_questions=[11],
        )
        return raw

    if sample_id == "synthetic_ambiguous_id":
        raw, _, _ = render_synthetic_sheet(
            tpl,
            key,
            booklet_set="A",
            sheet_code="C1004",
            code_mode="bubble_grid",
            mark_alpha=0.80,
            multi_mark_questions=[5],
            code_fault="ambiguous_id",
        )
        return raw

    raise HTTPException(status_code=404, detail=f"Unknown synthetic sample_id: {sample_id}")


def _load_sample_source(sample_id: str) -> tuple[str, np.ndarray]:
    for spec in _FILE_SAMPLE_SPECS:
        if spec["id"] == sample_id:
            abs_p = REPO_ROOT / spec["path"]
            if not abs_p.exists():
                raise HTTPException(status_code=404, detail=f"Dataset image not found locally: {spec['path']}")
            img = cv2.imread(str(abs_p), cv2.IMREAD_COLOR)
            if img is None:
                raise HTTPException(status_code=500, detail=f"Failed to decode sample image: {spec['path']}")
            return abs_p.stem, img

    for spec in _SYNTH_SAMPLE_SPECS:
        if spec["id"] == sample_id:
            return sample_id, _render_named_synthetic_sample(sample_id)

    raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")


def _run_pipeline_with_classifier(
    source_bgr: np.ndarray,
    sheet_id: str,
    tpl: TemplateConfig,
    key: AnswerKeyConfig,
    scoring: ScoringConfig,
    mapping: CodeMappingTable,
    dip_params: DIPParamsConfig,
    classifier_mode: Literal["dip", "tiny_cnn", "rbf_svm"],
    include_stages: bool,
) -> PipelineOutput:
    if classifier_mode == "dip":
        return evaluate_sheet(
            source=source_bgr,
            template=tpl,
            answer_key=key,
            scoring=scoring,
            mapping_table=mapping,
            dip_params=dip_params,
            sheet_id=sheet_id,
            include_stages=include_stages,
        )

    clf = _load_cached_cnn() if classifier_mode == "tiny_cnn" else _load_cached_svm()
    if clf is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model checkpoint for '{classifier_mode}' is not available in models/.",
        )

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    prep = preprocess_image(source_bgr, tpl, dip_params)
    timings["preprocessing_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    reg = register_sheet(
        prep.normalized,
        prep.gray,
        prep.oriented_bgr,
        tpl,
        enable_registration=dip_params.enable_registration,
    )
    timings["registration_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

    t2 = time.perf_counter()
    code_res = extract_and_map_code(reg.aligned_gray, tpl, dip_params, mapping)
    timings["code_mapping_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)

    t3 = time.perf_counter()
    detected_set, set_ambiguous, _, set_scores = classify_set_bubble(
        reg.aligned_gray, tpl, dip_params
    )
    _, full_mask = classify_question_blocks(
        reg.aligned_gray,
        tpl,
        dip_params,
        allow_lattice_discovery=(reg.method_used not in ("fiducials", "page_contour")),
    )
    q_decisions, _ = classify_sheet_with_patch_model(source_bgr, tpl, clf, dip_params=dip_params)
    timings["classification_ms"] = round((time.perf_counter() - t3) * 1000.0, 2)

    t4 = time.perf_counter()
    evaluation = evaluate_responses(
        sheet_id=sheet_id,
        image_path="<web>",
        template=tpl,
        answer_key=key,
        scoring=scoring,
        code_result=code_res,
        question_decisions=q_decisions,
        detected_set=detected_set,
        set_ambiguous=set_ambiguous,
        extra_flags=reg.flags,
    )
    timings["evaluation_ms"] = round((time.perf_counter() - t4) * 1000.0, 2)

    t5 = time.perf_counter()
    annotated = render_annotated_sheet(
        reg.aligned_bgr, evaluation, q_decisions, set_scores, code_res.bubble_scores, reg.method_used
    )
    stages: dict[str, np.ndarray] = {"annotated": annotated}
    if include_stages:
        stages["original"] = prep.original_bgr
        stages["normalized"] = prep.normalized
        stages["aligned"] = reg.aligned_bgr
        stages["grid_overlay"] = render_grid_overlay(
            reg.aligned_bgr, tpl, q_decisions, set_scores, code_res.bubble_scores
        )
        stages["binary_mask"] = full_mask
    timings["visualization_ms"] = round((time.perf_counter() - t5) * 1000.0, 2)
    timings["total_ms"] = round(sum(timings.values()), 2)

    return PipelineOutput(
        evaluation=evaluation,
        stage_timings_ms=timings,
        registration_method=reg.method_used,
        skew_angle_deg=round(reg.skew_angle_deg, 3),
        alignment_confidence=round(reg.confidence, 3),
        question_decisions=q_decisions,
        stages=stages,
    )


def _to_evaluation_dto(
    out: PipelineOutput,
    classifier_mode: Literal["dip", "tiny_cnn", "rbf_svm"],
    annotated_url: Optional[str] = None,
) -> SheetEvaluationDTO:
    ev = out.evaluation
    q_dtos: list[QuestionOutcomeDTO] = []
    for q_num, qe in sorted(ev.question_results.items()):
        dec = out.question_decisions.get(q_num)
        opt_scores = (
            {b.label: round(float(b.mark_score), 4) for b in dec.bubble_scores} if dec else {}
        )
        max_sc = max(opt_scores.values()) if opt_scores else 0.0
        q_dtos.append(
            QuestionOutcomeDTO(
                question_number=q_num,
                selected=qe.selected,
                correct_answer=qe.correct_answer,
                outcome=qe.outcome,
                marks_awarded=qe.marks_awarded,
                low_contrast=qe.low_contrast,
                max_mark_score=round(max_sc, 4),
                option_scores=opt_scores,
            )
        )

    return SheetEvaluationDTO(
        sheet_id=ev.sheet_id,
        classifier_mode=classifier_mode,
        embedded_code=ev.code_result.raw_code,
        decode_mode=ev.code_result.decode_mode_used,
        code_status=ev.code_result.status,
        roll_no=ev.code_result.roll_no,
        candidate_name=ev.code_result.candidate_name,
        booklet_set=ev.booklet_set,
        set_source=ev.set_source,
        total_score=ev.total_score,
        max_possible_score=ev.max_possible_score,
        percentage=ev.percentage,
        correct_count=ev.correct_count,
        wrong_count=ev.wrong_count,
        unattempted_count=ev.unattempted_count,
        multi_marked_count=ev.multi_marked_count,
        low_contrast_count=ev.low_contrast_count,
        registration_method=out.registration_method,
        skew_angle_deg=out.skew_angle_deg,
        alignment_confidence=out.alignment_confidence,
        review_required=ev.review_required,
        flags=ev.flags,
        stage_timings_ms=out.stage_timings_ms,
        questions=q_dtos,
        annotated_url=annotated_url,
    )


@router.get("/samples", response_model=SamplesListResponse)
def list_samples() -> SamplesListResponse:
    """List curated real dataset sheets and built-in synthetic benchmark scenarios."""
    items: list[SampleSheetItem] = []
    for spec in _FILE_SAMPLE_SPECS:
        if (REPO_ROOT / spec["path"]).exists():
            items.append(
                SampleSheetItem(
                    id=spec["id"],
                    label=spec["label"],
                    dataset=spec["dataset"],
                    recommended_preset=spec["recommended_preset"],
                    notes=spec["notes"],
                )
            )
    for spec in _SYNTH_SAMPLE_SPECS:
        items.append(
            SampleSheetItem(
                id=spec["id"],
                label=spec["label"],
                dataset=spec["dataset"],
                recommended_preset=spec["recommended_preset"],
                notes=spec["notes"],
            )
        )

    batches = [
        SampleBatchPreset(
            id="synthetic_triage_demo",
            label="Synthetic Triage Suite (6 Sheets)",
            recommended_preset="default",
            count=6,
            description="Canonical sheets testing QR, Bubble-ID, VERIFIED, UNMAPPED_CODE, AMBIGUOUS_ID, and UNREADABLE_CODE.",
        ),
        SampleBatchPreset(
            id="kaggle_10",
            label="Kaggle Transcribed 10 Sheets",
            recommended_preset="kaggle_20q",
            count=10,
            description="10 diverse real scanned pages from rafay5555/omr-image-dataset (Page1..Page45).",
        ),
        SampleBatchPreset(
            id="omrchecker_sample4",
            label="OMRChecker Sample4 (3 Mobile Captures)",
            recommended_preset="omrchecker_sample4",
            count=3,
            description="3 real smartphone desk photos from Udayraj123/OMRChecker/samples/sample4.",
        ),
    ]
    return SamplesListResponse(samples=items, batch_presets=batches)


@router.post("/evaluate", response_model=EvaluateSingleResponse)
async def evaluate_single_endpoint(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    template_json: Optional[str] = Form(default=None),
    answer_key_json: Optional[str] = Form(default=None),
    scoring_json: Optional[str] = Form(default=None),
    dip_params_json: Optional[str] = Form(default=None),
    mapping_json: Optional[str] = Form(default=None),
    mapping_csv: Optional[str] = Form(default=None),
    classifier_mode: Literal["dip", "tiny_cnn", "rbf_svm"] = Form(default="dip"),
    include_stages: bool = Form(default=True),
) -> EvaluateSingleResponse:
    """Evaluate one uploaded or built-in sample OMR sheet and return DIP stage previews."""
    tpl, key, scoring, dip_params, mapping = _parse_runtime_configs(
        template_json, answer_key_json, scoring_json, dip_params_json, mapping_json, mapping_csv
    )

    if file is not None:
        raw_bytes = await file.read()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=400, detail=f"Could not decode uploaded image: {file.filename}")
        sheet_id = Path(file.filename or "uploaded_sheet").stem
    elif sample_id:
        sheet_id, bgr = _load_sample_source(sample_id)
    else:
        raise HTTPException(status_code=400, detail="Provide either an image file or sample_id.")

    out = _run_pipeline_with_classifier(
        source_bgr=bgr,
        sheet_id=sheet_id,
        tpl=tpl,
        key=key,
        scoring=scoring,
        mapping=mapping,
        dip_params=dip_params,
        classifier_mode=classifier_mode,
        include_stages=include_stages,
    )

    stages_b64: dict[str, str] = {}
    if include_stages:
        for k_name in ("original", "normalized", "aligned", "grid_overlay", "binary_mask", "annotated"):
            if k_name in out.stages:
                stages_b64[k_name] = _encode_png_b64(out.stages[k_name])
    elif "annotated" in out.stages:
        stages_b64["annotated"] = _encode_png_b64(out.stages["annotated"])

    return EvaluateSingleResponse(
        evaluation=_to_evaluation_dto(out, classifier_mode=classifier_mode),
        stages=stages_b64,
    )


def _load_batch_preset_images(batch_id: str, tpl: TemplateConfig, key: AnswerKeyConfig) -> list[tuple[str, np.ndarray]]:
    if batch_id == "kaggle_10":
        gt_p = REPO_ROOT / "data" / "ground_truth" / "kaggle_omr_10sheets_gt.json"
        if not gt_p.exists():
            raise HTTPException(status_code=404, detail="kaggle_omr_10sheets_gt.json not found")
        payload = json.loads(gt_p.read_text(encoding="utf-8"))
        items: list[tuple[str, np.ndarray]] = []
        for s in payload["sheets"]:
            img_p = REPO_ROOT / s["image_path"]
            im = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            if im is not None:
                items.append((s["sheet_id"], im))
        return items

    if batch_id == "omrchecker_sample4":
        s4_dir = REPO_ROOT / "data" / "raw" / "omrchecker" / "samples" / "sample4"
        items = []
        for img_p in sorted(s4_dir.glob("*.jpg")):
            im = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            if im is not None:
                items.append((img_p.stem, im))
        return items

    if batch_id == "synthetic_triage_demo":
        # Generate 6 synthetic sheets demonstrating clean grading + all review flags
        synth_tpl = tpl.model_copy(deep=True)
        synth_tpl.fiducials.target_box = synth_tpl.fiducials.target_box or type(synth_tpl.code_region.box)(
            x=0.03, y=0.03, w=0.94, h=0.94
        )
        synth_tpl.fiducials.quadrant_search_fraction = max(synth_tpl.fiducials.quadrant_search_fraction, 0.24)
        specs = [
            ("synth_01_verified_bubble", "C1001", "A", "bubble_grid", 0.0, 0.0, "ok"),
            ("synth_02_verified_qr_skew", "C1003", "C", "qr", -8.0, 0.40, "ok"),
            ("synth_03_verified_setD", "C1004", "D", "bubble_grid", 5.0, 0.25, "ok"),
            ("synth_04_unmapped_code", "C1001", "B", "bubble_grid", 0.0, 0.0, "unmapped"),
            ("synth_05_ambiguous_id", "C1002", "C", "bubble_grid", 0.0, 0.0, "ambiguous_id"),
            ("synth_06_unreadable_code", "C1003", "A", "bubble_grid", 0.0, 0.0, "unreadable_blank"),
        ]
        items = []
        for sid, code, bset, mode, rot, shd, fault in specs:
            raw, _, _ = render_synthetic_sheet(
                synth_tpl,
                key,
                booklet_set=bset,
                sheet_code=code,
                code_mode=mode,  # type: ignore[arg-type]
                multi_mark_questions=[6] if "03" in sid else (),
                code_fault=fault,  # type: ignore[arg-type]
            )
            im = perturb_rotation(perturb_shadow(raw, shd), rot)
            items.append((sid, im))
        return items

    raise HTTPException(status_code=404, detail=f"Unknown sample_batch_id: {batch_id}")


@router.post("/evaluate-batch", response_model=EvaluateBatchResponse)
async def evaluate_batch_endpoint(
    files: list[UploadFile] = File(default=[]),
    sample_batch_id: Optional[str] = Form(default=None),
    template_json: Optional[str] = Form(default=None),
    answer_key_json: Optional[str] = Form(default=None),
    scoring_json: Optional[str] = Form(default=None),
    dip_params_json: Optional[str] = Form(default=None),
    mapping_json: Optional[str] = Form(default=None),
    mapping_csv: Optional[str] = Form(default=None),
    classifier_mode: Literal["dip", "tiny_cnn", "rbf_svm"] = Form(default="dip"),
) -> EvaluateBatchResponse:
    """Evaluate a batch of uploaded sheets or a built-in dataset preset and persist downloadable exports."""
    tpl, key, scoring, dip_params, mapping = _parse_runtime_configs(
        template_json, answer_key_json, scoring_json, dip_params_json, mapping_json, mapping_csv
    )

    inputs: list[tuple[str, np.ndarray]] = []
    if files:
        for f in files:
            raw = await f.read()
            im = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                inputs.append((Path(f.filename or f"sheet_{len(inputs) + 1}").stem, im))
    elif sample_batch_id:
        inputs = _load_batch_preset_images(sample_batch_id, tpl, key)

    if not inputs:
        raise HTTPException(status_code=400, detail="Provide uploaded files or a valid sample_batch_id.")

    run_id = uuid.uuid4().hex[:10]
    run_dir = WEB_RUNS_DIR / run_id

    outputs: list[PipelineOutput] = []
    for sid, bgr in inputs:
        outputs.append(
            _run_pipeline_with_classifier(
                source_bgr=bgr,
                sheet_id=sid,
                tpl=tpl,
                key=key,
                scoring=scoring,
                mapping=mapping,
                dip_params=dip_params,
                classifier_mode=classifier_mode,
                include_stages=False,
            )
        )

    export_batch_outputs(outputs, out_dir=run_dir, save_stages=False)

    result_dtos: list[SheetEvaluationDTO] = []
    review_dtos: list[SheetEvaluationDTO] = []
    for out in outputs:
        stem = out.evaluation.sheet_id
        ann_url = f"/static/runs/{run_id}/annotated/{stem}_graded.png"
        dto = _to_evaluation_dto(out, classifier_mode=classifier_mode, annotated_url=ann_url)
        result_dtos.append(dto)
        if dto.review_required:
            review_dtos.append(dto)

    # Read exported item_analysis.csv so frontend receives identical stats
    item_stats: list[ItemStatDTO] = []
    item_csv_path = run_dir / "item_analysis.csv"
    if item_csv_path.exists():
        with item_csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                item_stats.append(
                    ItemStatDTO(
                        question_number=int(row["question_number"]),
                        total_sheets=int(row["total_sheets"]),
                        correct=int(row["correct"]),
                        wrong=int(row["wrong"]),
                        unattempted=int(row["unattempted"]),
                        multi_marked=int(row["multi_marked"]),
                        accuracy_pct=float(row["accuracy_pct"]),
                    )
                )

    totals_ms = [float(o.stage_timings_ms.get("total_ms", 0.0)) for o in outputs]
    scores = [float(o.evaluation.total_score) for o in outputs]
    pcts = [float(o.evaluation.percentage) for o in outputs]

    summary = BatchSummaryDTO(
        run_id=run_id,
        total_sheets=len(result_dtos),
        flagged_count=len(review_dtos),
        mean_score=round(float(np.mean(scores)), 2) if scores else 0.0,
        mean_percentage=round(float(np.mean(pcts)), 2) if pcts else 0.0,
        mean_total_ms=round(float(np.mean(totals_ms)), 2) if totals_ms else 0.0,
        p95_total_ms=round(float(np.percentile(totals_ms, 95)), 2) if totals_ms else 0.0,
        artifacts={
            "results_csv": f"/api/runs/{run_id}/export/results.csv",
            "review_queue_csv": f"/api/runs/{run_id}/export/review_queue.csv",
            "item_analysis_csv": f"/api/runs/{run_id}/export/item_analysis.csv",
            "results_json": f"/api/runs/{run_id}/export/results.json",
        },
    )

    return EvaluateBatchResponse(
        summary=summary,
        results=result_dtos,
        review_queue=review_dtos,
        item_analysis=item_stats,
    )


@router.get("/runs/{run_id}/export/{artifact}")
def download_run_artifact(run_id: str, artifact: str) -> FileResponse:
    """Download an exported CSV or JSON report from a completed batch run."""
    allowed = {"results.csv", "review_queue.csv", "item_analysis.csv", "results.json"}
    if artifact not in allowed or not run_id.isalnum():
        raise HTTPException(status_code=404, detail="Requested export artifact not found.")
    target = (WEB_RUNS_DIR / run_id / artifact).resolve()
    if not target.exists() or target.parent.parent != WEB_RUNS_DIR.resolve():
        raise HTTPException(status_code=404, detail="Artifact does not exist.")
    media = "application/json" if artifact.endswith(".json") else "text/csv"
    return FileResponse(path=str(target), filename=f"{run_id}_{artifact}", media_type=media)
