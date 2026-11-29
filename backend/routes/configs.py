"""Configuration preset loading, Pydantic validation, and code-to-rollno CSV parsing endpoints."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import ValidationError

from backend.schemas import (
    ConfigValidationErrorItem,
    ConfigValidationRequest,
    ConfigValidationResponse,
    MappingExportRequest,
    MappingParseRequest,
    PresetBundle,
    PresetsListResponse,
)
from omr_eval.config import (
    AnswerKeyConfig,
    CodeMappingEntry,
    CodeMappingTable,
    DIPParamsConfig,
    ScoringConfig,
    TemplateConfig,
    load_code_mapping,
    load_json_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
GROUND_TRUTH_DIR = REPO_ROOT / "data" / "ground_truth"

router = APIRouter(prefix="/api/configs", tags=["configs"])


def _mapping_to_csv_text(table: CodeMappingTable) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=["sheet_code", "roll_no", "candidate_name", "booklet_set"]
    )
    writer.writeheader()
    for entry in table.entries.values():
        writer.writerow(
            {
                "sheet_code": entry.sheet_code,
                "roll_no": entry.roll_no,
                "candidate_name": entry.candidate_name,
                "booklet_set": entry.booklet_set or "",
            }
        )
    return buf.getvalue()


@router.get("/presets", response_model=PresetsListResponse)
def get_config_presets() -> PresetsListResponse:
    """Return built-in calibrated presets for canonical, Kaggle, and OMRChecker sheets."""
    default_key = load_json_config(CONFIGS_DIR / "default_answer_key.json", AnswerKeyConfig)
    default_scoring = load_json_config(CONFIGS_DIR / "default_scoring.json", ScoringConfig)
    default_dip = load_json_config(CONFIGS_DIR / "default_dip_params.json", DIPParamsConfig)
    sample_mapping = load_code_mapping(CONFIGS_DIR / "sample_code_to_rollno.csv")

    omr_map_path = GROUND_TRUTH_DIR / "omrchecker_code_to_rollno.csv"
    omr_mapping = load_code_mapping(omr_map_path) if omr_map_path.exists() else sample_mapping

    specs = [
        (
            "default",
            "Canonical 20Q + Fiducials & QR/ID",
            "Canonical 4-fiducial layout with 4-digit Bubble ID / QR code and 4 booklet sets (A-D).",
            CONFIGS_DIR / "default_template.json",
            sample_mapping,
        ),
        (
            "kaggle_20q",
            "Kaggle 20Q Feeder Scan",
            "Calibrated for rafay5555/omr-image-dataset (20 MCQs A-D with 2D affine lattice recovery).",
            CONFIGS_DIR / "kaggle_omr_20q_template.json",
            sample_mapping,
        ),
        (
            "omrchecker_sample4",
            "OMRChecker Sample4 (11Q Mobile)",
            "Calibrated for Udayraj123/OMRChecker sample4 tilted camera captures (11 MCQs A-D).",
            CONFIGS_DIR / "omrchecker_sample4_template.json",
            omr_mapping,
        ),
    ]

    bundles: list[PresetBundle] = []
    for pid, label, desc, tpl_path, m_table in specs:
        tpl = load_json_config(tpl_path, TemplateConfig)
        # Ensure canonical synth corner target_box is cleanly defined on default preset
        if pid == "default" and tpl.fiducials.target_box is None:
            tpl.fiducials.target_box = type(tpl.code_region.box)(x=0.03, y=0.03, w=0.94, h=0.94)
            tpl.fiducials.quadrant_search_fraction = max(tpl.fiducials.quadrant_search_fraction, 0.24)
        bundles.append(
            PresetBundle(
                id=pid,
                label=label,
                description=desc,
                template=tpl.model_dump(),
                answer_key=default_key.model_dump(),
                scoring=default_scoring.model_dump(),
                dip_params=default_dip.model_dump(),
                mapping_entries=[e.model_dump() for e in m_table.entries.values()],
                mapping_csv=_mapping_to_csv_text(m_table),
            )
        )

    return PresetsListResponse(presets=bundles)


def parse_mapping_payload(entries_raw: list[dict[str, Any]] | None, csv_text: str | None) -> CodeMappingTable:
    """Build a `CodeMappingTable` from structured entries or raw CSV text."""
    if entries_raw is not None:
        records = [CodeMappingEntry(**item) for item in entries_raw]
        return CodeMappingTable.from_records(records)
    if csv_text is not None and csv_text.strip():
        reader = csv.DictReader(io.StringIO(csv_text.strip()))
        records = []
        for row in reader:
            if not row.get("sheet_code") or not row.get("roll_no"):
                continue
            records.append(
                CodeMappingEntry(
                    sheet_code=str(row["sheet_code"]),
                    roll_no=str(row["roll_no"]),
                    candidate_name=str(row.get("candidate_name") or ""),
                    booklet_set=(str(row["booklet_set"]).strip() or None) if row.get("booklet_set") else None,
                )
            )
        return CodeMappingTable.from_records(records)
    return CodeMappingTable()


@router.post("/validate", response_model=ConfigValidationResponse)
def validate_configs(payload: ConfigValidationRequest) -> ConfigValidationResponse:
    """Validate arbitrary JSON config fragments against Pydantic v2 schemas."""
    errors: list[ConfigValidationErrorItem] = []
    normalized: dict[str, Any] = {}

    checks: list[tuple[str, Any, Any]] = [
        ("template", payload.template, TemplateConfig),
        ("answer_key", payload.answer_key, AnswerKeyConfig),
        ("scoring", payload.scoring, ScoringConfig),
        ("dip_params", payload.dip_params, DIPParamsConfig),
    ]
    for sec, data, model_cls in checks:
        if data is None:
            continue
        try:
            obj = model_cls.model_validate(data)
            normalized[sec] = obj.model_dump()
        except ValidationError as exc:
            for err in exc.errors():
                errors.append(
                    ConfigValidationErrorItem(
                        section=sec,
                        loc=".".join(str(p) for p in err.get("loc", [])),
                        message=str(err.get("msg", "Invalid value")),
                    )
                )

    if payload.mapping_entries is not None:
        try:
            table = parse_mapping_payload(payload.mapping_entries, None)
            normalized["mapping_entries"] = [e.model_dump() for e in table.entries.values()]
        except ValidationError as exc:
            for err in exc.errors():
                errors.append(
                    ConfigValidationErrorItem(
                        section="mapping_entries",
                        loc=".".join(str(p) for p in err.get("loc", [])),
                        message=str(err.get("msg", "Invalid mapping entry")),
                    )
                )

    return ConfigValidationResponse(valid=len(errors) == 0, errors=errors, normalized=normalized)


@router.post("/parse-mapping-csv")
def parse_mapping_csv(req: MappingParseRequest) -> dict[str, Any]:
    """Parse raw CSV text into validated CodeMappingEntry records."""
    try:
        table = parse_mapping_payload(None, req.csv_text)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "count": len(table.entries),
        "entries": [e.model_dump() for e in table.entries.values()],
        "csv_text": _mapping_to_csv_text(table),
    }


@router.post("/export-mapping-csv")
def export_mapping_csv(req: MappingExportRequest) -> dict[str, str]:
    """Serialize structured CodeMappingEntry objects cleanly into CSV format."""
    try:
        table = parse_mapping_payload(req.entries, None)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"csv_text": _mapping_to_csv_text(table)}
