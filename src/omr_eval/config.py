"""Configuration schemas and JSON/CSV loaders for the OMR evaluation system."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class NormalizedBox(BaseModel):
    """Axis-aligned bounding box in canonical normalized coordinates [0.0, 1.0]."""

    x: float = Field(..., ge=0.0, lt=1.0, description="Left X coordinate in [0, 1)")
    y: float = Field(..., ge=0.0, lt=1.0, description="Top Y coordinate in [0, 1)")
    w: float = Field(..., gt=0.0, le=1.0, description="Normalized width in (0, 1]")
    h: float = Field(..., gt=0.0, le=1.0, description="Normalized height in (0, 1]")

    @model_validator(mode="after")
    def _validate_bounds(self) -> "NormalizedBox":
        if self.x + self.w > 1.001:
            raise ValueError(f"Box right edge x + w = {self.x + self.w:.4f} exceeds 1.0")
        if self.y + self.h > 1.001:
            raise ValueError(f"Box bottom edge y + h = {self.y + self.h:.4f} exceeds 1.0")
        return self

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Convert normalized box to integer pixel coordinates (x1, y1, x2, y2)."""
        x1 = max(0, min(width - 1, int(round(self.x * width))))
        y1 = max(0, min(height - 1, int(round(self.y * height))))
        x2 = max(x1 + 1, min(width, int(round((self.x + self.w) * width))))
        y2 = max(y1 + 1, min(height, int(round((self.y + self.h) * height))))
        return x1, y1, x2, y2


class FiducialSpec(BaseModel):
    """Configuration for corner fiducial marker detection and geometric fallbacks."""

    enabled: bool = True
    expected_corners: int = Field(default=4, ge=4, le=4)
    quadrant_search_fraction: float = Field(default=0.22, gt=0.05, le=0.45)
    min_area_ratio: float = Field(default=0.0001, gt=0.0, lt=0.1)
    max_area_ratio: float = Field(default=0.02, gt=0.0001, lt=0.25)
    aspect_ratio_min: float = Field(default=0.5, gt=0.1, le=1.0)
    aspect_ratio_max: float = Field(default=2.0, ge=1.0, le=5.0)
    target_box: Optional[NormalizedBox] = Field(
        default=None,
        description=(
            "Optional canonical normalized box spanned by the 4 detected fiducial centroids. "
            "Defaults to outer page inset [0.03, 0.03, 0.94, 0.94] when omitted."
        ),
    )
    fallback_to_page_contour: bool = True
    fallback_to_hough_deskew: bool = True


class CodeRegionSpec(BaseModel):
    """Specification for the embedded sheet code region (bubble ID grid and/or QR/barcode)."""

    enabled: bool = True
    mode: Literal["bubble_grid", "qr", "barcode", "auto"] = "auto"
    box: NormalizedBox
    qr_box: Optional[NormalizedBox] = None
    num_columns: int = Field(default=4, ge=1, le=20)
    rows_per_column: int = Field(default=10, ge=2, le=36)
    alphabet: str = Field(default="0123456789", min_length=2)
    column_major: bool = True
    bubble_radius_ratio: float = Field(default=0.012, gt=0.001, le=0.08)
    code_prefix: str = ""

    @model_validator(mode="after")
    def _validate_alphabet_length(self) -> "CodeRegionSpec":
        if self.mode in ("bubble_grid", "auto") and len(self.alphabet) < self.rows_per_column:
            raise ValueError(
                f"alphabet length ({len(self.alphabet)}) must be >= rows_per_column ({self.rows_per_column})"
            )
        return self


class SetRegionSpec(BaseModel):
    """Specification for identifying the question paper booklet set (default A, B, C, D)."""

    enabled: bool = True
    source: Literal["bubble", "code_mapping", "default"] = "bubble"
    box: Optional[NormalizedBox] = None
    sets: list[str] = Field(default_factory=lambda: ["A", "B", "C", "D"], min_length=1)
    default_set: str = "A"
    bubble_radius_ratio: float = Field(default=0.012, gt=0.001, le=0.08)
    orientation: Literal["horizontal", "vertical"] = "horizontal"

    @model_validator(mode="after")
    def _validate_set_config(self) -> "SetRegionSpec":
        self.sets = [s.strip().upper() for s in self.sets]
        self.default_set = self.default_set.strip().upper()
        if self.default_set not in self.sets:
            raise ValueError(f"default_set '{self.default_set}' must be one of {self.sets}")
        if self.enabled and self.source == "bubble" and self.box is None:
            raise ValueError("SetRegionSpec.box is required when source == 'bubble'")
        return self


class QuestionBlockSpec(BaseModel):
    """Defines a contiguous rectangular block of MCQ bubble rows."""

    name: str = Field(..., min_length=1)
    start_question: int = Field(..., ge=1)
    num_questions: int = Field(..., ge=1)
    options: list[str] = Field(default_factory=lambda: ["A", "B", "C", "D"], min_length=2)
    box: NormalizedBox
    bubble_radius_ratio: float = Field(default=0.012, gt=0.001, le=0.08)
    orientation: Literal["row_per_question", "col_per_question"] = "row_per_question"

    @field_validator("options")
    @classmethod
    def _normalize_options(cls, value: list[str]) -> list[str]:
        cleaned = [opt.strip().upper() for opt in value]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("QuestionBlockSpec.options must be unique")
        return cleaned


class TemplateConfig(BaseModel):
    """Master JSON-configurable layout template for an OMR sheet design."""

    name: str = Field(..., min_length=1)
    description: str = ""
    canonical_width: int = Field(default=1600, ge=300, le=6000)
    canonical_height: int = Field(default=2200, ge=300, le=8000)
    fiducials: FiducialSpec = Field(default_factory=FiducialSpec)
    code_region: CodeRegionSpec
    set_region: SetRegionSpec = Field(default_factory=SetRegionSpec)
    question_blocks: list[QuestionBlockSpec] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_unique_questions(self) -> "TemplateConfig":
        seen: set[int] = set()
        for block in self.question_blocks:
            q_range = range(block.start_question, block.start_question + block.num_questions)
            overlap = seen.intersection(q_range)
            if overlap:
                raise ValueError(
                    f"Question numbers {sorted(overlap)} overlap in block '{block.name}'"
                )
            seen.update(q_range)
        return self

    @property
    def total_questions(self) -> int:
        return sum(b.num_questions for b in self.question_blocks)

    def question_numbers(self) -> list[int]:
        nums: list[int] = []
        for block in self.question_blocks:
            nums.extend(range(block.start_question, block.start_question + block.num_questions))
        return sorted(nums)


class AnswerKeyConfig(BaseModel):
    """Multi-set answer key (defaults to 4 sets: A, B, C, D) plus dropped/bonus overrides."""

    name: str = "Default 4-Set Answer Key"
    default_set: str = "A"
    sets: dict[str, dict[int, str]] = Field(..., min_length=1)
    dropped_questions: list[int] = Field(default_factory=list)
    bonus_questions: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _normalize_sets(self) -> "AnswerKeyConfig":
        normalized_sets: dict[str, dict[int, str]] = {}
        for set_id, mapping in self.sets.items():
            key = set_id.strip().upper()
            normalized_sets[key] = {int(q): ans.strip().upper() for q, ans in mapping.items()}
        self.sets = normalized_sets
        self.default_set = self.default_set.strip().upper()
        if self.default_set not in self.sets:
            raise ValueError(
                f"default_set '{self.default_set}' not found in answer key sets {list(self.sets.keys())}"
            )
        return self

    def get_set_key(self, set_id: Optional[str]) -> tuple[str, dict[int, str], bool]:
        """Return (resolved_set_id, key_dict, used_fallback)."""
        if set_id:
            candidate = set_id.strip().upper()
            if candidate in self.sets:
                return candidate, self.sets[candidate], False
        return self.default_set, self.sets[self.default_set], True


class ScoringConfig(BaseModel):
    """Configurable marking scheme supporting positive, negative, multi-mark, and bonus rules."""

    correct_marks: float = 4.0
    negative_marks: float = Field(
        default=-1.0,
        le=0.0,
        description="Signed score adjustment for wrong answers (must be <= 0.0).",
    )
    unattempted_marks: float = 0.0
    multi_marked_marks: float = 0.0
    dropped_policy: Literal["award_all", "ignore"] = "award_all"
    bonus_marks: float = 4.0


class DIPParamsConfig(BaseModel):
    """Tunable Digital Image Processing parameters for preprocessing and mark classification."""

    denoise_method: Literal["gaussian", "median", "bilateral", "none"] = "gaussian"
    denoise_ksize: int = Field(default=3, ge=1, le=11)
    illumination_norm: bool = True
    illumination_kernel_factor: float = Field(default=2.8, ge=1.2, le=8.0)
    apply_clahe: bool = False
    clahe_clip_limit: float = Field(default=2.0, gt=0.1, le=10.0)
    adaptive_method: Literal["gaussian", "mean", "sauvola", "otsu_block"] = "gaussian"
    adaptive_block_size: int = Field(default=51, ge=7, le=151)
    adaptive_c: float = Field(default=18.0, ge=-20.0, le=40.0)
    inner_mask_shrink: float = Field(default=0.65, gt=0.3, le=0.98)
    annulus_inner_ratio: float = Field(default=1.15, ge=1.0, le=1.6)
    annulus_outer_ratio: float = Field(default=1.45, gt=1.1, le=2.2)
    weight_fill_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    weight_intensity_drop: float = Field(default=0.85, ge=0.0, le=1.0)
    t_low: float = Field(default=0.22, ge=0.01, le=0.9)
    t_mid: float = Field(default=0.29, ge=0.05, le=0.95)
    t_high: float = Field(default=0.35, ge=0.1, le=0.99)
    delta_margin: float = Field(default=0.10, ge=0.0, le=0.6)
    delta_faint: float = Field(default=0.20, ge=0.0, le=0.6)
    enable_hybrid_refinement: bool = True
    enable_lattice_recovery: bool = True
    enable_registration: bool = True
    refinement_max_shift_ratio: float = Field(default=0.25, ge=0.0, le=0.6)

    @model_validator(mode="after")
    def _validate_dip_params(self) -> "DIPParamsConfig":
        if self.denoise_ksize % 2 == 0:
            self.denoise_ksize += 1
        if self.adaptive_block_size % 2 == 0:
            self.adaptive_block_size += 1
        if not (self.t_low <= self.t_mid <= self.t_high):
            raise ValueError("Thresholds must satisfy t_low <= t_mid <= t_high")
        if self.annulus_outer_ratio <= self.annulus_inner_ratio:
            raise ValueError("annulus_outer_ratio must exceed annulus_inner_ratio")
        total_w = self.weight_fill_ratio + self.weight_intensity_drop
        if total_w <= 0:
            raise ValueError("weight_fill_ratio + weight_intensity_drop must be > 0")
        return self


class CodeMappingEntry(BaseModel):
    """Single row linking an embedded sheet code to a candidate's roll number."""

    sheet_code: str = Field(..., min_length=1)
    roll_no: str = Field(..., min_length=1)
    candidate_name: str = ""
    booklet_set: Optional[str] = None

    @model_validator(mode="after")
    def _normalize_fields(self) -> "CodeMappingEntry":
        self.sheet_code = self.sheet_code.strip()
        self.roll_no = self.roll_no.strip()
        self.candidate_name = self.candidate_name.strip()
        if self.booklet_set:
            self.booklet_set = self.booklet_set.strip().upper()
        return self


class CodeMappingTable(BaseModel):
    """Lookup table resolving embedded sheet codes to candidate roll numbers."""

    entries: dict[str, CodeMappingEntry] = Field(default_factory=dict)

    @classmethod
    def from_records(cls, records: list[CodeMappingEntry]) -> "CodeMappingTable":
        mapping: dict[str, CodeMappingEntry] = {}
        for rec in records:
            mapping[rec.sheet_code] = rec
        return cls(entries=mapping)

    @classmethod
    def from_csv(cls, path: str | Path) -> "CodeMappingTable":
        csv_path = Path(path)
        records: list[CodeMappingEntry] = []
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if not row.get("sheet_code") or not row.get("roll_no"):
                    continue
                records.append(
                    CodeMappingEntry(
                        sheet_code=row["sheet_code"],
                        roll_no=row["roll_no"],
                        candidate_name=row.get("candidate_name", "") or "",
                        booklet_set=(row.get("booklet_set") or None),
                    )
                )
        return cls.from_records(records)

    @classmethod
    def from_json(cls, path: str | Path) -> "CodeMappingTable":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, list):
            return cls.from_records([CodeMappingEntry(**item) for item in data])
        if isinstance(data, dict) and "entries" in data:
            return cls.model_validate(data)
        records = [
            CodeMappingEntry(sheet_code=k, **(v if isinstance(v, dict) else {"roll_no": str(v)}))
            for k, v in data.items()
        ]
        return cls.from_records(records)

    def to_csv(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["sheet_code", "roll_no", "candidate_name", "booklet_set"]
            )
            writer.writeheader()
            for entry in self.entries.values():
                writer.writerow(entry.model_dump())

    def resolve(self, sheet_code: str) -> Optional[CodeMappingEntry]:
        return self.entries.get(sheet_code.strip())


def load_json_config(path: str | Path, model_cls: type[BaseModel]) -> BaseModel:
    """Load and validate a JSON configuration file into the specified Pydantic model."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return model_cls.model_validate(raw)


def save_json_config(model: BaseModel, path: str | Path) -> None:
    """Serialize a Pydantic configuration model to formatted JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(model.model_dump_json(indent=2), encoding="utf-8")


def load_code_mapping(path: str | Path) -> CodeMappingTable:
    """Load a code-to-rollno mapping table from CSV or JSON."""
    src = Path(path)
    if src.suffix.lower() == ".json":
        return CodeMappingTable.from_json(src)
    return CodeMappingTable.from_csv(src)
