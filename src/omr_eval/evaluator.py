"""Answer key evaluation, multi-set resolution, and configurable scoring engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from omr_eval.bubble_classifier import RowDecision
from omr_eval.code_mapper import CodeDecodeResult
from omr_eval.config import AnswerKeyConfig, ScoringConfig, TemplateConfig


@dataclass
class QuestionEvaluation:
    """Graded outcome for a single question."""

    question_number: int
    selected: list[str]
    correct_answer: Optional[str]
    outcome: Literal[
        "CORRECT", "WRONG", "UNATTEMPTED", "MULTI_MARKED", "DROPPED_AWARDED", "DROPPED_IGNORED", "BONUS"
    ]
    marks_awarded: float
    low_contrast: bool = False


@dataclass
class SheetEvaluation:
    """Complete evaluation summary for one OMR sheet."""

    sheet_id: str
    image_path: str
    booklet_set: str
    set_source: str
    code_result: CodeDecodeResult
    total_score: float
    max_possible_score: float
    percentage: float
    correct_count: int
    wrong_count: int
    unattempted_count: int
    multi_marked_count: int
    low_contrast_count: int
    question_results: dict[int, QuestionEvaluation] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    review_required: bool = False


def resolve_booklet_set(
    template: TemplateConfig,
    answer_key: AnswerKeyConfig,
    code_result: CodeDecodeResult,
    detected_set: str,
    set_ambiguous: bool,
) -> tuple[str, str, list[str]]:
    """Determine active question paper set (A/B/C/D) and any fallback flags."""
    flags: list[str] = []
    source = template.set_region.source

    if not template.set_region.enabled or source == "default":
        resolved, _, _ = answer_key.get_set_key(answer_key.default_set)
        return resolved, "default", flags

    if source == "code_mapping":
        if code_result.booklet_set_from_mapping:
            resolved, _, fallback = answer_key.get_set_key(code_result.booklet_set_from_mapping)
            if fallback:
                flags.append("AMBIGUOUS_SET")
            return resolved, "code_mapping", flags
        flags.append("AMBIGUOUS_SET")
        resolved, _, _ = answer_key.get_set_key(answer_key.default_set)
        return resolved, "default_fallback", flags

    # source == "bubble"
    if set_ambiguous:
        flags.append("AMBIGUOUS_SET")
        if code_result.booklet_set_from_mapping:
            resolved, _, _ = answer_key.get_set_key(code_result.booklet_set_from_mapping)
            return resolved, "code_mapping_fallback", flags
        resolved, _, _ = answer_key.get_set_key(answer_key.default_set)
        return resolved, "default_fallback", flags

    resolved, _, fallback = answer_key.get_set_key(detected_set)
    if fallback:
        flags.append("AMBIGUOUS_SET")
    return resolved, "bubble", flags


def evaluate_responses(
    sheet_id: str,
    image_path: str,
    template: TemplateConfig,
    answer_key: AnswerKeyConfig,
    scoring: ScoringConfig,
    code_result: CodeDecodeResult,
    question_decisions: dict[int, RowDecision],
    detected_set: str,
    set_ambiguous: bool,
    extra_flags: Optional[list[str]] = None,
) -> SheetEvaluation:
    """Grade all decoded responses against the resolved set's answer key and scoring policy."""
    resolved_set, set_source, set_flags = resolve_booklet_set(
        template, answer_key, code_result, detected_set, set_ambiguous
    )
    _, key_map, _ = answer_key.get_set_key(resolved_set)

    dropped_set = set(answer_key.dropped_questions)
    bonus_set = set(answer_key.bonus_questions)

    question_results: dict[int, QuestionEvaluation] = {}
    total_score = 0.0
    max_possible = 0.0
    correct_count = 0
    wrong_count = 0
    unattempted_count = 0
    multi_marked_count = 0
    low_contrast_count = 0

    for q_num in template.question_numbers():
        dec = question_decisions.get(q_num)
        selected = dec.selected_options if dec else []
        status = dec.status if dec else "UNATTEMPTED"
        low_contrast = dec.low_contrast if dec else False
        if low_contrast:
            low_contrast_count += 1

        true_ans = key_map.get(q_num)

        if q_num in dropped_set:
            if scoring.dropped_policy == "award_all":
                marks = scoring.correct_marks
                max_possible += scoring.correct_marks
                outcome = "DROPPED_AWARDED"
            else:
                marks = 0.0
                outcome = "DROPPED_IGNORED"
            total_score += marks
            question_results[q_num] = QuestionEvaluation(
                q_num, selected, true_ans, outcome, marks, low_contrast
            )
            continue

        if q_num in bonus_set:
            marks = scoring.bonus_marks
            max_possible += scoring.bonus_marks
            total_score += marks
            question_results[q_num] = QuestionEvaluation(
                q_num, selected, true_ans, "BONUS", marks, low_contrast
            )
            continue

        max_possible += scoring.correct_marks

        if status == "MULTI_MARKED":
            multi_marked_count += 1
            marks = scoring.multi_marked_marks
            outcome = "MULTI_MARKED"
        elif status == "UNATTEMPTED" or not selected:
            unattempted_count += 1
            marks = scoring.unattempted_marks
            outcome = "UNATTEMPTED"
        elif true_ans is not None and selected[0] == true_ans:
            correct_count += 1
            marks = scoring.correct_marks
            outcome = "CORRECT"
        else:
            wrong_count += 1
            marks = scoring.negative_marks
            outcome = "WRONG"

        total_score += marks
        question_results[q_num] = QuestionEvaluation(
            q_num, selected, true_ans, outcome, marks, low_contrast
        )

    all_flags: list[str] = []
    for f in (extra_flags or []) + code_result.flags + set_flags:
        if f not in all_flags:
            all_flags.append(f)

    if low_contrast_count > 0 and "LOW_CONTRAST_MARKS" not in all_flags:
        all_flags.append("LOW_CONTRAST_MARKS")

    critical_review_flags = {
        "UNMAPPED_CODE",
        "UNREADABLE_CODE",
        "AMBIGUOUS_ID",
        "AMBIGUOUS_SET",
        "ALIGNMENT_LOW_CONFIDENCE",
    }
    review_required = code_result.review_required or any(f in critical_review_flags for f in all_flags)

    percentage = (total_score / max_possible * 100.0) if max_possible > 0 else 0.0

    return SheetEvaluation(
        sheet_id=sheet_id,
        image_path=image_path,
        booklet_set=resolved_set,
        set_source=set_source,
        code_result=code_result,
        total_score=round(total_score, 4),
        max_possible_score=round(max_possible, 4),
        percentage=round(percentage, 2),
        correct_count=correct_count,
        wrong_count=wrong_count,
        unattempted_count=unattempted_count,
        multi_marked_count=multi_marked_count,
        low_contrast_count=low_contrast_count,
        question_results=question_results,
        flags=all_flags,
        review_required=review_required,
    )
