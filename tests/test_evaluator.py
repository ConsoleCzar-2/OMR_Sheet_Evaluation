"""Unit tests for multi-set grading, scoring policies, and review flags."""

from pathlib import Path

from omr_eval.bubble_classifier import RowDecision
from omr_eval.code_mapper import CodeDecodeResult
from omr_eval.config import AnswerKeyConfig, ScoringConfig, TemplateConfig, load_json_config
from omr_eval.evaluator import evaluate_responses

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_multiset_scoring_and_dropped_bonus_policies() -> None:
    tpl = load_json_config(CONFIGS_DIR / "default_template.json", TemplateConfig)
    key = load_json_config(CONFIGS_DIR / "default_answer_key.json", AnswerKeyConfig)
    key.dropped_questions = [20]
    key.bonus_questions = [19]

    scoring = ScoringConfig(
        correct_marks=4.0,
        negative_marks=-1.0,
        unattempted_marks=0.0,
        multi_marked_marks=-0.5,
        dropped_policy="award_all",
        bonus_marks=4.0,
    )

    code_res = CodeDecodeResult(
        enabled=True,
        decode_mode_used="bubble_grid",
        raw_code="C9999",
        roll_no=None,
        candidate_name="",
        booklet_set_from_mapping=None,
        status="UNMAPPED_CODE",
        review_required=True,
        flags=["UNMAPPED_CODE"],
    )

    # Evaluate against Set B: Q1=C (correct), Q2=D (wrong, true B->A), Q3=unattempted, Q4=multi_marked
    decisions: dict[int, RowDecision] = {
        1: RowDecision(index=1, status="ANSWERED", selected_options=["C"], low_contrast=False),
        2: RowDecision(index=2, status="ANSWERED", selected_options=["D"], low_contrast=False),
        3: RowDecision(index=3, status="UNATTEMPTED", selected_options=[], low_contrast=False),
        4: RowDecision(index=4, status="MULTI_MARKED", selected_options=["A", "B"], low_contrast=False),
    }

    ev = evaluate_responses(
        sheet_id="sheet_b",
        image_path="sheet_b.png",
        template=tpl,
        answer_key=key,
        scoring=scoring,
        code_result=code_res,
        question_decisions=decisions,
        detected_set="B",
        set_ambiguous=False,
    )

    assert ev.booklet_set == "B"
    # +4 (Q1) - 1 (Q2) + 0 (Q3) - 0.5 (Q4) + 0*14 (Q5..18) + 4 (Q19 bonus) + 4 (Q20 dropped) = 10.5
    assert ev.total_score == 10.5
    assert ev.correct_count == 1
    assert ev.wrong_count == 1
    assert ev.multi_marked_count == 1
    assert ev.review_required is True
    assert "UNMAPPED_CODE" in ev.flags
