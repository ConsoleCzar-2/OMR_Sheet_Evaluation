"""Unit tests for Phase 3 benchmark suite, synthetic perturbations, code triage benchmark, and CLI."""

from pathlib import Path

from omr_eval.benchmark import (
    _build_default_synth_template_with_target,
    perturb_gaussian_noise,
    perturb_perspective,
    perturb_rotation,
    perturb_shadow,
    render_synthetic_sheet,
    run_code_mapping_benchmark,
)
from omr_eval.cli import main as cli_main
from omr_eval.config import AnswerKeyConfig, DIPParamsConfig, ScoringConfig, load_json_config
from omr_eval.pipeline import evaluate_sheet

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


def test_synthetic_sheet_perturbations_and_dip_recovery() -> None:
    tpl = _build_default_synth_template_with_target()
    key = load_json_config(CONFIGS_DIR / "default_answer_key.json", AnswerKeyConfig)
    scoring = load_json_config(CONFIGS_DIR / "default_scoring.json", ScoringConfig)

    raw, gt, _ = render_synthetic_sheet(
        tpl,
        key,
        booklet_set="C",
        sheet_code="C1003",
        code_mode="qr",
        mark_alpha=0.72,
        multi_mark_questions=[5],
        unattempted_questions=[12],
        smudge_questions=[9],
    )
    degraded = perturb_gaussian_noise(
        perturb_rotation(perturb_perspective(perturb_shadow(raw, 0.55), 0.04), -10.0),
        sigma=8.0,
    )

    tpl_qr = tpl.model_copy(deep=True)
    tpl_qr.code_region.mode = "qr"
    out = evaluate_sheet(degraded, tpl_qr, key, scoring, dip_params=DIPParamsConfig(), include_stages=False)

    assert out.registration_method == "fiducials"
    assert out.evaluation.code_result.raw_code == "C1003"
    assert out.evaluation.booklet_set == "C"
    for q_num, exp in gt.items():
        assert sorted(out.question_decisions[q_num].selected_options) == sorted(exp)


def test_code_mapping_benchmark_flags_and_grading(tmp_path: Path) -> None:
    res = run_code_mapping_benchmark(out_synthetic_dir=tmp_path / "code_bench")
    assert res["total_sheets"] == 24
    assert res["valid_id_decode_accuracy"] == 1.0
    assert res["roll_lookup_and_triage_accuracy"] == 1.0
    assert res["review_flag_accuracy"] == 1.0
    assert res["preserved_answer_grading_accuracy"] == 1.0


def test_cli_benchmark_help_or_parser() -> None:
    # Ensure benchmark subcommand arguments parse cleanly via cli_main? Test fast help / inspect parser
    from omr_eval.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        ["benchmark", "--out", "docs/figures", "--summary-out", "outputs/benchmarks/s.json", "--skip-train"]
    )
    assert args.command == "benchmark"
    assert args.skip_train is True
    assert callable(cli_main)
