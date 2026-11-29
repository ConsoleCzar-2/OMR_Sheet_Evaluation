"""Unit tests for OMR configuration schemas and JSON/CSV loaders."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from omr_eval.config import (
    AnswerKeyConfig,
    CodeMappingTable,
    DIPParamsConfig,
    NormalizedBox,
    ScoringConfig,
    TemplateConfig,
    load_code_mapping,
    load_json_config,
    save_json_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


def test_load_default_configs() -> None:
    template = load_json_config(CONFIGS_DIR / "default_template.json", TemplateConfig)
    assert isinstance(template, TemplateConfig)
    assert template.total_questions == 20
    assert template.question_numbers() == list(range(1, 21))

    omrchecker_tpl = load_json_config(
        CONFIGS_DIR / "omrchecker_sample4_template.json", TemplateConfig
    )
    assert isinstance(omrchecker_tpl, TemplateConfig)
    assert omrchecker_tpl.total_questions == 11

    key = load_json_config(CONFIGS_DIR / "default_answer_key.json", AnswerKeyConfig)
    assert isinstance(key, AnswerKeyConfig)
    assert set(key.sets.keys()) == {"A", "B", "C", "D"}
    resolved_set, set_map, used_fallback = key.get_set_key("b")
    assert resolved_set == "B"
    assert not used_fallback
    assert set_map[1] == "C"

    scoring = load_json_config(CONFIGS_DIR / "default_scoring.json", ScoringConfig)
    assert isinstance(scoring, ScoringConfig)
    assert scoring.correct_marks == 4.0
    assert scoring.negative_marks == -1.0

    dip_params = load_json_config(CONFIGS_DIR / "default_dip_params.json", DIPParamsConfig)
    assert isinstance(dip_params, DIPParamsConfig)
    assert dip_params.t_low < dip_params.t_mid < dip_params.t_high


def test_code_mapping_table_lookup(tmp_path: Path) -> None:
    table = load_code_mapping(CONFIGS_DIR / "sample_code_to_rollno.csv")
    assert isinstance(table, CodeMappingTable)
    entry = table.resolve("C1001")
    assert entry is not None
    assert entry.roll_no == "2023CSB001"
    assert entry.booklet_set == "A"
    assert table.resolve("C9999") is None

    roundtrip_csv = tmp_path / "mapping.csv"
    table.to_csv(roundtrip_csv)
    reloaded = load_code_mapping(roundtrip_csv)
    assert reloaded.resolve("C1004") is not None
    assert reloaded.resolve("C1004").roll_no == "2023CSB004"


def test_normalized_box_and_template_validation() -> None:
    with pytest.raises(ValidationError):
        NormalizedBox(x=0.8, y=0.1, w=0.3, h=0.2)

    box = NormalizedBox(x=0.1, y=0.2, w=0.5, h=0.4)
    assert box.to_pixels(1000, 2000) == (100, 400, 600, 1200)

    raw_tpl = load_json_config(CONFIGS_DIR / "default_template.json", TemplateConfig)
    bad_data = raw_tpl.model_dump()
    bad_data["question_blocks"][1]["start_question"] = 5
    with pytest.raises(ValidationError):
        TemplateConfig.model_validate(bad_data)


def test_answer_key_fallback_and_scoring_validation(tmp_path: Path) -> None:
    key = load_json_config(CONFIGS_DIR / "default_answer_key.json", AnswerKeyConfig)
    resolved_set, _, used_fallback = key.get_set_key("Z")
    assert resolved_set == "A"
    assert used_fallback

    with pytest.raises(ValidationError):
        ScoringConfig(correct_marks=4.0, negative_marks=1.0)

    out_json = tmp_path / "key.json"
    save_json_config(key, out_json)
    reloaded = load_json_config(out_json, AnswerKeyConfig)
    assert reloaded == key
