"""Integration tests for FastAPI backend endpoints via TestClient."""

from pathlib import Path
import json

import cv2
from fastapi.testclient import TestClient

from app.main import app as alias_app
from backend.main import app
from omr_eval.benchmark import render_synthetic_sheet
from omr_eval.config import AnswerKeyConfig, TemplateConfig, load_json_config

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
client = TestClient(app)


def test_health_and_app_alias() -> None:
    assert alias_app is app
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "tiny_cnn_binary" in body["models_available"]


def test_presets_validation_and_mapping_csv() -> None:
    presets_resp = client.get("/api/configs/presets")
    assert presets_resp.status_code == 200
    presets = presets_resp.json()["presets"]
    ids = {p["id"] for p in presets}
    assert {"default", "kaggle_20q", "omrchecker_sample4"}.issubset(ids)

    default_preset = next(p for p in presets if p["id"] == "default")
    val_ok = client.post(
        "/api/configs/validate",
        json={
            "template": default_preset["template"],
            "answer_key": default_preset["answer_key"],
            "scoring": default_preset["scoring"],
            "dip_params": default_preset["dip_params"],
            "mapping_entries": default_preset["mapping_entries"],
        },
    )
    assert val_ok.status_code == 200
    assert val_ok.json()["valid"] is True

    bad_scoring = {**default_preset["scoring"], "negative_marks": 2.0}
    val_bad = client.post("/api/configs/validate", json={"scoring": bad_scoring})
    assert val_bad.status_code == 200
    assert val_bad.json()["valid"] is False
    assert val_bad.json()["errors"][0]["section"] == "scoring"

    csv_resp = client.post(
        "/api/configs/parse-mapping-csv",
        json={"csv_text": "sheet_code,roll_no,candidate_name,booklet_set\nC1099,2023CSB099,Test,A\n"},
    )
    assert csv_resp.status_code == 200
    assert csv_resp.json()["count"] == 1
    assert csv_resp.json()["entries"][0]["roll_no"] == "2023CSB099"


def test_samples_and_single_evaluate_upload_and_cnn() -> None:
    samples_resp = client.get("/api/samples")
    assert samples_resp.status_code == 200
    sample_ids = {s["id"] for s in samples_resp.json()["samples"]}
    assert "synthetic_qr_C1003" in sample_ids

    tpl = load_json_config(CONFIGS_DIR / "default_template.json", TemplateConfig)
    tpl.fiducials.target_box = type(tpl.code_region.box)(x=0.03, y=0.03, w=0.94, h=0.94)
    key = load_json_config(CONFIGS_DIR / "default_answer_key.json", AnswerKeyConfig)
    raw, _, _ = render_synthetic_sheet(
        tpl, key, booklet_set="B", sheet_code="C1002", code_mode="bubble_grid"
    )
    ok, buf = cv2.imencode(".png", raw)
    assert ok

    eval_resp = client.post(
        "/api/evaluate",
        files={"file": ("test_c1002.png", buf.tobytes(), "image/png")},
        data={
            "template_json": tpl.model_dump_json(),
            "classifier_mode": "dip",
            "include_stages": "true",
        },
    )
    assert eval_resp.status_code == 200
    payload = eval_resp.json()
    ev = payload["evaluation"]
    assert ev["embedded_code"] == "C1002"
    assert ev["roll_no"] == "2023CSB002"
    assert ev["booklet_set"] == "B"
    assert ev["total_score"] == 80.0
    assert set(payload["stages"].keys()) == {
        "original",
        "normalized",
        "aligned",
        "grid_overlay",
        "binary_mask",
        "annotated",
    }

    # Verify TinyOMRCNN inference endpoint using synthetic sample preset
    if (REPO_ROOT / "models" / "tiny_cnn_binary.pt").exists():
        cnn_resp = client.post(
            "/api/evaluate",
            data={
                "sample_id": "synthetic_bubble_C1002",
                "template_json": tpl.model_dump_json(),
                "classifier_mode": "tiny_cnn",
                "include_stages": "false",
            },
        )
        assert cnn_resp.status_code == 200
        assert cnn_resp.json()["evaluation"]["classifier_mode"] == "tiny_cnn"


def test_batch_evaluate_and_export_and_benchmarks() -> None:
    batch_resp = client.post(
        "/api/evaluate-batch",
        data={"sample_batch_id": "synthetic_triage_demo", "classifier_mode": "dip"},
    )
    assert batch_resp.status_code == 200
    b_data = batch_resp.json()
    assert b_data["summary"]["total_sheets"] == 6
    assert b_data["summary"]["flagged_count"] == 3
    assert len(b_data["review_queue"]) == 3
    assert len(b_data["item_analysis"]) == 20

    csv_url = b_data["summary"]["artifacts"]["results_csv"]
    dl_resp = client.get(csv_url)
    assert dl_resp.status_code == 200
    assert "C1001" in dl_resp.text

    bench_resp = client.get("/api/benchmarks/summary")
    assert bench_resp.status_code == 200
    assert "figures" in bench_resp.json()
