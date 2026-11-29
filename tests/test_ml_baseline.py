"""Unit tests for Phase 3 ML (RBF-SVM) and PyTorch CNN bubble classifiers."""

from pathlib import Path

import numpy as np
import pytest

from omr_eval.ml_baseline import (
    BINARY_CLASSES_2,
    KAGGLE_CLASSES_4,
    CNNBubbleClassifier,
    SVMBubbleClassifier,
    extract_svm_feature_matrix,
    load_kaggle_bubble_splits,
    preprocess_bubble_patch,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_BUBBLE_DIR = REPO_ROOT / "data" / "raw" / "kaggle" / "bubble_dataset"


def _make_synthetic_patches(n_per_class: int = 16) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    patches = []
    labels = []
    for _ in range(n_per_class):
        # Class 0: unmarked white circle outline
        p0 = np.full((28, 28), 242, dtype=np.uint8)
        p0[6:22, 6:22] = 235
        p0[6:8, 8:20] = 60
        p0[20:22, 8:20] = 60
        noise0 = rng.integers(-6, 7, size=(28, 28))
        patches.append(np.clip(p0.astype(np.int32) + noise0, 0, 255).astype(np.uint8))
        labels.append(0)

        # Class 1: dark shaded bubble interior
        p1 = np.full((28, 28), 240, dtype=np.uint8)
        p1[7:21, 7:21] = 35
        noise1 = rng.integers(-8, 9, size=(28, 28))
        patches.append(np.clip(p1.astype(np.int32) + noise1, 0, 255).astype(np.uint8))
        labels.append(1)
    return np.stack(patches, axis=0), np.array(labels, dtype=np.int64)


def test_preprocess_patch_and_svm_features() -> None:
    raw = np.full((224, 224, 3), 255, dtype=np.uint8)
    raw[40:184, 40:184] = 180
    patch = preprocess_bubble_patch(raw, target_size=28)
    assert patch.shape == (28, 28)
    assert patch.dtype == np.uint8

    feats = extract_svm_feature_matrix(patch[None, ...])
    assert feats.shape == (1, 784 + 5 + 288)
    assert np.all(np.isfinite(feats))


def test_svm_and_cnn_fit_save_load_smoke(tmp_path: Path) -> None:
    x_tr, y_tr = _make_synthetic_patches(n_per_class=14)
    x_va, y_va = _make_synthetic_patches(n_per_class=6)

    svm = SVMBubbleClassifier(BINARY_CLASSES_2, pca_dims=8)
    info = svm.fit(x_tr, y_tr, x_va, y_va)
    assert "selected_C" in info
    preds, probs, ms = svm.predict_patches(x_va)
    assert preds.shape == (12,)
    assert probs.shape == (12, 2)
    assert ms >= 0.0
    assert (preds == y_va).mean() >= 0.9

    svm_path = svm.save(tmp_path / "svm.joblib")
    svm_loaded = SVMBubbleClassifier.load(svm_path)
    preds2, _, _ = svm_loaded.predict_patches(x_va)
    assert np.array_equal(preds, preds2)

    cnn = CNNBubbleClassifier(BINARY_CLASSES_2)
    cnn_info = cnn.fit(x_tr, y_tr, x_va, y_va, epochs=4, batch_size=8)
    assert cnn_info["param_count"] > 1000
    c_preds, c_probs, c_ms = cnn.predict_patches(x_va)
    assert c_preds.shape == (12,)
    assert c_probs.shape == (12, 2)
    assert c_ms >= 0.0

    cnn_path = cnn.save(tmp_path / "cnn.pt")
    cnn_loaded = CNNBubbleClassifier.load(cnn_path)
    c_preds2, _, _ = cnn_loaded.predict_patches(x_va)
    assert np.array_equal(c_preds, c_preds2)


def test_kaggle_bubble_dataset_loader_if_present() -> None:
    if not KAGGLE_BUBBLE_DIR.exists():
        pytest.skip("Kaggle bubble_dataset not downloaded locally.")
    splits, stats = load_kaggle_bubble_splits(KAGGLE_BUBBLE_DIR)
    assert set(splits.keys()) == {"train", "valid", "test"}
    assert len(splits["train"]) == 489
    assert len(splits["valid"]) == 128
    assert len(splits["test"]) == 39
    assert stats["multilabel_resolved_count"] == 4
    for rec in splits["test"]:
        assert rec.label_4 in KAGGLE_CLASSES_4
