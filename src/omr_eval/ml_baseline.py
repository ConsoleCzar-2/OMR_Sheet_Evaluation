"""Lightweight ML (RBF-SVM) and PyTorch CNN bubble classifiers for comparison against Classical DIP."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Union

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset

from omr_eval.bubble_classifier import (
    BubbleScore,
    RowDecision,
    _discover_contour_lattice,
    _refine_centers_hybrid,
    binarize_roi,
    classify_row,
    score_bubble,
)
from omr_eval.config import DIPParamsConfig, QuestionBlockSpec, TemplateConfig
from omr_eval.preprocessing import preprocess_image
from omr_eval.registration import register_sheet

KAGGLE_CLASSES_4: tuple[str, ...] = ("default", "filled", "crossed", "invalid")
BINARY_CLASSES_2: tuple[str, ...] = ("unmarked", "marked")
_MULTILABEL_PRIORITY: tuple[str, ...] = ("invalid", "crossed", "filled", "default")


@dataclass
class PatchRecord:
    """Metadata and resolved ground-truth labels for a single Kaggle bubble patch."""

    image_path: str
    split: Literal["train", "valid", "test"]
    label_4: str
    idx_4: int
    label_bin: Optional[str] = None
    idx_bin: Optional[int] = None


@dataclass
class ClassificationMetrics:
    """Structured classification performance and runtime summary."""

    model_name: str
    task: str
    dataset_name: str
    num_samples: int
    class_names: list[str]
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    positive_f1: Optional[float]
    confusion_matrix: list[list[int]]
    latency_ms_per_patch: float
    latency_ms_per_80_bubbles: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_kaggle_bubble_splits(
    dataset_root: Union[str, Path] = "data/raw/kaggle/bubble_dataset",
) -> tuple[dict[str, list[PatchRecord]], dict[str, Any]]:
    """Load train/valid/test splits from `zalcode/bubble-answer-dataset` with clean deterministic labels."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Kaggle bubble dataset not found at: {root}")

    records_by_split: dict[str, list[PatchRecord]] = {}
    stats: dict[str, Any] = {
        "root": str(root.resolve()),
        "splits": {},
        "multilabel_resolved_count": 0,
    }
    class_to_idx = {name: i for i, name in enumerate(KAGGLE_CLASSES_4)}

    for split in ("train", "valid", "test"):
        split_dir = root / split
        csv_path = split_dir / "_classes.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing _classes.csv in {split_dir}")

        df = pd.read_csv(csv_path)
        df.columns = [str(c).strip() for c in df.columns]
        recs: list[PatchRecord] = []
        counts_4 = {c: 0 for c in KAGGLE_CLASSES_4}
        counts_2 = {c: 0 for c in BINARY_CLASSES_2}

        for _, row in df.iterrows():
            fname = str(row["filename"]).strip()
            img_path = split_dir / fname
            if not img_path.exists():
                continue

            active = [c for c in KAGGLE_CLASSES_4 if int(row.get(c, 0)) == 1]
            if not active:
                continue
            if len(active) > 1:
                stats["multilabel_resolved_count"] += 1
                chosen = next(c for c in _MULTILABEL_PRIORITY if c in active)
            else:
                chosen = active[0]

            if chosen == "default":
                label_bin, idx_bin = "unmarked", 0
                counts_2["unmarked"] += 1
            elif chosen == "filled":
                label_bin, idx_bin = "marked", 1
                counts_2["marked"] += 1
            else:
                label_bin, idx_bin = None, None

            counts_4[chosen] += 1
            recs.append(
                PatchRecord(
                    image_path=str(img_path),
                    split=split,  # type: ignore[arg-type]
                    label_4=chosen,
                    idx_4=class_to_idx[chosen],
                    label_bin=label_bin,
                    idx_bin=idx_bin,
                )
            )

        records_by_split[split] = recs
        stats["splits"][split] = {
            "total": len(recs),
            "counts_4class": counts_4,
            "counts_binary_default_vs_filled": counts_2,
        }

    return records_by_split, stats


def preprocess_bubble_patch(
    img_bgr_or_gray: np.ndarray,
    target_size: int = 28,
    denoise: bool = True,
    trim_white_border: bool = True,
) -> np.ndarray:
    """Standardize any bubble crop into a clean `(target_size, target_size)` uint8 grayscale patch."""
    if img_bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr_or_gray.copy()

    if denoise and min(gray.shape[:2]) >= 16:
        gray = cv2.medianBlur(gray, 3)

    h, w = gray.shape[:2]
    if trim_white_border and min(h, w) >= 64:
        # Roboflow Resize(Fit white edges) adds pure-white padding around the raw crop; trim gently if uniform
        border_vals = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        if float(np.median(border_vals)) >= 242.0:
            non_white = np.where(gray < 238)
            if len(non_white[0]) > 20:
                y0, y1 = int(non_white[0].min()), int(non_white[0].max())
                x0, x1 = int(non_white[1].min()), int(non_white[1].max())
                if (y1 - y0) >= h * 0.35 and (x1 - x0) >= w * 0.35:
                    pad_y = max(2, int(0.05 * (y1 - y0)))
                    pad_x = max(2, int(0.05 * (x1 - x0)))
                    gray = gray[
                        max(0, y0 - pad_y) : min(h, y1 + pad_y + 1),
                        max(0, x0 - pad_x) : min(w, x1 + pad_x + 1),
                    ]

    interp = cv2.INTER_AREA if max(gray.shape[:2]) > target_size else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (target_size, target_size), interpolation=interp)

    # Local contrast normalization preserves mark relative darkness across differing paper brightness
    p95 = float(np.percentile(resized, 95))
    if p95 > 40.0:
        norm = np.clip((resized.astype(np.float32) / p95) * 245.0, 0, 255).astype(np.uint8)
        return norm
    return resized


def load_patch_arrays(
    records: Sequence[PatchRecord],
    binary_only: bool = False,
    target_size: int = 28,
) -> tuple[np.ndarray, np.ndarray, list[PatchRecord]]:
    """Load and standardize image arrays and integer labels for a split."""
    patches: list[np.ndarray] = []
    labels: list[int] = []
    kept: list[PatchRecord] = []

    for rec in records:
        if binary_only and rec.idx_bin is None:
            continue
        img = cv2.imread(rec.image_path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        patches.append(preprocess_bubble_patch(img, target_size=target_size))
        labels.append(rec.idx_bin if binary_only and rec.idx_bin is not None else rec.idx_4)
        kept.append(rec)

    if not patches:
        return np.empty((0, target_size, target_size), dtype=np.uint8), np.empty((0,), dtype=np.int64), []
    return np.stack(patches, axis=0), np.array(labels, dtype=np.int64), kept


def extract_svm_features(patch_28: np.ndarray) -> np.ndarray:
    """Compute standardized ink density + radial concentric stats + HOG descriptors for one 28x28 patch."""
    ink = 1.0 - (patch_28.astype(np.float32) / 255.0)
    h, w = ink.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    inner_core = ink[dist <= 5.5]
    mid_ring = ink[(dist > 5.5) & (dist <= 9.5)]
    outer_bg = ink[dist > 9.5]

    inner_mean = float(np.mean(inner_core)) if inner_core.size else 0.0
    inner_p25 = float(np.percentile(inner_core, 25)) if inner_core.size else 0.0
    mid_mean = float(np.mean(mid_ring)) if mid_ring.size else 0.0
    outer_mean = float(np.mean(outer_bg)) if outer_bg.size else 0.0
    radial_contrast = inner_mean - outer_mean

    hog_vec = hog(
        patch_28,
        orientations=8,
        pixels_per_cell=(7, 7),
        cells_per_block=(2, 2),
        feature_vector=True,
    ).astype(np.float32)

    radial_stats = np.array(
        [inner_mean, inner_p25, mid_mean, outer_mean, radial_contrast], dtype=np.float32
    )
    return np.concatenate([ink.reshape(-1), radial_stats, hog_vec], axis=0)


def extract_svm_feature_matrix(patches: np.ndarray) -> np.ndarray:
    """Vectorized batch wrapper over `extract_svm_features`."""
    if len(patches) == 0:
        return np.empty((0, 784 + 5 + 288), dtype=np.float32)
    return np.stack([extract_svm_features(p) for p in patches], axis=0)


def score_patch_dip(
    raw_img_bgr: np.ndarray, dip_params: Optional[DIPParamsConfig] = None
) -> BubbleScore:
    """Run Classical DIP bubble localization + ring-eroded scoring on an isolated bubble crop."""
    params = dip_params or DIPParamsConfig()
    gray = (
        cv2.cvtColor(raw_img_bgr, cv2.COLOR_BGR2GRAY)
        if raw_img_bgr.ndim == 3
        else raw_img_bgr.copy()
    )
    if min(gray.shape[:2]) >= 24:
        gray = cv2.medianBlur(gray, 3)

    h, w = gray.shape[:2]
    # Illumination normalization using coarse closing background
    scale = 0.25 if max(h, w) >= 160 else 0.5
    small = cv2.resize(
        gray,
        (max(12, int(w * scale)), max(12, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    k = max(9, int(round(min(small.shape[:2]) * 0.45)) | 1)
    bg_small = cv2.morphologyEx(
        small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    norm_gray = np.clip((gray.astype(np.float32) / np.maximum(bg, 1.0)) * 255.0, 0, 255).astype(
        np.uint8
    )

    # Locate the central bubble circle contour inside the crop
    _, otsu = cv2.threshold(norm_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(otsu, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best_cx, best_cy, best_r = w / 2.0, h / 2.0, min(h, w) * 0.27
    best_score = -1.0
    min_a = (min(h, w) * 0.14) ** 2 * np.pi
    max_a = (min(h, w) * 0.44) ** 2 * np.pi

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if not (min_a <= area <= max_a):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh == 0 or not (0.65 <= bw / float(bh) <= 1.45):
            continue
        m = cv2.moments(cnt)
        if m["m00"] <= 1e-5:
            continue
        ccx, ccy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        center_dist = float(np.hypot(ccx - w / 2.0, ccy - h / 2.0))
        if center_dist > min(h, w) * 0.30:
            continue
        score = area - center_dist * 40.0
        if score > best_score:
            best_score = score
            best_cx, best_cy = ccx, ccy
            best_r = float(np.clip(0.25 * (bw + bh), min(h, w) * 0.18, min(h, w) * 0.36))

    roi_bin = binarize_roi(norm_gray, params, radius_px=best_r)
    if best_r >= 8.0:
        roi_bin = cv2.morphologyEx(
            roi_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
    return score_bubble(norm_gray, roi_bin, best_cx, best_cy, best_r, "patch", params)


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    model_name: str,
    task: str,
    dataset_name: str,
    total_infer_ms: float,
    extra: Optional[dict[str, Any]] = None,
) -> ClassificationMetrics:
    n = int(len(y_true))
    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred)) if n > 0 else 0.0
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    pos_f1: Optional[float] = None
    if len(class_names) == 2:
        _, _, per_cls_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
        pos_f1 = float(per_cls_f1[1])
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    ms_per_patch = total_infer_ms / max(n, 1)
    return ClassificationMetrics(
        model_name=model_name,
        task=task,
        dataset_name=dataset_name,
        num_samples=n,
        class_names=list(class_names),
        accuracy=round(acc, 4),
        macro_precision=round(float(prec), 4),
        macro_recall=round(float(rec), 4),
        macro_f1=round(float(f1), 4),
        positive_f1=round(pos_f1, 4) if pos_f1 is not None else None,
        confusion_matrix=cm,
        latency_ms_per_patch=round(ms_per_patch, 4),
        latency_ms_per_80_bubbles=round(ms_per_patch * 80.0, 2),
        extra=extra or {},
    )


def evaluate_dip_on_kaggle_binary_patches(
    records: Sequence[PatchRecord],
    dip_params: Optional[DIPParamsConfig] = None,
    dataset_name: str = "kaggle_bubble_test (default vs filled)",
) -> ClassificationMetrics:
    """Evaluate Classical DIP patch scorer on Kaggle binary (`default` vs `filled`) split."""
    params = dip_params or DIPParamsConfig()
    bin_records = [r for r in records if r.idx_bin is not None]
    imgs = [cv2.imread(r.image_path, cv2.IMREAD_COLOR) for r in bin_records]
    valid_pairs = [(r, img) for r, img in zip(bin_records, imgs) if img is not None]
    y_true = np.array([r.idx_bin for r, _ in valid_pairs], dtype=np.int64)

    t0 = time.perf_counter()
    preds: list[int] = []
    scores_list: list[float] = []
    for _, img in valid_pairs:
        bs = score_patch_dip(img, params)
        scores_list.append(bs.mark_score)
        preds.append(1 if bs.mark_score >= params.t_mid else 0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return _compute_metrics(
        y_true=y_true,
        y_pred=np.array(preds, dtype=np.int64),
        class_names=BINARY_CLASSES_2,
        model_name="Classical DIP",
        task="binary_patch",
        dataset_name=dataset_name,
        total_infer_ms=elapsed_ms,
        extra={
            "threshold_t_mid": params.t_mid,
            "mean_score_unmarked": round(
                float(np.mean([s for s, y in zip(scores_list, y_true) if y == 0] or [0.0])), 4
            ),
            "mean_score_marked": round(
                float(np.mean([s for s, y in zip(scores_list, y_true) if y == 1] or [0.0])), 4
            ),
        },
    )


class SVMBubbleClassifier:
    """Scaled PCA + RBF-SVM bubble classifier over 28x28 ink, radial, and HOG features."""

    def __init__(self, class_names: Sequence[str], c_value: float = 3.0, pca_dims: int = 48):
        self.class_names = list(class_names)
        self.c_value = c_value
        self.pca_dims = pca_dims
        self.pipeline: Optional[Pipeline] = None

    def fit(
        self,
        train_patches: np.ndarray,
        train_labels: np.ndarray,
        valid_patches: Optional[np.ndarray] = None,
        valid_labels: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """Extract features, tune regularization `C` on validation split if provided, and fit SVM."""
        x_tr = extract_svm_feature_matrix(train_patches)
        n_comp = min(self.pca_dims, x_tr.shape[0] - 1, x_tr.shape[1])

        best_c = self.c_value
        best_val_f1 = -1.0
        val_records: dict[str, float] = {}

        c_candidates = (1.0, 3.0, 10.0) if valid_patches is not None and len(valid_patches) > 0 else (self.c_value,)
        x_val = extract_svm_feature_matrix(valid_patches) if valid_patches is not None else None

        best_pipe: Optional[Pipeline] = None
        for c_val in c_candidates:
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("pca", PCA(n_components=max(4, n_comp), random_state=42)),
                    (
                        "svc",
                        SVC(
                            kernel="rbf",
                            C=c_val,
                            gamma="scale",
                            probability=True,
                            class_weight="balanced",
                            random_state=42,
                        ),
                    ),
                ]
            )
            pipe.fit(x_tr, train_labels)
            if x_val is not None and valid_labels is not None:
                pred_val = pipe.predict(x_val)
                _, _, f1, _ = precision_recall_fscore_support(
                    valid_labels, pred_val, average="macro", zero_division=0
                )
                val_records[f"C={c_val}"] = round(float(f1), 4)
                if f1 > best_val_f1:
                    best_val_f1 = float(f1)
                    best_c = c_val
                    best_pipe = pipe
            else:
                best_pipe = pipe

        self.c_value = best_c
        self.pipeline = best_pipe
        return {"selected_C": best_c, "valid_macro_f1_grid": val_records}

    def predict_patches(self, patches: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Predict class indices, class probabilities `(N, K)`, and inference time in ms."""
        if self.pipeline is None:
            raise RuntimeError("SVMBubbleClassifier is not fitted or loaded.")
        if len(patches) == 0:
            return np.empty((0,), dtype=np.int64), np.empty((0, len(self.class_names)), dtype=np.float32), 0.0
        t0 = time.perf_counter()
        feats = extract_svm_feature_matrix(patches)
        probs = self.pipeline.predict_proba(feats).astype(np.float32)
        preds = np.argmax(probs, axis=1).astype(np.int64)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return preds, probs, elapsed_ms

    def save(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "class_names": self.class_names,
                "c_value": self.c_value,
                "pca_dims": self.pca_dims,
                "pipeline": self.pipeline,
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SVMBubbleClassifier":
        payload = joblib.load(path)
        obj = cls(
            class_names=payload["class_names"],
            c_value=payload["c_value"],
            pca_dims=payload["pca_dims"],
        )
        obj.pipeline = payload["pipeline"]
        return obj


class TinyOMRCNN(nn.Module):
    """Lightweight 3-block CPU-friendly CNN operating on standardized `(1, 28, 28)` bubble patches."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(48 * 2 * 2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _augment_patch_28(patch: np.ndarray) -> np.ndarray:
    """Apply geometric shift, wider scale/rotation, stroke-width jitter, and contrast jitter."""
    h, w = patch.shape
    angle = random.uniform(-12.0, 12.0)
    scale = random.uniform(0.78, 1.22)
    tx = random.uniform(-2.0, 2.0)
    ty = random.uniform(-2.0, 2.0)

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    warped = cv2.warpAffine(
        patch, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )

    if random.random() < 0.25:
        k2 = np.ones((2, 2), dtype=np.uint8)
        warped = cv2.erode(warped, k2, iterations=1) if random.random() < 0.5 else cv2.dilate(warped, k2, iterations=1)

    alpha = random.uniform(0.82, 1.18)
    beta = random.uniform(-16.0, 16.0)
    jittered = np.clip(warped.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return jittered


class _PatchTorchDataset(Dataset):
    def __init__(self, patches: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.patches = patches
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        patch = self.patches[idx]
        if self.augment:
            patch = _augment_patch_28(patch)
        # Ink representation centered to [-1, 1]
        arr = (1.0 - patch.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = torch.from_numpy(arr[None, :, :]).float()
        return tensor, torch.tensor(int(self.labels[idx]), dtype=torch.long)


class CNNBubbleClassifier:
    """Wrapper handling training, checkpointing, and CPU/GPU inference for `TinyOMRCNN`."""

    def __init__(self, class_names: Sequence[str]):
        self.class_names = list(class_names)
        self.model = TinyOMRCNN(num_classes=len(self.class_names))
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "valid_loss": [],
            "valid_acc": [],
            "valid_macro_f1": [],
        }

    def fit(
        self,
        train_patches: np.ndarray,
        train_labels: np.ndarray,
        valid_patches: np.ndarray,
        valid_labels: np.ndarray,
        epochs: int = 35,
        batch_size: int = 32,
        lr: float = 1.5e-3,
        seed: int = 42,
    ) -> dict[str, Any]:
        _set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)

        # Class-balanced weights handle mild class imbalance in Kaggle splits
        counts = np.bincount(train_labels, minlength=len(self.class_names)).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        weights = counts.sum() / (len(self.class_names) * counts)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

        train_loader = DataLoader(
            _PatchTorchDataset(train_patches, train_labels, augment=True),
            batch_size=batch_size,
            shuffle=True,
        )
        valid_loader = DataLoader(
            _PatchTorchDataset(valid_patches, valid_labels, augment=False),
            batch_size=max(batch_size, 64),
            shuffle=False,
        )

        best_val_f1 = -1.0
        best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self.history = {"train_loss": [], "valid_loss": [], "valid_acc": [], "valid_macro_f1": []}

        t_start = time.perf_counter()
        for _ in range(epochs):
            self.model.train()
            tr_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                tr_loss += float(loss.item()) * len(yb)
            scheduler.step()
            tr_loss /= max(len(train_patches), 1)

            self.model.eval()
            val_loss = 0.0
            val_preds: list[int] = []
            val_targets: list[int] = []
            with torch.no_grad():
                for xb, yb in valid_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    logits = self.model(xb)
                    loss = criterion(logits, yb)
                    val_loss += float(loss.item()) * len(yb)
                    val_preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
                    val_targets.extend(yb.cpu().tolist())
            val_loss /= max(len(valid_patches), 1)
            val_acc = float(accuracy_score(val_targets, val_preds)) if val_targets else 0.0
            _, _, val_f1, _ = precision_recall_fscore_support(
                val_targets, val_preds, average="macro", zero_division=0
            )

            self.history["train_loss"].append(round(tr_loss, 4))
            self.history["valid_loss"].append(round(val_loss, 4))
            self.history["valid_acc"].append(round(val_acc, 4))
            self.history["valid_macro_f1"].append(round(float(val_f1), 4))

            if float(val_f1) >= best_val_f1:
                best_val_f1 = float(val_f1)
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        train_sec = time.perf_counter() - t_start
        self.model.load_state_dict(best_state)
        self.model.to(torch.device("cpu"))
        self.model.eval()

        return {
            "epochs": epochs,
            "best_valid_macro_f1": round(best_val_f1, 4),
            "param_count": self.model.parameter_count(),
            "train_seconds": round(train_sec, 2),
            "device_used": str(device),
        }

    def predict_patches(self, patches: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Run CPU batch inference on standardized `(N, 28, 28)` patches."""
        if len(patches) == 0:
            return np.empty((0,), dtype=np.int64), np.empty((0, len(self.class_names)), dtype=np.float32), 0.0

        self.model.to(torch.device("cpu"))
        self.model.eval()
        arr = (1.0 - patches.astype(np.float32) / 255.0 - 0.5) / 0.5
        xb = torch.from_numpy(arr[:, None, :, :]).float()

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(xb)
            probs = torch.softmax(logits, dim=1).numpy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        preds = np.argmax(probs, axis=1).astype(np.int64)
        return preds, probs.astype(np.float32), elapsed_ms

    def save(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "class_names": self.class_names,
                "model_state": self.model.state_dict(),
                "history": self.history,
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CNNBubbleClassifier":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(class_names=payload["class_names"])
        obj.model.load_state_dict(payload["model_state"])
        obj.history = payload.get("history", obj.history)
        obj.model.eval()
        return obj


def _extract_aligned_question_grid(
    aligned_gray: np.ndarray,
    block: QuestionBlockSpec,
    dip_params: DIPParamsConfig,
    allow_lattice_discovery: bool,
) -> tuple[list[list[tuple[float, float]]], float]:
    """Reuse Phase 2 geometric bubble localization so DIP vs ML/CNN compare classification cleanly."""
    img_h, img_w = aligned_gray.shape[:2]
    x1, y1, x2, y2 = block.box.to_pixels(img_w, img_h)
    num_rows = block.num_questions
    num_cols = len(block.options)
    radius_px = max(4.0, block.bubble_radius_ratio * float(img_w))
    cell_w = (x2 - x1) / float(num_cols)
    cell_h = (y2 - y1) / float(num_rows)

    if (
        allow_lattice_discovery
        and dip_params.enable_hybrid_refinement
        and dip_params.enable_lattice_recovery
        and num_rows >= 8
        and num_cols >= 3
    ):
        pad_x = int(round(0.11 * img_w))
        pad_y = int(round(0.10 * img_h))
        sx1, sy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        sx2, sy2 = min(img_w, x2 + pad_x), min(img_h, y2 + pad_y)
        s_gray = aligned_gray[sy1:sy2, sx1:sx2]
        s_bin = binarize_roi(s_gray, dip_params, radius_px=radius_px)
        if radius_px >= 8.0:
            s_bin = cv2.morphologyEx(
                s_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            )
        lattice = _discover_contour_lattice(
            s_bin,
            nominal_x0=(x1 - sx1) + 0.5 * cell_w,
            nominal_y0=(y1 - sy1) + 0.5 * cell_h,
            nominal_dx=cell_w,
            nominal_dy=cell_h,
            num_rows=num_rows,
            num_cols=num_cols,
            radius_px=radius_px,
        )
        if lattice is not None:
            return [[(cx + sx1, cy + sy1) for (cx, cy) in row] for row in lattice], radius_px

    roi_gray = aligned_gray[y1:y2, x1:x2]
    roi_h, roi_w = roi_gray.shape[:2]
    roi_bin = binarize_roi(roi_gray, dip_params, radius_px=radius_px)
    if radius_px >= 8.0:
        roi_bin = cv2.morphologyEx(
            roi_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
    nom = [
        [((c + 0.5) * (roi_w / float(num_cols)), (r + 0.5) * (roi_h / float(num_rows))) for c in range(num_cols)]
        for r in range(num_rows)
    ]
    if dip_params.enable_hybrid_refinement:
        centers = _refine_centers_hybrid(roi_bin, nom, radius_px, dip_params.refinement_max_shift_ratio)
    else:
        centers = nom
    return [[(cx + x1, cy + y1) for (cx, cy) in row] for row in centers], radius_px


def classify_sheet_with_patch_model(
    source: Union[str, Path, np.ndarray],
    template: TemplateConfig,
    classifier: Union[SVMBubbleClassifier, CNNBubbleClassifier],
    dip_params: Optional[DIPParamsConfig] = None,
) -> tuple[dict[int, RowDecision], float]:
    """Zero-shot sheet classification using a binary patch model (SVM or CNN) over localized bubble ROIs."""
    params = dip_params or DIPParamsConfig()
    # Use probability-calibrated row thresholds for [0, 1] classifier probabilities
    prob_params = DIPParamsConfig(
        t_low=0.40,
        t_mid=0.52,
        t_high=0.62,
        delta_margin=0.14,
        delta_faint=0.22,
    )

    prep = preprocess_image(source, template, params)
    reg = register_sheet(
        prep.normalized,
        prep.gray,
        prep.oriented_bgr,
        template,
        enable_registration=params.enable_registration,
    )
    allow_lattice = reg.method_used not in ("fiducials", "page_contour")
    img_h, img_w = reg.aligned_gray.shape[:2]

    crop_patches: list[np.ndarray] = []
    meta: list[tuple[int, str, float, float, float]] = []

    for block in template.question_blocks:
        centers, radius_px = _extract_aligned_question_grid(
            reg.aligned_gray, block, params, allow_lattice
        )
        half = max(10, int(round(radius_px * 1.65)))
        for r_idx in range(block.num_questions):
            q_num = block.start_question + r_idx
            for c_idx, opt in enumerate(block.options):
                cx, cy = centers[r_idx][c_idx]
                ix, iy = int(round(cx)), int(round(cy))
                x0, x1 = max(0, ix - half), min(img_w, ix + half)
                y0, y1 = max(0, iy - half), min(img_h, iy + half)
                crop = reg.aligned_gray[y0:y1, x0:x1]
                if crop.size == 0:
                    crop = np.full((28, 28), 255, dtype=np.uint8)
                patch_28 = preprocess_bubble_patch(crop, target_size=28, denoise=False, trim_white_border=False)
                crop_patches.append(patch_28)
                meta.append((q_num, opt, cx, cy, radius_px))

    if not crop_patches:
        return {}, 0.0

    batch = np.stack(crop_patches, axis=0)
    _, probs, infer_ms = classifier.predict_patches(batch)

    marked_col = classifier.class_names.index("marked") if "marked" in classifier.class_names else 1
    raw_by_q: dict[int, list[tuple[str, float, float, float, float]]] = {}
    for (q_num, opt, cx, cy, rad), p_row in zip(meta, probs):
        raw_by_q.setdefault(q_num, []).append((opt, cx, cy, rad, float(p_row[marked_col])))

    decisions: dict[int, RowDecision] = {}
    for q_num, items in raw_by_q.items():
        row_probs = np.array([it[4] for it in items], dtype=np.float32)
        p_min = float(np.min(row_probs))
        # Row-relative baseline calibration mitigates global domain-shift probability offsets
        p_floor = max(0.0, p_min - 0.08) if p_min > 0.30 else 0.0
        denom = max(1.0 - p_floor, 0.25)
        scores: list[BubbleScore] = []
        for opt, cx, cy, rad, p_raw in items:
            p_adj = float(np.clip((p_raw - p_floor) / denom, 0.0, 1.0))
            scores.append(
                BubbleScore(
                    label=opt,
                    cx=cx,
                    cy=cy,
                    radius_px=rad,
                    fill_ratio=p_adj,
                    intensity_drop=p_adj,
                    mark_score=p_adj,
                )
            )
        decisions[q_num] = classify_row(scores, prob_params, q_num)
    return decisions, infer_ms


def train_and_evaluate_all_baselines(
    kaggle_bubble_dir: Union[str, Path] = "data/raw/kaggle/bubble_dataset",
    models_dir: Union[str, Path] = "models",
    skip_train: bool = False,
    epochs: int = 35,
) -> dict[str, Any]:
    """Train/load 4-class and 2-class SVM & TinyOMRCNN models and benchmark all baselines on Kaggle splits."""
    m_dir = Path(models_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    records_by_split, dataset_stats = load_kaggle_bubble_splits(kaggle_bubble_dir)

    # 1. Load 4-class arrays
    x_tr4, y_tr4, _ = load_patch_arrays(records_by_split["train"], binary_only=False)
    x_va4, y_va4, _ = load_patch_arrays(records_by_split["valid"], binary_only=False)
    x_te4, y_te4, _ = load_patch_arrays(records_by_split["test"], binary_only=False)

    # 2. Load binary arrays (default vs filled)
    x_tr2, y_tr2, _ = load_patch_arrays(records_by_split["train"], binary_only=True)
    x_va2, y_va2, _ = load_patch_arrays(records_by_split["valid"], binary_only=True)
    x_te2, y_te2, _ = load_patch_arrays(records_by_split["test"], binary_only=True)

    svm4_path = m_dir / "svm_bubble_4class.joblib"
    svm2_path = m_dir / "svm_bubble_binary.joblib"
    cnn4_path = m_dir / "tiny_cnn_4class.pt"
    cnn2_path = m_dir / "tiny_cnn_binary.pt"

    train_meta: dict[str, Any] = {}

    if skip_train and all(p.exists() for p in (svm4_path, svm2_path, cnn4_path, cnn2_path)):
        svm4 = SVMBubbleClassifier.load(svm4_path)
        svm2 = SVMBubbleClassifier.load(svm2_path)
        cnn4 = CNNBubbleClassifier.load(cnn4_path)
        cnn2 = CNNBubbleClassifier.load(cnn2_path)
        train_meta["loaded_from_cache"] = True
    else:
        svm4 = SVMBubbleClassifier(KAGGLE_CLASSES_4)
        train_meta["svm_4class"] = svm4.fit(x_tr4, y_tr4, x_va4, y_va4)
        svm4.save(svm4_path)

        svm2 = SVMBubbleClassifier(BINARY_CLASSES_2)
        train_meta["svm_binary"] = svm2.fit(x_tr2, y_tr2, x_va2, y_va2)
        svm2.save(svm2_path)

        cnn4 = CNNBubbleClassifier(KAGGLE_CLASSES_4)
        train_meta["cnn_4class"] = cnn4.fit(x_tr4, y_tr4, x_va4, y_va4, epochs=epochs)
        cnn4.save(cnn4_path)

        cnn2 = CNNBubbleClassifier(BINARY_CLASSES_2)
        train_meta["cnn_binary"] = cnn2.fit(x_tr2, y_tr2, x_va2, y_va2, epochs=epochs)
        cnn2.save(cnn2_path)
        train_meta["loaded_from_cache"] = False

    # Evaluate on held-out Kaggle test split
    pred_svm4, _, ms_svm4 = svm4.predict_patches(x_te4)
    m_svm4 = _compute_metrics(
        y_te4, pred_svm4, KAGGLE_CLASSES_4, "RBF-SVM", "4class_patch", "kaggle_bubble_test", ms_svm4
    )

    pred_cnn4, _, ms_cnn4 = cnn4.predict_patches(x_te4)
    m_cnn4 = _compute_metrics(
        y_te4, pred_cnn4, KAGGLE_CLASSES_4, "TinyOMRCNN", "4class_patch", "kaggle_bubble_test", ms_cnn4
    )

    m_dip2 = evaluate_dip_on_kaggle_binary_patches(records_by_split["test"])

    pred_svm2, _, ms_svm2 = svm2.predict_patches(x_te2)
    m_svm2 = _compute_metrics(
        y_te2,
        pred_svm2,
        BINARY_CLASSES_2,
        "RBF-SVM",
        "binary_patch",
        "kaggle_bubble_test (default vs filled)",
        ms_svm2,
    )

    pred_cnn2, _, ms_cnn2 = cnn2.predict_patches(x_te2)
    m_cnn2 = _compute_metrics(
        y_te2,
        pred_cnn2,
        BINARY_CLASSES_2,
        "TinyOMRCNN",
        "binary_patch",
        "kaggle_bubble_test (default vs filled)",
        ms_cnn2,
    )

    metrics_payload = {
        "dataset_stats": dataset_stats,
        "training": train_meta,
        "cnn_4class_history": cnn4.history,
        "cnn_binary_history": cnn2.history,
        "patch_test_4class": [m_svm4.to_dict(), m_cnn4.to_dict()],
        "patch_test_binary": [m_dip2.to_dict(), m_svm2.to_dict(), m_cnn2.to_dict()],
        "checkpoints": {
            "svm_4class": str(svm4_path),
            "svm_binary": str(svm2_path),
            "cnn_4class": str(cnn4_path),
            "cnn_binary": str(cnn2_path),
        },
    }
    with open(m_dir / "training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return {
        "metrics": metrics_payload,
        "models": {"svm4": svm4, "svm2": svm2, "cnn4": cnn4, "cnn2": cnn2},
    }
