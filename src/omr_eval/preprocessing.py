"""Image preprocessing: loading, orientation normalization, denoising, and illumination correction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image, ImageOps

from omr_eval.config import DIPParamsConfig, TemplateConfig


@dataclass
class PreprocessingResult:
    """Intermediate and final outputs of the preprocessing stage."""

    original_bgr: np.ndarray
    oriented_bgr: np.ndarray
    gray: np.ndarray
    denoised: np.ndarray
    background_est: np.ndarray
    normalized: np.ndarray
    rotation_applied_deg: int = 0


def load_image(source: Union[str, Path, np.ndarray]) -> np.ndarray:
    """Load an image from disk (honoring EXIF orientation) or validate a numpy BGR array."""
    if isinstance(source, np.ndarray):
        if source.size == 0:
            raise ValueError("Input numpy image array is empty")
        arr = source.copy()
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return arr

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as pil_img:
        transposed = ImageOps.exif_transpose(pil_img)
        rgb_img = transposed.convert("RGB")
        rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)


def _score_question_region_ink(gray: np.ndarray, template: TemplateConfig) -> float:
    """Count bubble-like circular contours inside template question blocks to disambiguate 90-deg rotations."""
    h, w = gray.shape[:2]
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    diam = _estimate_bubble_diameter_px((h, w), template)
    min_area = np.pi * (diam * 0.25) ** 2
    max_area = np.pi * (diam * 0.95) ** 2

    bubble_hits = 0.0
    for block in template.question_blocks:
        x1, y1, x2, y2 = block.box.to_pixels(w, h)
        roi = inv[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        contours, _ = cv2.findContours(roi, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if not (min_area <= area <= max_area):
                continue
            _, _, bw, bh = cv2.boundingRect(cnt)
            if bh == 0:
                continue
            aspect = bw / float(bh)
            if 0.65 <= aspect <= 1.45:
                bubble_hits += 1.0
    return bubble_hits


def normalize_orientation(bgr: np.ndarray, template: TemplateConfig) -> tuple[np.ndarray, int]:
    """Auto-rotate 90 degrees when image orientation conflicts with the target template."""
    h, w = bgr.shape[:2]
    template_portrait = template.canonical_height > template.canonical_width
    template_landscape = template.canonical_width > template.canonical_height

    needs_rotation = (template_portrait and w > h * 1.12) or (
        template_landscape and h > w * 1.12
    )
    if not needs_rotation:
        return bgr, 0

    rot_cw = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    rot_ccw = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)

    score_cw = _score_question_region_ink(cv2.cvtColor(rot_cw, cv2.COLOR_BGR2GRAY), template)
    score_ccw = _score_question_region_ink(cv2.cvtColor(rot_ccw, cv2.COLOR_BGR2GRAY), template)

    if score_cw >= score_ccw:
        return rot_cw, 90
    return rot_ccw, 270


def denoise_image(gray: np.ndarray, method: str, ksize: int) -> np.ndarray:
    """Apply configured noise suppression while preserving bubble edges."""
    k = max(1, int(ksize))
    if k % 2 == 0:
        k += 1
    if method == "none" or k <= 1:
        return gray.copy()
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (k, k), 0)
    if method == "median":
        return cv2.medianBlur(gray, k)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, d=max(3, k), sigmaColor=35, sigmaSpace=35)
    raise ValueError(f"Unsupported denoise_method: {method}")


def correct_illumination(
    gray: np.ndarray,
    kernel_size: int,
    apply_clahe: bool = False,
    clahe_clip_limit: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate uneven illumination via fast morphological closing and normalize reflectance."""
    h, w = gray.shape[:2]
    k = max(15, int(kernel_size))
    if k % 2 == 0:
        k += 1

    # Downsample for fast smooth background estimation on high-res scans/photos
    scale = 0.25 if min(h, w) >= 600 else 1.0
    if scale < 1.0:
        small_w = max(64, int(round(w * scale)))
        small_h = max(64, int(round(h * scale)))
        small_gray = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
        k_small = max(7, int(round(k * scale)))
        if k_small % 2 == 0:
            k_small += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small))
        small_bg = cv2.morphologyEx(small_gray, cv2.MORPH_CLOSE, kernel)
        background = cv2.resize(small_bg, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)

    gray_f = gray.astype(np.float32)
    bg_f = np.maximum(background.astype(np.float32), 1.0)
    normalized = np.clip((gray_f / bg_f) * 255.0, 0.0, 255.0).astype(np.uint8)

    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
        normalized = clahe.apply(normalized)

    return normalized, background


def _estimate_bubble_diameter_px(image_shape: tuple[int, int], template: TemplateConfig) -> float:
    """Estimate bubble diameter in current image pixels from template proportions."""
    h, w = image_shape[:2]
    ratios = [b.bubble_radius_ratio for b in template.question_blocks]
    avg_ratio = float(np.mean(ratios)) if ratios else 0.013
    return max(10.0, 2.0 * avg_ratio * float(min(w, h) if w < h else w))


def preprocess_image(
    source: Union[str, Path, np.ndarray],
    template: TemplateConfig,
    dip_params: DIPParamsConfig,
) -> PreprocessingResult:
    """Run full preprocessing pipeline: load -> orient -> denoise -> illumination normalize."""
    original_bgr = load_image(source)
    oriented_bgr, rot_deg = normalize_orientation(original_bgr, template)

    # Downsample oversized multi-megapixel captures while preserving plenty of resolution for registration
    oh, ow = oriented_bgr.shape[:2]
    max_target = int(round(max(template.canonical_width, template.canonical_height) * 1.25))
    if max(oh, ow) > int(max_target * 1.10):
        scale_down = max_target / float(max(oh, ow))
        oriented_bgr = cv2.resize(
            oriented_bgr,
            (max(32, int(round(ow * scale_down))), max(32, int(round(oh * scale_down)))),
            interpolation=cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(oriented_bgr, cv2.COLOR_BGR2GRAY)
    denoised = denoise_image(gray, dip_params.denoise_method, dip_params.denoise_ksize)

    if dip_params.illumination_norm:
        bubble_diam = _estimate_bubble_diameter_px(denoised.shape, template)
        kernel_size = int(round(bubble_diam * dip_params.illumination_kernel_factor))
        normalized, background_est = correct_illumination(
            denoised,
            kernel_size=kernel_size,
            apply_clahe=dip_params.apply_clahe,
            clahe_clip_limit=dip_params.clahe_clip_limit,
        )
    else:
        background_est = np.full_like(denoised, 255, dtype=np.uint8)
        normalized = denoised.copy()
        if dip_params.apply_clahe:
            clahe = cv2.createCLAHE(clipLimit=dip_params.clahe_clip_limit, tileGridSize=(8, 8))
            normalized = clahe.apply(normalized)

    return PreprocessingResult(
        original_bgr=original_bgr,
        oriented_bgr=oriented_bgr,
        gray=gray,
        denoised=denoised,
        background_est=background_est,
        normalized=normalized,
        rotation_applied_deg=rot_deg,
    )
