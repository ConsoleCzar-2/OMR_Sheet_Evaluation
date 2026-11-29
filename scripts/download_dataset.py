"""Dataset acquisition, organization, and manifest generation for OMR evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_GT = REPO_ROOT / "data" / "ground_truth"
KAGGLE_DIR = DATA_RAW / "kaggle"
OMRCHECKER_DIR = DATA_RAW / "omrchecker"
OMRCHECKER_REPO_TMP = DATA_RAW / "omrchecker_repo"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

KAGGLE_DATASETS = {
    "bubble_dataset": "rijalghodi/bubble-answer-dataset",
    "omr_sheets": "rafay5555/omr-image-dataset",
}


def setup_omrchecker_samples() -> dict[str, str]:
    """Ensure Udayraj123/OMRChecker samples reside cleanly in data/raw/omrchecker/samples."""
    target_samples = OMRCHECKER_DIR / "samples"
    if target_samples.exists() and any(target_samples.rglob("*.jpg")):
        return {"status": "ready", "path": str(target_samples)}

    repo_samples = OMRCHECKER_REPO_TMP / "samples"
    if not repo_samples.exists():
        print("[OMRChecker] Cloning Udayraj123/OMRChecker samples...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                "https://github.com/Udayraj123/OMRChecker.git",
                str(OMRCHECKER_REPO_TMP),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(OMRCHECKER_REPO_TMP), "sparse-checkout", "set", "samples"],
            check=True,
        )

    OMRCHECKER_DIR.mkdir(parents=True, exist_ok=True)
    if target_samples.exists():
        shutil.rmtree(target_samples)
    shutil.copytree(repo_samples, target_samples)
    if OMRCHECKER_REPO_TMP.exists():
        shutil.rmtree(OMRCHECKER_REPO_TMP, ignore_errors=True)
    return {"status": "downloaded", "path": str(target_samples)}


def extract_manual_kaggle_zips() -> None:
    """Extract any manually placed Kaggle .zip files inside data/raw/kaggle/."""
    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
    for zip_path in KAGGLE_DIR.glob("*.zip"):
        dest_name = zip_path.stem
        if "bubble" in dest_name.lower():
            dest = KAGGLE_DIR / "bubble_dataset"
        elif "omr" in dest_name.lower():
            dest = KAGGLE_DIR / "omr_sheets"
        else:
            dest = KAGGLE_DIR / dest_name
        if dest.exists() and any(dest.rglob("*")):
            continue
        print(f"[Kaggle] Extracting {zip_path.name} -> {dest}")
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest)


def setup_kaggle_datasets(skip_kaggle: bool = False) -> dict[str, dict[str, str]]:
    """Attempt kagglehub download for primary Kaggle datasets or report manual fallback."""
    extract_manual_kaggle_zips()
    results: dict[str, dict[str, str]] = {}

    for folder_name, slug in KAGGLE_DATASETS.items():
        target = KAGGLE_DIR / folder_name
        if target.exists() and any(
            p.suffix.lower() in IMAGE_EXTENSIONS for p in target.rglob("*") if p.is_file()
        ):
            results[folder_name] = {"slug": slug, "status": "ready", "path": str(target)}
            continue

        if skip_kaggle:
            results[folder_name] = {"slug": slug, "status": "skipped", "path": str(target)}
            continue

        try:
            import kagglehub

            print(f"[Kaggle] Attempting download for {slug}...")
            cached_path = Path(kagglehub.dataset_download(slug))
            target.mkdir(parents=True, exist_ok=True)
            shutil.copytree(cached_path, target, dirs_exist_ok=True)
            results[folder_name] = {"slug": slug, "status": "downloaded", "path": str(target)}
        except Exception as exc:
            results[folder_name] = {
                "slug": slug,
                "status": "auth_required_or_failed",
                "path": str(target),
                "error": str(exc).splitlines()[0],
            }
    return results


def inspect_images(root: Path) -> list[dict[str, object]]:
    """Collect width, height, mode, and relative path for all images under root."""
    records: list[dict[str, object]] = []
    if not root.exists():
        return records
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            with Image.open(path) as img:
                width, height = img.size
                mode = img.mode
        except Exception:
            width, height, mode = -1, -1, "UNREADABLE"
        records.append(
            {
                "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "width": width,
                "height": height,
                "mode": mode,
                "bytes": path.stat().st_size,
            }
        )
    return records


def generate_omrchecker_mapping() -> Path:
    """Create deterministic code_to_rollno.csv mapping for OMRChecker test sheets."""
    DATA_GT.mkdir(parents=True, exist_ok=True)
    out_csv = DATA_GT / "omrchecker_code_to_rollno.csv"
    samples_root = OMRCHECKER_DIR / "samples"
    images = [
        p
        for p in sorted(samples_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sheet_code", "roll_no", "candidate_name", "booklet_set", "image_path"],
        )
        writer.writeheader()
        sets = ["A", "B", "C", "D"]
        for idx, img_path in enumerate(images, start=1):
            code = f"C{1000 + idx}"
            roll_no = f"2023CSB{idx:03d}"
            writer.writerow(
                {
                    "sheet_code": code,
                    "roll_no": roll_no,
                    "candidate_name": f"Candidate_{idx:03d}",
                    "booklet_set": sets[(idx - 1) % 4],
                    "image_path": str(img_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                }
            )
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and catalog OMR datasets.")
    parser.add_argument(
        "--skip-kaggle",
        action="store_true",
        help="Skip remote Kaggle API download (only check local data/raw/kaggle).",
    )
    args = parser.parse_args()

    DATA_GT.mkdir(parents=True, exist_ok=True)
    omrchecker_status = setup_omrchecker_samples()
    kaggle_status = setup_kaggle_datasets(skip_kaggle=args.skip_kaggle)

    omrchecker_images = inspect_images(OMRCHECKER_DIR)
    kaggle_bubble_images = inspect_images(KAGGLE_DIR / "bubble_dataset")
    kaggle_sheet_images = inspect_images(KAGGLE_DIR / "omr_sheets")
    mapping_csv = generate_omrchecker_mapping()

    manifest = {
        "sources": {
            "omrchecker": omrchecker_status,
            "kaggle": kaggle_status,
        },
        "counts": {
            "omrchecker_images": len(omrchecker_images),
            "kaggle_bubble_images": len(kaggle_bubble_images),
            "kaggle_sheet_images": len(kaggle_sheet_images),
        },
        "generated_mapping": str(mapping_csv.relative_to(REPO_ROOT)).replace("\\", "/"),
        "samples": {
            "omrchecker": omrchecker_images,
            "kaggle_bubble_preview": kaggle_bubble_images[:20],
            "kaggle_sheet_preview": kaggle_sheet_images[:20],
        },
    }

    manifest_path = DATA_GT / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nManifest written to: {manifest_path}")
    print(f"OMRChecker images:     {len(omrchecker_images)}")
    print(f"Kaggle bubble images:  {len(kaggle_bubble_images)}")
    print(f"Kaggle sheet images:   {len(kaggle_sheet_images)}")

    missing_kaggle = [
        info["slug"]
        for info in kaggle_status.values()
        if info["status"] == "auth_required_or_failed"
    ]
    if missing_kaggle:
        print("\n[ACTION NEEDED FOR KAGGLE]")
        print("Kaggle API returned 403 (authentication required) for:")
        for slug in missing_kaggle:
            print(f"  - https://www.kaggle.com/datasets/{slug}")
        print("Either:")
        print("  1. Place your Kaggle API token at %USERPROFILE%\\.kaggle\\kaggle.json and re-run:")
        print("     python scripts/download_dataset.py")
        print("  2. Or download the ZIPs from the links above into data/raw/kaggle/ and re-run.")


if __name__ == "__main__":
    main()
