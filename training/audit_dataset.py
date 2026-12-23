"""Read-only dataset audit and deterministic deduplicated 80/10/10 split builder.

NEVER modifies, deletes, moves, renames, or overwrites any file inside Dataset/.
Outputs metadata manifests into data/dataset_audit.json and data/splits.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "Dataset"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DATA_DIR = PROJECT_ROOT / "data"


def locate_dataset_folders(dataset_root: Path = DATASET_ROOT) -> tuple[Path | None, Path | None]:
    """Find color and optional matching gray folders inside Dataset/."""
    candidates = [
        dataset_root / "landscape Images",
        dataset_root / "landscape_images",
        dataset_root,
    ]
    for base in candidates:
        color_dir = base / "color"
        if color_dir.is_dir():
            gray_dir = base / "gray"
            return color_dir, (gray_dir if gray_dir.is_dir() else None)
    # Fallback: recursive search for a directory named color
    for p in dataset_root.rglob("color"):
        if p.is_dir():
            sibling = p.parent / "gray"
            return p, (sibling if sibling.is_dir() else None)
    return None, None


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit(
    seed: int = 42,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    gray_check_samples: int = 200,
) -> dict[str, Any]:
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    color_dir, gray_dir = locate_dataset_folders()
    if color_dir is None:
        raise FileNotFoundError(f"No color image folder found under {DATASET_ROOT}")

    color_files = sorted(
        f for f in os.listdir(color_dir)
        if Path(f).suffix.lower() in IMAGE_EXTENSIONS and (color_dir / f).is_file()
    )
    gray_files = (
        sorted(
            f for f in os.listdir(gray_dir)
            if Path(f).suffix.lower() in IMAGE_EXTENSIONS and (gray_dir / f).is_file()
        )
        if gray_dir
        else []
    )

    color_set = set(color_files)
    gray_set = set(gray_files)
    matched_files = sorted(color_set & gray_set) if gray_dir else []
    color_only = sorted(color_set - gray_set) if gray_dir else color_files
    gray_only = sorted(gray_set - color_set) if gray_dir else []

    ext_counts = Counter(Path(f).suffix.lower() for f in color_files)
    size_counts: Counter[str] = Counter()
    color_modes: Counter[str] = Counter()
    gray_modes: Counter[str] = Counter()

    corrupt_color: list[dict[str, str]] = []
    corrupt_gray: list[dict[str, str]] = []
    size_mismatches: list[dict[str, Any]] = []

    md5_seen: dict[str, str] = {}
    duplicate_pairs: list[dict[str, str]] = []
    duplicate_files_excluded: set[str] = set()
    valid_unique_files: list[str] = []

    widths: list[int] = []
    heights: list[int] = []

    for fname in color_files:
        cp = color_dir / fname
        try:
            digest = _file_md5(cp)
            with Image.open(cp) as img:
                img.load()
                c_size = img.size
                c_mode = img.mode
        except Exception as exc:
            corrupt_color.append({"file": fname, "error": str(exc)})
            continue

        color_modes[c_mode] += 1
        size_counts[f"{c_size[0]}x{c_size[1]}"] += 1
        widths.append(c_size[0])
        heights.append(c_size[1])

        if gray_dir and fname in gray_set:
            gp = gray_dir / fname
            try:
                with Image.open(gp) as gimg:
                    gimg.load()
                    g_size = gimg.size
                    g_mode = gimg.mode
            except Exception as exc:
                corrupt_gray.append({"file": fname, "error": str(exc)})
                continue
            gray_modes[g_mode] += 1
            if g_size != c_size:
                size_mismatches.append(
                    {"file": fname, "color_size": list(c_size), "gray_size": list(g_size)}
                )
                continue

        if digest in md5_seen:
            duplicate_pairs.append({"duplicate": fname, "original": md5_seen[digest], "md5": digest})
            duplicate_files_excluded.add(fname)
        else:
            md5_seen[digest] = fname
            valid_unique_files.append(fname)

    # Check consistency between provided gray/ images and CIE LAB L / standard grayscale
    gray_consistency: dict[str, Any] = {"checked": 0}
    if gray_dir and valid_unique_files:
        rng_check = random.Random(seed)
        sample_subset = rng_check.sample(
            valid_unique_files, min(gray_check_samples, len(valid_unique_files))
        )
        mae_vs_bgr2gray: list[float] = []
        mae_vs_lab_l: list[float] = []
        for fname in sample_subset:
            c_bgr = cv2.imread(str(color_dir / fname))
            g_img = cv2.imread(str(gray_dir / fname), cv2.IMREAD_GRAYSCALE)
            if c_bgr is None or g_img is None or c_bgr.shape[:2] != g_img.shape[:2]:
                continue
            calc_gray = cv2.cvtColor(c_bgr, cv2.COLOR_BGR2GRAY)
            calc_lab_l = cv2.cvtColor(c_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
            mae_vs_bgr2gray.append(float(np.mean(np.abs(calc_gray.astype(np.float32) - g_img.astype(np.float32)))))
            mae_vs_lab_l.append(float(np.mean(np.abs(calc_lab_l.astype(np.float32) - g_img.astype(np.float32)))))
        if mae_vs_bgr2gray:
            gray_consistency = {
                "checked": len(mae_vs_bgr2gray),
                "mean_mae_vs_bt601_gray": round(float(np.mean(mae_vs_bgr2gray)), 3),
                "mean_mae_vs_lab_l": round(float(np.mean(mae_vs_lab_l)), 3),
                "note": (
                    "Training uses CIE LAB L channel generated dynamically from RGB color ground truth "
                    "so L, a, b remain perfectly aligned for LAB->RGB reconstruction. Existing gray/ files "
                    "are preserved untouched and can be viewed in the Dataset Gallery."
                ),
            }

    # Check mean color saturation stats on a sample
    sample_stats: dict[str, Any] = {}
    if valid_unique_files:
        rng_stat = random.Random(seed + 1)
        stat_subset = rng_stat.sample(valid_unique_files, min(300, len(valid_unique_files)))
        a_means, b_means, l_means, sat_means = [], [], [], []
        for fname in stat_subset:
            c_bgr = cv2.imread(str(color_dir / fname))
            if c_bgr is None:
                continue
            lab = cv2.cvtColor(c_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            hsv = cv2.cvtColor(c_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
            l_means.append(float(np.mean(lab[:, :, 0]) * (100.0 / 255.0)))
            a_means.append(float(np.mean(lab[:, :, 1]) - 128.0))
            b_means.append(float(np.mean(lab[:, :, 2]) - 128.0))
            sat_means.append(float(np.mean(hsv[:, :, 1])))
        sample_stats = {
            "sample_count": len(l_means),
            "mean_L_0_100": round(float(np.mean(l_means)), 2),
            "mean_a_signed": round(float(np.mean(a_means)), 2),
            "mean_b_signed": round(float(np.mean(b_means)), 2),
            "mean_hsv_saturation_0_255": round(float(np.mean(sat_means)), 2),
        }

    # Deterministic deduplicated 80 / 10 / 10 split (no leakage!)
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    shuffled = list(valid_unique_files)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_files = sorted(shuffled[:n_train])
    val_files = sorted(shuffled[n_train : n_train + n_val])
    test_files = sorted(shuffled[n_train + n_val :])

    assert len(set(train_files) & set(val_files)) == 0
    assert len(set(train_files) & set(test_files)) == 0
    assert len(set(val_files) & set(test_files)) == 0

    rel_color = str(color_dir.relative_to(PROJECT_ROOT)).replace("\\", "/")
    rel_gray = str(gray_dir.relative_to(PROJECT_ROOT)).replace("\\", "/") if gray_dir else None

    audit = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "audit_duration_sec": round(time.time() - t0, 2),
        "dataset_root": "Dataset",
        "color_dir": rel_color,
        "gray_dir": rel_gray,
        "has_matching_gray_folder": gray_dir is not None,
        "total_color_images": len(color_files),
        "total_gray_images": len(gray_files),
        "matching_pairs": len(matched_files),
        "color_only_count": len(color_only),
        "gray_only_count": len(gray_only),
        "formats": dict(ext_counts),
        "color_modes": dict(color_modes),
        "gray_modes": dict(gray_modes),
        "corrupt_color_count": len(corrupt_color),
        "corrupt_color": corrupt_color,
        "corrupt_gray_count": len(corrupt_gray),
        "corrupt_gray": corrupt_gray,
        "size_mismatch_count": len(size_mismatches),
        "size_mismatches": size_mismatches,
        "duplicate_count": len(duplicate_pairs),
        "duplicate_pairs": duplicate_pairs,
        "valid_unique_images": len(valid_unique_files),
        "unique_resolutions": len(size_counts),
        "top_resolutions": [{"resolution": k, "count": v} for k, v in size_counts.most_common(12)],
        "width_min_max": [min(widths), max(widths)] if widths else [0, 0],
        "height_min_max": [min(heights), max(heights)] if heights else [0, 0],
        "gray_consistency": gray_consistency,
        "color_sample_stats": sample_stats,
        "split_seed": seed,
        "split_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "split_counts": {
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files),
        },
        "originals_modified": False,
        "sample_files": train_files[:12] + val_files[:6] + test_files[:12],
    }

    splits = {
        "seed": seed,
        "color_dir": rel_color,
        "gray_dir": rel_gray,
        "excluded_duplicates": sorted(duplicate_files_excluded),
        "excluded_corrupt": [c["file"] for c in corrupt_color] + [c["file"] for c in corrupt_gray],
        "counts": {
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files),
        },
        "train": train_files,
        "val": val_files,
        "test": test_files,
    }

    (DATA_DIR / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (DATA_DIR / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    summary = run_audit()
    print(json.dumps({k: v for k, v in summary.items() if k not in ("sample_files",)}, indent=2))
