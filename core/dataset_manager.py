"""Read-only Dataset Gallery, split lookup, and cloud sample_dataset/ fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import AUDIT_JSON_PATH, BASE_DIR, SPLITS_JSON_PATH
from core.utils import encode_image_b64, ensure_gray, imread_bgr, imread_gray

SAMPLE_DATASET_DIR = BASE_DIR / "sample_dataset"


class DatasetManager:
    def __init__(self, force_sample_mode: bool = False) -> None:
        self._force_sample_mode = force_sample_mode
        self._audit: dict[str, Any] | None = None
        self._splits: dict[str, Any] | None = None
        self._file_to_split: dict[str, str] = {}
        self._sample_files: list[str] = []
        self._sample_mode: bool = False
        self.reload()

    def reload(self) -> None:
        if AUDIT_JSON_PATH.is_file():
            self._audit = json.loads(AUDIT_JSON_PATH.read_text(encoding="utf-8"))
        if SPLITS_JSON_PATH.is_file():
            self._splits = json.loads(SPLITS_JSON_PATH.read_text(encoding="utf-8"))
            self._file_to_split = {}
            for sp in ("train", "val", "test"):
                for fname in self._splits.get(sp, []):
                    self._file_to_split[fname] = sp
            for fname in self._splits.get("excluded_duplicates", []):
                self._file_to_split[fname] = "duplicate_excluded"

        rel_color = (self._splits or {}).get("color_dir") or (self._audit or {}).get("color_dir") or "Dataset/landscape Images/color"
        full_color = BASE_DIR / rel_color
        self._sample_files = []
        manifest_path = SAMPLE_DATASET_DIR / "manifest.json"
        if manifest_path.is_file():
            try:
                self._sample_files = list(json.loads(manifest_path.read_text(encoding="utf-8")).get("files", []))
            except Exception:
                self._sample_files = []

        self._sample_mode = self._force_sample_mode or (not full_color.is_dir() and (SAMPLE_DATASET_DIR / "color").is_dir())

    @property
    def sample_mode(self) -> bool:
        return self._sample_mode

    @property
    def audit(self) -> dict[str, Any]:
        return self._audit or {}

    @property
    def splits(self) -> dict[str, Any]:
        return self._splits or {}

    @property
    def color_dir(self) -> Path:
        if self._sample_mode:
            return SAMPLE_DATASET_DIR / "color"
        rel = self.splits.get("color_dir") or self.audit.get("color_dir") or "Dataset/landscape Images/color"
        return BASE_DIR / rel

    @property
    def gray_dir(self) -> Path | None:
        if self._sample_mode:
            p = SAMPLE_DATASET_DIR / "gray"
            return p if p.is_dir() else None
        rel = self.splits.get("gray_dir") or self.audit.get("gray_dir")
        if not rel:
            return None
        p = BASE_DIR / rel
        return p if p.is_dir() else None

    def available_filenames(self, split: str = "test") -> list[str]:
        if self._sample_mode:
            if self._sample_files:
                return list(self._sample_files)
            return sorted(p.name for p in self.color_dir.glob("*") if p.is_file()) if self.color_dir.is_dir() else []
        if split == "all":
            return sorted(
                self.splits.get("train", [])
                + self.splits.get("val", [])
                + self.splits.get("test", [])
            )
        if split in ("train", "val", "test"):
            return list(self.splits.get(split, []))
        if split == "duplicates":
            return list(self.splits.get("excluded_duplicates", []))
        return list(self.splits.get("test", []))

    def is_ready(self) -> bool:
        return self.color_dir.is_dir() and (bool(self.splits) or bool(self._sample_files))

    def _safe_filename(self, filename: str) -> str:
        name = Path(filename).name
        if name != filename or ".." in filename or "/" in filename or "\\" in filename:
            raise ValueError("Invalid filename.")
        return name

    def get_split_of(self, filename: str) -> str:
        return self._file_to_split.get(filename, "test" if self._sample_mode else "unknown")

    def get_color_path(self, filename: str) -> Path:
        safe = self._safe_filename(filename)
        path = self.color_dir / safe
        if not path.is_file():
            # Check sample fallback even in full mode if ever needed
            alt = SAMPLE_DATASET_DIR / "color" / safe
            if alt.is_file():
                return alt
            raise FileNotFoundError(f"Dataset color image not found: {safe}")
        return path

    def get_gray_path(self, filename: str) -> Path | None:
        safe = self._safe_filename(filename)
        gdir = self.gray_dir
        if gdir is not None:
            path = gdir / safe
            if path.is_file():
                return path
        return None

    def has_color_file(self, filename: str) -> bool:
        try:
            self.get_color_path(filename)
            return True
        except Exception:
            return False

    def load_color_bgr(self, filename: str) -> np.ndarray:
        return imread_bgr(self.get_color_path(filename))

    def load_gray(self, filename: str, dynamic: bool = True) -> np.ndarray:
        if not dynamic:
            gp = self.get_gray_path(filename)
            if gp is not None:
                return imread_gray(gp)
        return ensure_gray(self.load_color_bgr(filename))

    def list_images(
        self,
        split: str = "test",
        page: int = 1,
        page_size: int = 24,
        search: str = "",
    ) -> dict[str, Any]:
        items = self.available_filenames(split)
        if search.strip():
            q = search.strip().lower()
            items = [f for f in items if q in f.lower()]

        total = len(items)
        page_size = max(1, min(int(page_size), 48))
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(int(page), total_pages))
        start = (page - 1) * page_size
        slice_files = items[start : start + page_size]

        records = [
            {
                "filename": fname,
                "split": self.get_split_of(fname),
                "has_paired_gray": self.get_gray_path(fname) is not None,
                "color_url": f"/api/dataset/image/{fname}?kind=color",
                "gray_url": f"/api/dataset/image/{fname}?kind=gray",
            }
            for fname in slice_files
        ]

        return {
            "split": split,
            "sample_mode": self._sample_mode,
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": total_pages,
            "counts": self.splits.get("counts", {}),
            "items": records,
        }

    def get_summary(self) -> dict[str, Any]:
        a = self.audit
        if not a:
            return {"ready": False, "sample_mode": self._sample_mode, "message": "Dataset audit not yet generated."}
        return {
            "ready": True,
            "sample_mode": self._sample_mode,
            "bundled_sample_count": len(self._sample_files),
            "generated_at": a.get("generated_at"),
            "color_dir": "sample_dataset/color (cloud demo subset)" if self._sample_mode else a.get("color_dir"),
            "gray_dir": "sample_dataset/gray (cloud demo subset)" if self._sample_mode else a.get("gray_dir"),
            "has_matching_gray_folder": a.get("has_matching_gray_folder"),
            "total_color_images": a.get("total_color_images"),
            "total_gray_images": a.get("total_gray_images"),
            "matching_pairs": a.get("matching_pairs"),
            "formats": a.get("formats"),
            "color_modes": a.get("color_modes"),
            "gray_modes": a.get("gray_modes"),
            "corrupt_color_count": a.get("corrupt_color_count"),
            "corrupt_gray_count": a.get("corrupt_gray_count"),
            "size_mismatch_count": a.get("size_mismatch_count"),
            "duplicate_count": a.get("duplicate_count"),
            "duplicate_pairs": a.get("duplicate_pairs"),
            "valid_unique_images": a.get("valid_unique_images"),
            "unique_resolutions": a.get("unique_resolutions"),
            "top_resolutions": a.get("top_resolutions"),
            "width_min_max": a.get("width_min_max"),
            "height_min_max": a.get("height_min_max"),
            "gray_consistency": a.get("gray_consistency"),
            "color_sample_stats": a.get("color_sample_stats"),
            "split_seed": a.get("split_seed"),
            "split_ratios": a.get("split_ratios"),
            "split_counts": a.get("split_counts"),
            "originals_modified": False,
        }

    def render_sample_pair_b64(self, filename: str, max_dim: int = 240) -> dict[str, str]:
        c = self.load_color_bgr(filename)
        g = self.load_gray(filename, dynamic=False)
        h, w = c.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            nw, nh = int(w * scale), int(h * scale)
            c = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA)
            g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
        return {
            "color": encode_image_b64(c, fmt="jpeg", quality=88),
            "gray": encode_image_b64(g, fmt="jpeg", quality=88),
        }
