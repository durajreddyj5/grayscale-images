"""Shared safe image I/O, encoding, color-space, and edge-preserving filter helpers."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def imread_bgr(path: str | Path) -> np.ndarray:
    """Unicode-safe read returning uint8 BGR ndarray."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def imread_rgb(path: str | Path) -> np.ndarray:
    """Unicode-safe read returning uint8 RGB ndarray."""
    return cv2.cvtColor(imread_bgr(path), cv2.COLOR_BGR2RGB)


def imread_gray(path: str | Path) -> np.ndarray:
    """Unicode-safe read returning uint8 single-channel grayscale ndarray."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not decode grayscale image: {path}")
    return img


def decode_bytes_to_bgr(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Uploaded data is not a valid supported image.")
    return img


def decode_data_url_to_rgba(data_url: str) -> np.ndarray:
    """Decode a base64 canvas PNG data URL to uint8 RGBA array."""
    if "," in data_url:
        _, payload = data_url.split(",", 1)
    else:
        payload = data_url
    raw = base64.b64decode(payload)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not decode canvas overlay image.")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGBA)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
    return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)


def ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def ensure_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_max_dim(img: np.ndarray, max_dim: int = 768) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def encode_image_b64(img: np.ndarray, fmt: str = "png", quality: int = 92) -> str:
    """Encode BGR or grayscale uint8 image to a browser-ready data URL."""
    arr = np.clip(img, 0, 255).astype(np.uint8) if img.dtype != np.uint8 else img
    ext = ".png"
    params: list[int] = []
    mime = "image/png"
    low = fmt.lower().lstrip(".")
    if low in ("jpg", "jpeg"):
        ext = ".jpg"
        mime = "image/jpeg"
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(quality, 5, 100))]
    elif low == "webp":
        ext = ".webp"
        mime = "image/webp"
        params = [int(cv2.IMWRITE_WEBP_QUALITY), int(np.clip(quality, 5, 100))]
    ok, buf = cv2.imencode(ext, arr, params)
    if not ok:
        raise ValueError(f"Failed to encode image as {fmt}")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def encode_rgb_b64(img_rgb: np.ndarray, fmt: str = "png", quality: int = 92) -> str:
    arr = np.clip(img_rgb, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else arr
    return encode_image_b64(bgr, fmt=fmt, quality=quality)


def is_effectively_grayscale(img_bgr: np.ndarray, tol: float = 2.0) -> bool:
    if img_bgr.ndim == 2:
        return True
    b, g, r = cv2.split(img_bgr.astype(np.float32))
    diff = np.mean(np.abs(r - g)) + np.mean(np.abs(r - b)) + np.mean(np.abs(g - b))
    return float(diff / 3.0) <= tol


def bgr_to_lab_float(img_bgr: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR image to OpenCV float32 CIE LAB: L in [0,100], a/b in [-127,127]."""
    rgb_f = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return cv2.cvtColor(rgb_f, cv2.COLOR_RGB2LAB)


def lab_float_to_rgb_u8(lab_f: np.ndarray) -> np.ndarray:
    """Convert float32 CIE LAB (L in [0,100], a/b in [-127,127]) to uint8 RGB."""
    lab_clipped = np.empty_like(lab_f, dtype=np.float32)
    lab_clipped[:, :, 0] = np.clip(lab_f[:, :, 0], 0.0, 100.0)
    lab_clipped[:, :, 1] = np.clip(lab_f[:, :, 1], -127.0, 127.0)
    lab_clipped[:, :, 2] = np.clip(lab_f[:, :, 2], -127.0, 127.0)
    rgb_f = cv2.cvtColor(lab_clipped, cv2.COLOR_LAB2RGB)
    return np.clip(np.round(rgb_f * 255.0), 0, 255).astype(np.uint8)


def gray_u8_to_lab_l(gray_u8: np.ndarray) -> np.ndarray:
    """Map uint8 grayscale [0..255] accurately to sRGB CIE LAB L [0..100]."""
    rgb_f = np.repeat((gray_u8.astype(np.float32) / 255.0)[:, :, None], 3, axis=2)
    return cv2.cvtColor(rgb_f, cv2.COLOR_RGB2LAB)[:, :, 0]


def guided_filter_gray(guide: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 1e-2) -> np.ndarray:
    """He et al. (2013) O(N) edge-preserving guided filter using boxFilter.

    Args:
        guide: 2D float32 guidance image normalized to [0, 1].
        src: 2D float32 filtering input image.
        radius: Window half-width in pixels.
        eps: Regularization variance threshold.
    """
    k = (2 * int(radius) + 1, 2 * int(radius) + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    corr_i = cv2.boxFilter(guide * guide, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    corr_ip = cv2.boxFilter(guide * src, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)

    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + float(eps))
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    return mean_a * guide + mean_b


def image_metadata(img_bgr: np.ndarray, filename: str = "", file_bytes: int | None = None) -> dict:
    h, w = img_bgr.shape[:2]
    gray = ensure_gray(img_bgr)
    return {
        "filename": filename,
        "width": int(w),
        "height": int(h),
        "channels": int(1 if img_bgr.ndim == 2 else img_bgr.shape[2]),
        "dtype": str(img_bgr.dtype),
        "aspect_ratio": round(w / max(h, 1), 3),
        "pixels": int(w * h),
        "file_size_kb": round(file_bytes / 1024.0, 2) if file_bytes is not None else None,
        "is_grayscale": is_effectively_grayscale(img_bgr),
        "mean_intensity": round(float(np.mean(gray)), 2),
        "std_intensity": round(float(np.std(gray)), 2),
    }


def make_error_heatmap_b64(gt_bgr: np.ndarray, pred_bgr: np.ndarray) -> str:
    """Visualize absolute per-pixel CIE76 color error as a magma heatmap."""
    if gt_bgr.shape[:2] != pred_bgr.shape[:2]:
        pred_bgr = cv2.resize(pred_bgr, (gt_bgr.shape[1], gt_bgr.shape[0]))
    lab_gt = bgr_to_lab_float(gt_bgr)
    lab_pr = bgr_to_lab_float(pred_bgr)
    de = np.sqrt(np.sum((lab_gt - lab_pr) ** 2, axis=2))
    norm = np.clip(de / 40.0 * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    return encode_image_b64(heat, fmt="png")


def image_shape_pair(img_a: np.ndarray, img_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if img_a.shape[:2] != img_b.shape[:2]:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_LINEAR)
    return img_a, img_b
