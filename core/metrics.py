"""Objective image quality & colorization evaluation metrics."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim_fn

from core.utils import bgr_to_lab_float, ensure_bgr, ensure_gray


def _safe_ssim(a: np.ndarray, b: np.ndarray, multichannel: bool) -> float:
    h, w = a.shape[:2]
    min_dim = min(h, w)
    win = 7 if min_dim >= 7 else (min_dim if min_dim % 2 == 1 else max(3, min_dim - 1))
    if min_dim < 3:
        return 1.0
    if multichannel:
        return float(ssim_fn(a, b, data_range=255, channel_axis=-1, win_size=win))
    return float(ssim_fn(a, b, data_range=255, win_size=win))


def compute_image_metrics(
    reference: np.ndarray,
    predicted: np.ndarray,
    inference_ms: float | None = None,
) -> dict[str, Any]:
    """Compute real MAE, MSE, PSNR, SSIM, and CIE76 Delta-E between reference and predicted."""
    ref_bgr = ensure_bgr(reference)
    pred_bgr = ensure_bgr(predicted)
    if ref_bgr.shape[:2] != pred_bgr.shape[:2]:
        pred_bgr = cv2.resize(pred_bgr, (ref_bgr.shape[1], ref_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)

    ref_f = ref_bgr.astype(np.float64)
    pred_f = pred_bgr.astype(np.float64)
    diff = ref_f - pred_f

    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff * diff))
    psnr = 99.99 if mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse))
    ssim_val = _safe_ssim(ref_bgr, pred_bgr, multichannel=True)

    # Chromaticity accuracy in CIE LAB space
    lab_ref = bgr_to_lab_float(ref_bgr)
    lab_pred = bgr_to_lab_float(pred_bgr)
    ab_diff = lab_ref[:, :, 1:] - lab_pred[:, :, 1:]
    ab_mae = float(np.mean(np.abs(ab_diff)))
    ab_rmse = float(np.sqrt(np.mean(ab_diff ** 2)))
    delta_e = float(np.mean(np.sqrt(np.sum((lab_ref - lab_pred) ** 2, axis=2))))

    out: dict[str, Any] = {
        "mae": round(mae, 3),
        "mse": round(mse, 3),
        "psnr": round(psnr, 3),
        "ssim": round(ssim_val, 4),
        "delta_e": round(delta_e, 3),
        "ab_mae": round(ab_mae, 3),
        "ab_rmse": round(ab_rmse, 3),
    }
    if inference_ms is not None:
        out["inference_ms"] = round(float(inference_ms), 2)
    return out


def compute_gray_metrics(reference_gray: np.ndarray, processed_gray: np.ndarray) -> dict[str, float]:
    ref = ensure_gray(reference_gray)
    proc = ensure_gray(processed_gray)
    if ref.shape[:2] != proc.shape[:2]:
        proc = cv2.resize(proc, (ref.shape[1], ref.shape[0]))
    diff = ref.astype(np.float64) - proc.astype(np.float64)
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff * diff))
    psnr = 99.99 if mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse))
    ssim_val = _safe_ssim(ref, proc, multichannel=False)
    return {
        "mae": round(mae, 3),
        "mse": round(mse, 3),
        "psnr": round(psnr, 3),
        "ssim": round(ssim_val, 4),
    }


def shannon_entropy(gray: np.ndarray) -> float:
    g = ensure_gray(gray)
    hist = cv2.calcHist([g], [0], None, [256], [0, 256]).ravel()
    total = hist.sum()
    if total == 0:
        return 0.0
    p = hist / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))
