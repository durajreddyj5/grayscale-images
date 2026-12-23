"""Combined Old Photo Restoration + Non-DL Colorization Pipeline.

Each stage can be independently toggled on/off and inspected step-by-step:
  Quality Analysis -> Denoise -> Scratch Removal -> Contrast Enhancement ->
  Sharpen -> Grayscale Restoration Preview -> Classical ML Colorization -> Final Output
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from core.colorization import ClassicalColorizationEngine
from core.image_ops import analyze_image_quality
from core.restoration import (
    apply_unsharp_mask,
    auto_levels_faded,
    detect_defect_mask,
    gray_world_white_balance,
)
from core.utils import encode_image_b64, ensure_bgr, ensure_gray


def run_combined_pipeline(
    img_bgr: np.ndarray,
    options: dict[str, Any],
    color_engine: ClassicalColorizationEngine,
    dataset_manager: Any,
    user_mask: np.ndarray | None = None,
    ref_bgr: np.ndarray | None = None,
) -> dict[str, Any]:
    t_total = time.perf_counter()
    orig = ensure_bgr(img_bgr).copy()
    work = orig.copy()
    stages: list[dict[str, Any]] = []

    stages.append({
        "id": "input",
        "title": "1. Uploaded Input",
        "enabled": True,
        "latency_ms": 0.0,
        "note": f"{orig.shape[1]}×{orig.shape[0]} input image",
        "image": encode_image_b64(orig, fmt="jpeg", quality=90),
    })

    # Stage 2: Quality Analysis
    quality = None
    if bool(options.get("stage_analyze", True)):
        t0 = time.perf_counter()
        quality = analyze_image_quality(work)
        stages.append({
            "id": "analyze",
            "title": "2. Quality Analysis",
            "enabled": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "note": f"Sharpness {quality['sharpness_score']} ({quality['sharpness_label']}), Noise σ={quality['noise_sigma']}, Contrast {quality['contrast_label']}",
            "image": None,
        })

    # Stage 3: Noise Removal
    if bool(options.get("stage_denoise", True)):
        t0 = time.perf_counter()
        method = str(options.get("denoise_method", "nlm")).lower()
        strength = float(options.get("denoise_strength", 7.0))
        if method == "median":
            mk = max(3, int(round(strength / 2.0)) | 1)
            work = cv2.medianBlur(work, min(mk, 9))
            note = f"Median blur (k={min(mk, 9)})"
        elif method == "gaussian":
            sig = max(0.4, min(3.0, strength / 5.0))
            work = cv2.GaussianBlur(work, (0, 0), sig, borderType=cv2.BORDER_REFLECT)
            note = f"Gaussian blur (σ={sig:.2f})"
        else:
            h_val = float(np.clip(strength, 1.5, 20.0))
            tw = 5 if min(work.shape[:2]) <= 256 else 7
            sw = 15 if min(work.shape[:2]) <= 256 else 21
            g_tmp = ensure_gray(work)
            if np.mean(np.abs(work[:, :, 0].astype(np.float32) - work[:, :, 2].astype(np.float32))) < 2.0:
                g_d = cv2.fastNlMeansDenoising(g_tmp, None, h=h_val, templateWindowSize=tw, searchWindowSize=sw)
                work = cv2.cvtColor(g_d, cv2.COLOR_GRAY2BGR)
            else:
                work = cv2.fastNlMeansDenoisingColored(work, None, h=h_val, hColor=h_val, templateWindowSize=tw, searchWindowSize=sw)
            note = f"Non-Local Means (h={h_val:.1f})"
        stages.append({
            "id": "denoise",
            "title": "3. Noise Removal",
            "enabled": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "note": note,
            "image": encode_image_b64(work, fmt="jpeg", quality=90),
        })
    else:
        stages.append({"id": "denoise", "title": "3. Noise Removal", "enabled": False, "latency_ms": 0.0, "note": "Skipped", "image": None})

    # Stage 4: Scratch / Defect Removal (Inpainting)
    if bool(options.get("stage_scratches", True)):
        t0 = time.perf_counter()
        sens = int(options.get("scratch_sensitivity", 40))
        mask = detect_defect_mask(work, sensitivity=sens, morph_size=9)
        if user_mask is not None and user_mask.size > 0:
            um = cv2.resize(user_mask, (work.shape[1], work.shape[0]), interpolation=cv2.INTER_NEAREST) if user_mask.shape[:2] != work.shape[:2] else user_mask
            mask = cv2.bitwise_or(mask, (um > 20).astype(np.uint8) * 255)
        n_px = int(np.count_nonzero(mask))
        if n_px > 0:
            algo = str(options.get("inpaint_method", "telea")).lower()
            flag = cv2.INPAINT_NS if algo == "ns" else cv2.INPAINT_TELEA
            work = cv2.inpaint(work, mask, int(options.get("inpaint_radius", 3)), flag)
            note = f"Inpainted {n_px} defect pixels ({algo.upper()})"
        else:
            note = "No significant scratches/dust detected"
        stages.append({
            "id": "scratches",
            "title": "4. Scratch Reduction",
            "enabled": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "note": note,
            "image": encode_image_b64(work, fmt="jpeg", quality=90),
        })
    else:
        stages.append({"id": "scratches", "title": "4. Scratch Reduction", "enabled": False, "latency_ms": 0.0, "note": "Skipped", "image": None})

    # Stage 5: Contrast Enhancement
    if bool(options.get("stage_contrast", True)):
        t0 = time.perf_counter()
        clip = float(np.clip(float(options.get("clahe_clip", 2.0)), 0.5, 6.0))
        work = gray_world_white_balance(work, strength=0.4)
        work = auto_levels_faded(work, clip_percent=0.8)
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        work = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        stages.append({
            "id": "contrast",
            "title": "5. Contrast Enhancement",
            "enabled": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "note": f"Auto-levels + CLAHE (clip={clip:.1f})",
            "image": encode_image_b64(work, fmt="jpeg", quality=90),
        })
    else:
        stages.append({"id": "contrast", "title": "5. Contrast Enhancement", "enabled": False, "latency_ms": 0.0, "note": "Skipped", "image": None})

    # Stage 6: Sharpening
    if bool(options.get("stage_sharpen", True)):
        t0 = time.perf_counter()
        amt = float(np.clip(float(options.get("sharpen_amount", 0.7)), 0.1, 2.5))
        work = apply_unsharp_mask(work, sigma=1.1, amount=amt)
        stages.append({
            "id": "sharpen",
            "title": "6. Sharpening",
            "enabled": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "note": f"Unsharp mask (amount={amt:.2f})",
            "image": encode_image_b64(work, fmt="jpeg", quality=90),
        })
    else:
        stages.append({"id": "sharpen", "title": "6. Sharpening", "enabled": False, "latency_ms": 0.0, "note": "Skipped", "image": None})

    # Stage 7: Grayscale Restoration Preview
    restored_gray = ensure_gray(work)
    if bool(options.get("stage_gray_preview", True)):
        stages.append({
            "id": "gray_preview",
            "title": "7. Grayscale Restored Preview",
            "enabled": True,
            "latency_ms": 0.5,
            "note": "Clean luminance ready for color estimation",
            "image": encode_image_b64(restored_gray, fmt="jpeg", quality=90),
        })

    # Stage 8: Non-DL Colorization
    matches = []
    final_bgr = ensure_bgr(restored_gray) if bool(options.get("stage_colorize", True)) else work
    if bool(options.get("stage_colorize", True)):
        method = str(options.get("color_method", "exemplar_knn")).lower()
        sat = float(np.clip(float(options.get("saturation", 1.1)), 0.4, 2.0))
        if method == "ridge_ml":
            final_bgr, c_ms = color_engine.predict_ridge_ml(restored_gray, saturation=sat)
            note = "Predicted via Multi-Scale Ridge Regression (Classical ML)"
        elif method == "welsh_single":
            final_bgr, m, c_ms = color_engine.predict_welsh_single(restored_gray, dataset_manager, saturation=sat)
            matches = [m]
            note = f"Welsh (2002) transfer from {m['filename']} (sim={m['similarity']})"
        elif method == "reference_transfer" and ref_bgr is not None:
            final_bgr, c_ms = color_engine.predict_reference_transfer(restored_gray, ref_bgr, saturation=sat)
            note = "Transferred from user-selected color reference"
        else:
            final_bgr, matches, c_ms = color_engine.predict_exemplar_knn(restored_gray, saturation=sat)
            note = f"Exemplar KNN + Guided Filter (top match: {matches[0]['filename'] if matches else 'n/a'})"
        stages.append({
            "id": "colorize",
            "title": "8. Non-DL Colorization",
            "enabled": True,
            "latency_ms": round(c_ms, 2),
            "note": note,
            "image": encode_image_b64(final_bgr, fmt="png"),
        })
    else:
        final_bgr = work
        stages.append({"id": "colorize", "title": "8. Non-DL Colorization", "enabled": False, "latency_ms": 0.0, "note": "Skipped (restored output only)", "image": None})

    total_ms = (time.perf_counter() - t_total) * 1000.0
    return {
        "input_image": encode_image_b64(orig, fmt="png"),
        "restored_gray_image": encode_image_b64(restored_gray, fmt="png"),
        "final_image": encode_image_b64(final_bgr, fmt="png"),
        "stages": stages,
        "quality_analysis": quality,
        "matches": matches,
        "total_ms": round(total_ms, 2),
        "disclaimer": (
            "Restoration (noise, scratches, contrast, sharpness) is distinct from colorization "
            "(classical ML plausible color prediction — not exact recovery of lost historical colors)."
        ),
    }
