"""Traditional Old Photograph Restoration module (zero deep learning).

Clearly distinguishes restoration of tonal quality, noise, scratches, blur, and fading
from AI/ML-estimated colorization — historical colors cannot be recovered exactly.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from core.metrics import shannon_entropy
from core.utils import ensure_bgr, ensure_gray


def detect_defect_mask(
    img_bgr: np.ndarray,
    sensitivity: int = 38,
    morph_size: int = 9,
    detect_bright: bool = True,
    detect_dark: bool = True,
) -> np.ndarray:
    """Automatically detect thin scratches, dust specks, and bright/dark crease lines."""
    # Detect on unblurred luminance so 1px scratches stay sharp, then filter out tiny 1-2px grain specks
    gray = ensure_gray(img_bgr)
    k = max(3, int(morph_size) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    mask = np.zeros(gray.shape, dtype=np.uint8)
    thresh = int(np.clip(sensitivity, 8, 120))

    if detect_bright:
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        _, m_bright = cv2.threshold(tophat, thresh, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_or(mask, m_bright)

    if detect_dark:
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        _, m_dark = cv2.threshold(blackhat, thresh + 8, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_or(mask, m_dark)

    # Filter connected components: reject 1-2px random noise & dense solid blobs,
    # keeping thin elongated scratches/creases (even intersecting ones) and dust spots.
    total_px = gray.size
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filtered = np.zeros_like(mask)
    max_area = max(600, int(total_px * 0.04))
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        aspect = max(bw, bh) / max(1, min(bw, bh))
        fill = area / max(1, bw * bh)
        if (6 <= area <= 45 and fill >= 0.45) or (4 <= area <= max_area and (aspect >= 2.4 or fill <= 0.28)):
            filtered[labels == lbl] = 255

    # Slight dilation so inpainting covers scratch halo edges cleanly
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.dilate(filtered, dil_k, iterations=1)


def auto_levels_faded(img_bgr: np.ndarray, clip_percent: float = 1.2) -> np.ndarray:
    """Restore faded/low-contrast photos by percentile contrast stretching + mild gray-world balance."""
    out = img_bgr.astype(np.float32)
    cp = float(np.clip(clip_percent, 0.0, 10.0))
    for c in range(3):
        ch = out[:, :, c]
        lo, hi = np.percentile(ch, [cp, 100.0 - cp])
        if hi - lo > 5.0:
            ch = (ch - lo) * (255.0 / (hi - lo))
        out[:, :, c] = np.clip(ch, 0.0, 255.0)
    return out.astype(np.uint8)


def gray_world_white_balance(img_bgr: np.ndarray, strength: float = 0.65) -> np.ndarray:
    """Correct yellowed/sepia cast on faded prints via damped gray-world scaling."""
    arr = img_bgr.astype(np.float32)
    means = [float(np.mean(arr[:, :, c])) + 1e-4 for c in range(3)]
    avg = sum(means) / 3.0
    s = float(np.clip(strength, 0.0, 1.0))
    for c in range(3):
        gain = 1.0 + s * ((avg / means[c]) - 1.0)
        gain = float(np.clip(gain, 0.65, 1.55))
        arr[:, :, c] = np.clip(arr[:, :, c] * gain, 0.0, 255.0)
    return arr.astype(np.uint8)


def apply_unsharp_mask(img_bgr: np.ndarray, sigma: float = 1.4, amount: float = 1.1) -> np.ndarray:
    s = max(0.3, float(sigma))
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), s, borderType=cv2.BORDER_REFLECT)
    sharpened = cv2.addWeighted(img_bgr, 1.0 + float(amount), blurred, -float(amount), 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_wiener_deblur(img_bgr: np.ndarray, ksize: int = 5, nsr: float = 0.04) -> np.ndarray:
    """Mild regularized FFT Gaussian deconvolution to mitigate soft focus / blur."""
    k = max(3, int(ksize) | 1)
    sigma = max(0.6, k / 3.2)
    ax = np.arange(-(k // 2), k // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    psf /= np.sum(psf)

    h, w = img_bgr.shape[:2]
    pad_psf = np.zeros((h, w), dtype=np.float32)
    pad_psf[:k, :k] = psf
    pad_psf = np.roll(pad_psf, -(k // 2), axis=0)
    pad_psf = np.roll(pad_psf, -(k // 2), axis=1)
    H = np.fft.fft2(pad_psf)
    H_conj = np.conj(H)
    denom = (np.abs(H) ** 2) + max(float(nsr), 1e-4)

    out = np.empty_like(img_bgr, dtype=np.float32)
    for c in range(3):
        G = np.fft.fft2(img_bgr[:, :, c].astype(np.float32))
        F_hat = (H_conj / denom) * G
        out[:, :, c] = np.real(np.fft.ifft2(F_hat))
    return np.clip(out, 0, 255).astype(np.uint8)


def synthesize_old_photo_damage(img_bgr: np.ndarray, mode: str = "vintage_combo") -> tuple[np.ndarray, np.ndarray]:
    """Optional utility for demos/testing: simulate faded, noisy, scratched vintage print."""
    rng = np.random.default_rng(42)
    out = ensure_bgr(img_bgr).copy().astype(np.float32)
    h, w = out.shape[:2]

    if mode in ("vintage_combo", "faded"):
        # Desaturate + sepia/yellow fade + low contrast
        gray = ensure_gray(img_bgr).astype(np.float32)
        out[:, :, 0] = gray * 0.72 + 28.0  # B
        out[:, :, 1] = gray * 0.78 + 30.0  # G
        out[:, :, 2] = gray * 0.84 + 34.0  # R

    if mode in ("vintage_combo", "noisy"):
        noise = rng.normal(0, 14.0, out.shape).astype(np.float32)
        out = out + noise
        # Salt & pepper specks
        sp = rng.random((h, w))
        out[sp < 0.004] = 245
        out[sp > 0.996] = 15

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    damage_mask = np.zeros((h, w), dtype=np.uint8)
    if mode in ("vintage_combo", "scratched"):
        # Thin vertical & diagonal scratches
        for x_frac, x_end, val in [(0.24, 0.27, 238), (0.68, 0.65, 242), (0.48, 0.56, 235)]:
            p1 = (int(w * x_frac), int(h * 0.08))
            p2 = (int(w * x_end), int(h * 0.88))
            cv2.line(out_u8, p1, p2, (val, val, val), 1)
            cv2.line(damage_mask, p1, p2, 255, 2)
        # Dust dots
        for _ in range(18):
            cx, cy = int(rng.integers(5, max(6, w - 5))), int(rng.integers(5, max(6, h - 5)))
            r = int(rng.integers(1, 3))
            cv2.circle(out_u8, (cx, cy), r, (240, 240, 240), -1)
            cv2.circle(damage_mask, (cx, cy), r + 1, 255, -1)

    if mode == "blurry":
        out_u8 = cv2.GaussianBlur(out_u8, (7, 7), 1.8)

    return out_u8, damage_mask


def restore_old_photo(
    img_bgr: np.ndarray,
    params: dict[str, Any],
    user_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run configurable traditional restoration pipeline on an old/damaged photo."""
    t0 = time.perf_counter()
    orig = ensure_bgr(img_bgr).copy()
    work = orig.copy()
    applied_steps: list[str] = []

    auto_defect = bool(params.get("auto_detect_defects", False))
    use_inpaint = bool(params.get("enable_inpaint", False))
    defect_mask = np.zeros(work.shape[:2], dtype=np.uint8)

    # 1. Defect mask construction (auto + optional user-drawn mask)
    if auto_defect:
        auto_m = detect_defect_mask(
            work,
            sensitivity=int(params.get("defect_sensitivity", 38)),
            morph_size=int(params.get("defect_morph_size", 9)),
            detect_bright=bool(params.get("detect_bright", True)),
            detect_dark=bool(params.get("detect_dark", True)),
        )
        defect_mask = cv2.bitwise_or(defect_mask, auto_m)
    if user_mask is not None and user_mask.size > 0:
        um = user_mask
        if um.shape[:2] != work.shape[:2]:
            um = cv2.resize(um, (work.shape[1], work.shape[0]), interpolation=cv2.INTER_NEAREST)
        defect_mask = cv2.bitwise_or(defect_mask, (um > 20).astype(np.uint8) * 255)

    # 2. Inpainting (before smoothing/sharpening so scratches don't ring)
    inpaint_px = int(np.count_nonzero(defect_mask))
    if use_inpaint and inpaint_px > 0:
        algo = str(params.get("inpaint_method", "telea")).lower()
        flag = cv2.INPAINT_NS if algo == "ns" else cv2.INPAINT_TELEA
        radius = int(np.clip(int(params.get("inpaint_radius", 3)), 1, 10))
        work = cv2.inpaint(work, defect_mask, radius, flag)
        applied_steps.append(f"Inpainting ({algo.upper()}, r={radius}, {inpaint_px} px)")

    # 3. Denoising stages
    if bool(params.get("enable_median", False)):
        mk = max(3, int(params.get("median_ksize", 3)) | 1)
        work = cv2.medianBlur(work, mk)
        applied_steps.append(f"Median Filter (k={mk})")

    if bool(params.get("enable_gaussian", False)):
        gs = float(params.get("gaussian_sigma", 0.9))
        work = cv2.GaussianBlur(work, (0, 0), max(0.3, gs), borderType=cv2.BORDER_REFLECT)
        applied_steps.append(f"Gaussian Denoise (σ={gs:.1f})")

    if bool(params.get("enable_nlm", False)):
        h_strength = float(np.clip(float(params.get("nlm_h", 4.5)), 1.0, 25.0))
        tw = 5 if min(work.shape[:2]) <= 256 else 7
        sw = 15 if min(work.shape[:2]) <= 256 else 21
        is_gray = np.mean(np.abs(work[:, :, 0].astype(np.float32) - work[:, :, 2].astype(np.float32))) < 2.0
        if is_gray:
            g = cv2.fastNlMeansDenoising(ensure_gray(work), None, h=h_strength, templateWindowSize=tw, searchWindowSize=sw)
            work = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        else:
            work = cv2.fastNlMeansDenoisingColored(work, None, h=h_strength, hColor=h_strength, templateWindowSize=tw, searchWindowSize=sw)
        applied_steps.append(f"Non-Local Means (h={h_strength:.1f})")

    # 4. Fade / white balance / contrast restoration
    if bool(params.get("enable_white_balance", False)):
        wb_s = float(params.get("wb_strength", 0.6))
        work = gray_world_white_balance(work, strength=wb_s)
        applied_steps.append(f"Gray-World Balance ({wb_s:.2f})")

    if bool(params.get("enable_auto_levels", False)):
        cp = float(params.get("clip_percent", 1.2))
        work = auto_levels_faded(work, clip_percent=cp)
        applied_steps.append(f"Auto-Levels Stretch ({cp:.1f}%)")

    if bool(params.get("enable_he", False)):
        ycrcb = cv2.cvtColor(work, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        work = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        applied_steps.append("Histogram Equalization (Y)")

    if bool(params.get("enable_clahe", False)):
        clip = float(np.clip(float(params.get("clahe_clip", 2.0)), 0.5, 8.0))
        tile = int(np.clip(int(params.get("clahe_tile", 8)), 2, 16))
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        work = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        applied_steps.append(f"CLAHE (clip={clip:.1f}, tile={tile})")

    # 5. Deblur & Unsharp Masking
    if bool(params.get("enable_deblur", False)):
        dk = max(3, int(params.get("deblur_ksize", 5)) | 1)
        nsr = float(params.get("deblur_nsr", 0.04))
        work = apply_wiener_deblur(work, ksize=dk, nsr=nsr)
        applied_steps.append(f"Regularized Wiener Deblur (k={dk})")

    if bool(params.get("enable_unsharp", False)):
        us_amt = float(params.get("unsharp_amount", 0.9))
        us_sig = float(params.get("unsharp_sigma", 1.2))
        work = apply_unsharp_mask(work, sigma=us_sig, amount=us_amt)
        applied_steps.append(f"Unsharp Mask (amt={us_amt:.2f}, σ={us_sig:.1f})")

    if bool(params.get("output_grayscale", False)):
        work = ensure_bgr(ensure_gray(work))
        applied_steps.append("Grayscale Output Conversion")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Compute before/after objective tonal diagnostics (NOT ground-truth recovery!)
    g_before = ensure_gray(orig)
    g_after = ensure_gray(work)
    diagnostics = {
        "before_contrast_std": round(float(np.std(g_before)), 2),
        "after_contrast_std": round(float(np.std(g_after)), 2),
        "before_entropy": round(shannon_entropy(g_before), 3),
        "after_entropy": round(shannon_entropy(g_after), 3),
        "before_sharpness": round(float(cv2.Laplacian(g_before, cv2.CV_64F).var()), 2),
        "after_sharpness": round(float(cv2.Laplacian(g_after, cv2.CV_64F).var()), 2),
        "defect_pixels": inpaint_px,
        "defect_percent": round(inpaint_px / max(1, defect_mask.size) * 100.0, 3),
    }

    return {
        "restored_bgr": work,
        "defect_mask": defect_mask,
        "applied_steps": applied_steps,
        "elapsed_ms": round(elapsed_ms, 2),
        "diagnostics": diagnostics,
        "disclaimer": (
            "Restoration enhances luminance, sharpness, noise, and physical defects using "
            "traditional image processing. Original historical colors cannot be recovered exactly."
        ),
    }
