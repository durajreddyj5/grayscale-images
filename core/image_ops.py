"""All 11 classical Digital Image Processing & Intelligent Analytics modules."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog
from skimage.morphology import skeletonize

from core.metrics import compute_gray_metrics, compute_image_metrics, shannon_entropy
from core.restoration import detect_defect_mask
from core.utils import encode_image_b64, ensure_bgr, ensure_gray


# ---------------------------------------------------------------------------
# 1. Image Enhancement
# ---------------------------------------------------------------------------
def process_enhancement(img_bgr: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    op = str(params.get("operation", "gamma")).lower()
    src = ensure_bgr(img_bgr)
    out = src.copy()
    note = ""

    if op == "brightness_contrast":
        alpha = float(params.get("alpha", 1.2))
        beta = float(params.get("beta", 15.0))
        out = cv2.convertScaleAbs(src, alpha=alpha, beta=beta)
        note = f"Linear transform: I' = {alpha:.2f}·I + ({beta:.1f})"
    elif op == "gamma":
        gamma = max(0.1, float(params.get("gamma", 1.0)))
        inv = 1.0 / gamma
        lut = np.array([((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(src, lut)
        note = f"Gamma correction (γ={gamma:.2f})"
    elif op == "log":
        c = float(params.get("c_scale", 1.0))
        f = src.astype(np.float32)
        scale = (255.0 / np.log1p(255.0)) * c
        out = np.clip(scale * np.log1p(f), 0, 255).astype(np.uint8)
        note = f"Logarithmic transform (scale={c:.2f})"
    elif op == "negative":
        out = 255 - src
        note = "Photographic negative (255 − I)"
    elif op == "contrast_stretch":
        low_p = float(params.get("low_pct", 2.0))
        high_p = float(params.get("high_pct", 98.0))
        out_f = src.astype(np.float32)
        for ch in range(3):
            lo, hi = np.percentile(out_f[:, :, ch], [low_p, max(low_p + 1.0, high_p)])
            if hi > lo:
                out_f[:, :, ch] = (out_f[:, :, ch] - lo) * (255.0 / (hi - lo))
        out = np.clip(out_f, 0, 255).astype(np.uint8)
        note = f"Percentile contrast stretching ({low_p:.1f}%–{high_p:.1f}%)"
    elif op == "bit_plane":
        plane = int(np.clip(int(params.get("bit_plane", 7)), 0, 7))
        g = ensure_gray(src)
        bp = ((g >> plane) & 1) * 255
        out = ensure_bgr(bp.astype(np.uint8))
        note = f"Bit-plane slice b{plane} (weight 2^{plane}={1 << plane})"
    else:
        raise ValueError(f"Unsupported enhancement operation: {op}")

    g_in, g_out = ensure_gray(src), ensure_gray(out)
    return {
        "output_image": encode_image_b64(out, fmt="png"),
        "note": note,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "stats": {
            "before_mean": round(float(np.mean(g_in)), 2),
            "after_mean": round(float(np.mean(g_out)), 2),
            "before_std": round(float(np.std(g_in)), 2),
            "after_std": round(float(np.std(g_out)), 2),
            "before_entropy": round(shannon_entropy(g_in), 3),
            "after_entropy": round(shannon_entropy(g_out), 3),
        },
    }


# ---------------------------------------------------------------------------
# 2. Histogram Analysis
# ---------------------------------------------------------------------------
def _hist_arrays(img_bgr: np.ndarray) -> dict[str, Any]:
    g = ensure_gray(img_bgr)
    hg = cv2.calcHist([g], [0], None, [256], [0, 256]).ravel().astype(int)
    cdf = np.cumsum(hg) / max(1, int(hg.sum()))
    hb = cv2.calcHist([img_bgr], [0], None, [256], [0, 256]).ravel().astype(int)
    hgr = cv2.calcHist([img_bgr], [1], None, [256], [0, 256]).ravel().astype(int)
    hr = cv2.calcHist([img_bgr], [2], None, [256], [0, 256]).ravel().astype(int)
    return {
        "gray": hg.tolist(),
        "cdf": [round(float(x), 4) for x in cdf],
        "r": hr.tolist(),
        "g": hgr.tolist(),
        "b": hb.tolist(),
        "mean": round(float(np.mean(g)), 2),
        "std": round(float(np.std(g)), 2),
        "median": round(float(np.median(g)), 2),
        "min": int(np.min(g)),
        "max": int(np.max(g)),
        "entropy": round(shannon_entropy(g), 3),
    }


def process_histogram(img_bgr: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    op = str(params.get("operation", "clahe")).lower()
    src = ensure_bgr(img_bgr)
    out = src.copy()

    if op == "analyze":
        note = "Original grayscale & RGB histogram with cumulative distribution (CDF)"
    elif op == "equalize":
        ycrcb = cv2.cvtColor(src, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        note = "Global Histogram Equalization applied on luminance (Y) channel"
    elif op == "clahe":
        clip = float(np.clip(float(params.get("clip_limit", 2.5)), 0.5, 10.0))
        tile = int(np.clip(int(params.get("tile_size", 8)), 2, 16))
        lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        note = f"CLAHE applied on CIE LAB L channel (clip={clip:.1f}, grid={tile}×{tile})"
    elif op == "rgb_equalize":
        b, g, r = cv2.split(src)
        out = cv2.merge([cv2.equalizeHist(b), cv2.equalizeHist(g), cv2.equalizeHist(r)])
        note = "Independent per-channel RGB Histogram Equalization"
    else:
        raise ValueError(f"Unsupported histogram operation: {op}")

    return {
        "output_image": encode_image_b64(out, fmt="png"),
        "note": note,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "before_hist": _hist_arrays(src),
        "after_hist": _hist_arrays(out),
    }


# ---------------------------------------------------------------------------
# 3. Filtering (Denoising + Optional Noise Simulation)
# ---------------------------------------------------------------------------
def process_filtering(img_bgr: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    src = ensure_bgr(img_bgr)
    noise_type = str(params.get("add_noise", "none")).lower()
    noise_amount = float(params.get("noise_amount", 18.0))
    noisy = src.copy()

    if noise_type != "none":
        rng = np.random.default_rng(7)
        if noise_type == "gaussian":
            n = rng.normal(0, noise_amount, src.shape).astype(np.float32)
            noisy = np.clip(src.astype(np.float32) + n, 0, 255).astype(np.uint8)
        elif noise_type == "salt_pepper":
            prob = float(np.clip(noise_amount / 250.0, 0.005, 0.2))
            mask = rng.random(src.shape[:2])
            noisy[mask < prob / 2] = 0
            noisy[mask > 1.0 - prob / 2] = 255
        elif noise_type == "speckle":
            n = rng.normal(0, noise_amount / 100.0, src.shape).astype(np.float32)
            noisy = np.clip(src.astype(np.float32) * (1.0 + n), 0, 255).astype(np.uint8)

    flt = str(params.get("filter", "gaussian")).lower()
    k = max(3, int(params.get("ksize", 5)) | 1)
    sigma = float(params.get("sigma", 1.4))

    if flt == "mean":
        out = cv2.blur(noisy, (k, k))
        note = f"Mean (Box) Filter ({k}×{k})"
    elif flt == "gaussian":
        out = cv2.GaussianBlur(noisy, (k, k), max(0.3, sigma))
        note = f"Gaussian Filter ({k}×{k}, σ={sigma:.1f})"
    elif flt == "median":
        out = cv2.medianBlur(noisy, min(k, 15))
        note = f"Median Filter ({min(k, 15)}×{min(k, 15)})"
    elif flt == "bilateral":
        d = min(k * 2 + 1, 15)
        sc = float(params.get("sigma_color", 60.0))
        ss = float(params.get("sigma_space", 60.0))
        out = cv2.bilateralFilter(noisy, d, sc, ss)
        note = f"Bilateral Edge-Preserving Filter (d={d}, σc={sc:.0f}, σs={ss:.0f})"
    elif flt == "nlm":
        h_val = float(np.clip(float(params.get("nlm_h", 10.0)), 1.0, 25.0))
        out = cv2.fastNlMeansDenoisingColored(noisy, None, h_val, h_val, 7, 21)
        note = f"Non-Local Means Denoising (h={h_val:.1f})"
    else:
        raise ValueError(f"Unsupported filter: {flt}")

    metrics_vs_clean = compute_image_metrics(src, out)
    noisy_vs_clean = compute_image_metrics(src, noisy) if noise_type != "none" else None
    return {
        "input_used_image": encode_image_b64(noisy, fmt="png"),
        "output_image": encode_image_b64(out, fmt="png"),
        "note": note,
        "noise_added": noise_type,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "metrics": metrics_vs_clean,
        "noisy_metrics": noisy_vs_clean,
    }


# ---------------------------------------------------------------------------
# 4. Sharpening
# ---------------------------------------------------------------------------
def process_sharpening(img_bgr: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    src = ensure_bgr(img_bgr)
    op = str(params.get("operation", "unsharp")).lower()
    amt = float(params.get("amount", 1.2))
    sigma = max(0.3, float(params.get("sigma", 1.2)))

    if op == "unsharp":
        blur = cv2.GaussianBlur(src, (0, 0), sigma)
        out = cv2.addWeighted(src, 1.0 + amt, blur, -amt, 0)
        note = f"Unsharp Masking (amount={amt:.2f}, σ={sigma:.1f})"
    elif op == "highboost":
        k_boost = max(1.0, 1.0 + amt)
        blur = cv2.GaussianBlur(src, (0, 0), sigma)
        mask = src.astype(np.float32) - blur.astype(np.float32)
        out = np.clip(src.astype(np.float32) + k_boost * mask, 0, 255).astype(np.uint8)
        note = f"High-Boost Filtering (A={k_boost:.2f}, σ={sigma:.1f})"
    elif op == "laplacian":
        lap = cv2.Laplacian(src.astype(np.float32), cv2.CV_32F, ksize=3)
        out = np.clip(src.astype(np.float32) - amt * 0.45 * lap, 0, 255).astype(np.uint8)
        note = f"Laplacian Second-Derivative Sharpening (gain={amt * 0.45:.2f})"
    elif op == "sobel_boost":
        g = ensure_gray(src).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        mag = mag / (float(np.max(mag)) + 1e-4) * 55.0 * amt
        out = np.clip(src.astype(np.float32) + mag[:, :, None], 0, 255).astype(np.uint8)
        note = f"Sobel Gradient Enhancement (amount={amt:.2f})"
    else:
        raise ValueError(f"Unsupported sharpening operation: {op}")

    s_before = float(cv2.Laplacian(ensure_gray(src), cv2.CV_64F).var())
    s_after = float(cv2.Laplacian(ensure_gray(out), cv2.CV_64F).var())
    return {
        "output_image": encode_image_b64(out, fmt="png"),
        "note": note,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "stats": {
            "sharpness_before": round(s_before, 2),
            "sharpness_after": round(s_after, 2),
            "gain_ratio": round(s_after / max(s_before, 1e-3), 2),
        },
    }


# ---------------------------------------------------------------------------
# 5. Frequency Analysis (2D FFT)
# ---------------------------------------------------------------------------
def process_frequency(img_bgr: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    gray = ensure_gray(img_bgr).astype(np.float32)
    h, w = gray.shape

    ftype = str(params.get("filter_type", "none")).lower()
    d0 = max(2.0, float(params.get("cutoff", 40.0)))
    d1 = max(d0 + 4.0, float(params.get("cutoff_high", 90.0)))
    order = max(1, int(params.get("order", 2)))

    fshift = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.abs(fshift)
    phase = np.angle(fshift)

    yy, xx = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.float32)

    if ftype == "ideal_lpf":
        H = (dist <= d0).astype(np.float32)
        note = f"Ideal Low-Pass Filter (D0={d0:.0f})"
    elif ftype == "ideal_hpf":
        H = (dist >= d0).astype(np.float32)
        note = f"Ideal High-Pass Filter (D0={d0:.0f})"
    elif ftype == "gaussian_lpf":
        H = np.exp(-(dist ** 2) / (2.0 * d0 * d0))
        note = f"Gaussian Low-Pass Filter (D0={d0:.0f})"
    elif ftype == "gaussian_hpf":
        H = 1.0 - np.exp(-(dist ** 2) / (2.0 * d0 * d0))
        note = f"Gaussian High-Pass Filter (D0={d0:.0f})"
    elif ftype == "butterworth_lpf":
        H = 1.0 / (1.0 + (dist / d0) ** (2 * order))
        note = f"Butterworth Low-Pass Filter (D0={d0:.0f}, n={order})"
    elif ftype == "butterworth_hpf":
        H = 1.0 / (1.0 + (d0 / np.maximum(dist, 1e-4)) ** (2 * order))
        note = f"Butterworth High-Pass Filter (D0={d0:.0f}, n={order})"
    elif ftype == "bandpass":
        H = ((dist >= d0) & (dist <= d1)).astype(np.float32)
        note = f"Ideal Band-Pass Filter ({d0:.0f}–{d1:.0f})"
    else:
        H = np.ones((h, w), dtype=np.float32)
        note = "2D FFT Log-Magnitude & Phase Spectrum (unfiltered)"

    filtered_shift = fshift * H
    recon = np.real(np.fft.ifft2(np.fft.ifftshift(filtered_shift)))
    if "hpf" in ftype or ftype == "bandpass":
        recon_u8 = cv2.normalize(recon, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    else:
        recon_u8 = np.clip(recon, 0, 255).astype(np.uint8)

    spec_in = np.log1p(mag)
    spec_in_u8 = cv2.normalize(spec_in, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    spec_in_color = cv2.applyColorMap(spec_in_u8, cv2.COLORMAP_VIRIDIS)

    spec_flt = np.log1p(np.abs(filtered_shift))
    spec_flt_u8 = cv2.normalize(spec_flt, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    spec_flt_color = cv2.applyColorMap(spec_flt_u8, cv2.COLORMAP_VIRIDIS)

    phase_u8 = cv2.normalize(phase, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Radial energy profile (32 bins)
    max_r = float(np.sqrt(cy * cy + cx * cx))
    bins = np.linspace(0, max_r, 33)
    radial_profile = []
    for b_i in range(32):
        ring = (dist >= bins[b_i]) & (dist < bins[b_i + 1])
        radial_profile.append(round(float(np.mean(np.log1p(mag[ring]))) if np.any(ring) else 0.0, 3))

    total_e = float(np.sum(mag * mag)) + 1e-8
    kept_e = float(np.sum(np.abs(filtered_shift) ** 2))

    return {
        "spectrum_image": encode_image_b64(spec_in_color, fmt="png"),
        "filtered_spectrum_image": encode_image_b64(spec_flt_color, fmt="png"),
        "phase_image": encode_image_b64(phase_u8, fmt="png"),
        "output_image": encode_image_b64(recon_u8, fmt="png"),
        "radial_profile": radial_profile,
        "energy_retained_pct": round(kept_e / total_e * 100.0, 2),
        "note": note,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "metrics": compute_gray_metrics(ensure_gray(img_bgr), recon_u8),
    }


# ---------------------------------------------------------------------------
# 6. Compression
# ---------------------------------------------------------------------------
def process_compression(img_bgr: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    src = ensure_bgr(img_bgr)
    method = str(params.get("method", "jpeg")).lower()
    quality = int(np.clip(int(params.get("quality", 50)), 5, 100))
    svd_rank = int(np.clip(int(params.get("svd_rank", 30)), 1, min(src.shape[:2])))

    raw_bytes = int(src.size)  # uncompressed 24-bit BGR bytes
    _, png_base = cv2.imencode(".png", src)
    png_bytes = len(png_base)

    if method == "jpeg":
        _, buf = cv2.imencode(".jpg", src, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        comp_bytes = len(buf)
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        note = f"JPEG Lossy DCT Compression (Q={quality})"
        out_fmt = "jpg"
    elif method == "webp":
        _, buf = cv2.imencode(".webp", src, [int(cv2.IMWRITE_WEBP_QUALITY), quality])
        comp_bytes = len(buf)
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        note = f"WebP Lossy Compression (Q={quality})"
        out_fmt = "webp"
    elif method == "png":
        level = int(np.clip(round((100 - quality) / 11.0), 0, 9))
        _, buf = cv2.imencode(".png", src, [int(cv2.IMWRITE_PNG_COMPRESSION), level])
        comp_bytes = len(buf)
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        note = f"PNG Lossless DEFLATE Compression (level={level})"
        out_fmt = "png"
    elif method == "svd":
        h, w = src.shape[:2]
        k = min(svd_rank, h, w)
        recon = np.empty_like(src, dtype=np.float32)
        for c in range(3):
            u, s, vt = np.linalg.svd(src[:, :, c].astype(np.float32), full_matrices=False)
            recon[:, :, c] = (u[:, :k] * s[:k]) @ vt[:k, :]
        dec = np.clip(recon, 0, 255).astype(np.uint8)
        # Theoretical float32 storage of truncated SVD factors (ratio vs raw pixels)
        comp_bytes = int(k * (h + w + 1) * 3)
        note = f"SVD Low-Rank Matrix Approximation (rank k={k})"
        out_fmt = "png"
    else:
        raise ValueError(f"Unsupported compression method: {method}")

    metrics = compute_image_metrics(src, dec)
    ratio = raw_bytes / max(1, comp_bytes)
    bpp = (comp_bytes * 8.0) / max(1, src.shape[0] * src.shape[1])

    # JPEG quality curve for chart
    sweep = []
    for q in [10, 25, 40, 55, 70, 85, 95]:
        _, bq = cv2.imencode(".jpg", src, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        dq = cv2.imdecode(bq, cv2.IMREAD_COLOR)
        mq = compute_image_metrics(src, dq)
        sweep.append({
            "quality": q,
            "size_kb": round(len(bq) / 1024.0, 2),
            "psnr": mq["psnr"],
            "ssim": mq["ssim"],
        })

    return {
        "output_image": encode_image_b64(dec, fmt="png" if method == "svd" else out_fmt, quality=quality),
        "note": note,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "stats": {
            "raw_kb": round(raw_bytes / 1024.0, 2),
            "png_kb": round(png_bytes / 1024.0, 2),
            "compressed_kb": round(comp_bytes / 1024.0, 2),
            "compression_ratio": round(ratio, 2),
            "space_saving_pct": round((1.0 - comp_bytes / max(1, raw_bytes)) * 100.0, 2),
            "bpp": round(bpp, 3),
        },
        "metrics": metrics,
        "jpeg_curve": sweep,
    }


# ---------------------------------------------------------------------------
# 7. Segmentation
# ---------------------------------------------------------------------------
def process_segmentation(img_bgr: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    src = ensure_bgr(img_bgr)
    gray = ensure_gray(src)
    method = str(params.get("method", "otsu")).lower()
    stats: dict[str, Any] = {}

    if method == "global":
        th = int(np.clip(int(params.get("threshold", 127)), 0, 255))
        _, mask = cv2.threshold(gray, th, 255, cv2.THRESH_BINARY)
        out = ensure_bgr(mask)
        fg = float(np.count_nonzero(mask)) / mask.size * 100.0
        stats = {"threshold": th, "foreground_pct": round(fg, 2)}
        note = f"Global Binary Thresholding (T={th})"
    elif method == "otsu":
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        th, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out = ensure_bgr(mask)
        n_cc, _, _, _ = cv2.connectedComponentsWithStats(mask)
        stats = {"otsu_threshold": round(float(th), 1), "foreground_pct": round(float(np.count_nonzero(mask)) / mask.size * 100.0, 2), "regions": int(n_cc - 1)}
        note = f"Otsu Automatic Thresholding (T*={th:.1f})"
    elif method == "adaptive_mean":
        bs = max(3, int(params.get("block_size", 11)) | 1)
        c_val = float(params.get("c_val", 2.0))
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, bs, c_val)
        out = ensure_bgr(mask)
        stats = {"block_size": bs, "foreground_pct": round(float(np.count_nonzero(mask)) / mask.size * 100.0, 2)}
        note = f"Adaptive Mean Thresholding (block={bs}, C={c_val:.1f})"
    elif method == "adaptive_gaussian":
        bs = max(3, int(params.get("block_size", 11)) | 1)
        c_val = float(params.get("c_val", 2.0))
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, c_val)
        out = ensure_bgr(mask)
        stats = {"block_size": bs, "foreground_pct": round(float(np.count_nonzero(mask)) / mask.size * 100.0, 2)}
        note = f"Adaptive Gaussian Thresholding (block={bs}, C={c_val:.1f})"
    elif method == "kmeans":
        k = int(np.clip(int(params.get("k", 5)), 2, 12))
        z = src.reshape((-1, 3)).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
        _, labels, centers = cv2.kmeans(z, k, None, crit, 4, cv2.KMEANS_PP_CENTERS)
        centers = np.uint8(centers)
        out = centers[labels.flatten()].reshape(src.shape)
        counts = np.bincount(labels.flatten(), minlength=k)
        palette = [
            {"hex": "#{:02x}{:02x}{:02x}".format(int(c[2]), int(c[1]), int(c[0])), "pct": round(float(cnt) / len(labels) * 100.0, 1)}
            for c, cnt in sorted(zip(centers, counts), key=lambda x: -x[1])
        ]
        stats = {"clusters": k, "palette": palette}
        note = f"K-Means Color Segmentation (K={k})"
    elif method == "watershed":
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist, 0.45 * float(dist.max() + 1e-6), 255, 0)
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        n_markers, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        ws = cv2.watershed(src.copy(), markers)
        out = src.copy()
        out[ws == -1] = [0, 80, 255]
        stats = {"regions": max(0, int(n_markers - 1)), "boundary_pixels": int(np.sum(ws == -1))}
        note = f"Marker-Controlled Watershed ({max(0, int(n_markers - 1))} regions)"
    else:
        raise ValueError(f"Unsupported segmentation method: {method}")

    return {
        "output_image": encode_image_b64(out, fmt="png"),
        "note": note,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# 8. Edge Detection
# ---------------------------------------------------------------------------
def process_edge_detection(img_bgr: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    gray = ensure_gray(img_bgr)
    method = str(params.get("method", "canny")).lower()

    if method == "canny":
        t1 = int(params.get("low_threshold", 60))
        t2 = int(params.get("high_threshold", 150))
        edges = cv2.Canny(gray, min(t1, t2), max(t1 + 1, t2))
        note = f"Canny Edge Detector (T1={min(t1, t2)}, T2={max(t1 + 1, t2)})"
    elif method == "sobel":
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edges = cv2.normalize(np.sqrt(gx * gx + gy * gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        note = "Sobel Gradient Magnitude (3×3)"
    elif method == "prewitt":
        kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
        ky = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
        gx = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kx)
        gy = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, ky)
        edges = cv2.normalize(np.sqrt(gx * gx + gy * gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        note = "Prewitt Compass Gradient (3×3)"
    elif method == "scharr":
        gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
        edges = cv2.normalize(np.sqrt(gx * gx + gy * gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        note = "Scharr Rotationally Balanced Gradient"
    elif method == "roberts":
        kx = np.array([[1, 0], [0, -1]], dtype=np.float32)
        ky = np.array([[0, 1], [-1, 0]], dtype=np.float32)
        gx = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kx)
        gy = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, ky)
        edges = cv2.normalize(np.sqrt(gx * gx + gy * gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        note = "Roberts Cross Gradient (2×2)"
    elif method == "log":
        blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
        lap = cv2.Laplacian(blur, cv2.CV_32F, ksize=3)
        edges = cv2.normalize(np.abs(lap), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        note = "Laplacian of Gaussian (LoG, σ=1.2)"
    else:
        raise ValueError(f"Unsupported edge detector: {method}")

    edge_px = int(np.sum(edges > 32))
    return {
        "output_image": encode_image_b64(ensure_bgr(edges), fmt="png"),
        "note": note,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "stats": {
            "edge_density_pct": round(edge_px / max(1, edges.size) * 100.0, 2),
            "edge_pixels": edge_px,
            "mean_gradient": round(float(np.mean(edges)), 2),
        },
    }


# ---------------------------------------------------------------------------
# 9. Morphological Operations
# ---------------------------------------------------------------------------
def process_morphology(img_bgr: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    op = str(params.get("operation", "opening")).lower()
    shape_name = str(params.get("kernel_shape", "rect")).lower()
    k = max(3, int(params.get("ksize", 5)) | 1)
    iters = max(1, min(8, int(params.get("iterations", 1))))
    binarize = bool(params.get("binarize", False))

    shape_map = {
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    kernel = cv2.getStructuringElement(shape_map.get(shape_name, cv2.MORPH_RECT), (k, k))
    work = ensure_gray(img_bgr)
    if binarize or op == "skeleton":
        _, work = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if op == "erode":
        out = cv2.erode(work, kernel, iterations=iters)
    elif op == "dilate":
        out = cv2.dilate(work, kernel, iterations=iters)
    elif op == "opening":
        out = cv2.morphologyEx(work, cv2.MORPH_OPEN, kernel, iterations=iters)
    elif op == "closing":
        out = cv2.morphologyEx(work, cv2.MORPH_CLOSE, kernel, iterations=iters)
    elif op == "gradient":
        out = cv2.morphologyEx(work, cv2.MORPH_GRADIENT, kernel)
    elif op == "tophat":
        out = cv2.morphologyEx(work, cv2.MORPH_TOPHAT, kernel)
    elif op == "blackhat":
        out = cv2.morphologyEx(work, cv2.MORPH_BLACKHAT, kernel)
    elif op == "skeleton":
        skel = skeletonize(work > 0)
        out = (skel.astype(np.uint8) * 255)
    else:
        raise ValueError(f"Unsupported morphology op: {op}")

    return {
        "output_image": encode_image_b64(ensure_bgr(out), fmt="png"),
        "note": f"Morphological {op.title()} ({shape_name}, {k}×{k}, iter={iters}{', Otsu binary' if binarize or op=='skeleton' else ''})",
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "stats": {
            "white_pixel_pct": round(float(np.count_nonzero(out > 127)) / out.size * 100.0, 2),
            "mean_intensity": round(float(np.mean(out)), 2),
        },
    }


# ---------------------------------------------------------------------------
# 10. Feature Extraction
# ---------------------------------------------------------------------------
def process_features(img_bgr: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    src = ensure_bgr(img_bgr)
    gray = ensure_gray(src)
    mode = str(params.get("mode", "all")).lower()

    vis = src.copy()
    details: dict[str, Any] = {}

    if mode in ("hog", "all"):
        resized_g = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
        vec, hog_img = hog(
            resized_g,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            visualize=True,
            feature_vector=True,
        )
        hog_u8 = cv2.normalize(hog_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        hog_vis = cv2.applyColorMap(hog_u8, cv2.COLORMAP_INFERNO)
        details["hog"] = {
            "vector_length": int(len(vec)),
            "mean": round(float(np.mean(vec)), 4),
            "max": round(float(np.max(vec)), 4),
            "visualization": encode_image_b64(hog_vis, fmt="png"),
        }
        if mode == "hog":
            vis = hog_vis

    if mode in ("harris", "all"):
        gf = np.float32(gray)
        dst = cv2.cornerHarris(gf, 2, 3, 0.04)
        dst_d = cv2.dilate(dst, None)
        thresh = 0.02 * float(dst_d.max() + 1e-6)
        pts = np.argwhere(dst_d > thresh)
        details["harris_corners"] = int(len(pts))
        if mode in ("harris", "all"):
            for y, x in pts[:400]:
                cv2.circle(vis, (int(x), int(y)), 2, (0, 230, 180), -1)

    if mode == "shitomasi":
        corners = cv2.goodFeaturesToTrack(gray, maxCorners=200, qualityLevel=0.02, minDistance=8)
        count = 0 if corners is None else len(corners)
        if corners is not None:
            for c in corners:
                x, y = c.ravel()
                cv2.circle(vis, (int(x), int(y)), 3, (0, 195, 255), -1)
        details["shi_tomasi_corners"] = int(count)

    if mode in ("orb", "all"):
        orb = cv2.ORB_create(nfeatures=250)
        kps = orb.detect(gray, None)
        details["orb_keypoints"] = len(kps)
        if mode == "orb":
            vis = cv2.drawKeypoints(src, kps, None, color=(56, 224, 160), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # GLCM texture features (quantized to 32 gray levels for speed)
    q_gray = (gray // 8).astype(np.uint8)
    glcm = graycomatrix(q_gray, distances=[1], angles=[0, np.pi / 4, np.pi / 2], levels=32, symmetric=True, normed=True)
    details["glcm"] = {
        "contrast": round(float(np.mean(graycoprops(glcm, "contrast"))), 3),
        "dissimilarity": round(float(np.mean(graycoprops(glcm, "dissimilarity"))), 3),
        "homogeneity": round(float(np.mean(graycoprops(glcm, "homogeneity"))), 4),
        "energy": round(float(np.mean(graycoprops(glcm, "energy"))), 4),
        "correlation": round(float(np.mean(graycoprops(glcm, "correlation"))), 4),
    }

    # Hu shape moments
    moments = cv2.moments(gray)
    hu = cv2.HuMoments(moments).ravel()
    hu_log = [-np.sign(h) * np.log10(abs(h) + 1e-30) for h in hu]
    details["hu_moments_log"] = [round(float(x), 3) for x in hu_log]

    # Color moments + K-Means dominant palette
    z = src.reshape((-1, 3)).astype(np.float32)
    sample = z[:: max(1, len(z) // 6000)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 18, 1.0)
    _, lbls, ctrs = cv2.kmeans(sample, 5, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    cnts = np.bincount(lbls.flatten(), minlength=5)
    details["dominant_palette"] = [
        {"hex": "#{:02x}{:02x}{:02x}".format(int(c[2]), int(c[1]), int(c[0])), "pct": round(float(cnt) / len(lbls) * 100.0, 1)}
        for c, cnt in sorted(zip(ctrs.astype(np.uint8), cnts), key=lambda x: -x[1])
    ]
    details["entropy"] = round(shannon_entropy(gray), 3)

    return {
        "output_image": encode_image_b64(vis, fmt="png"),
        "note": f"Feature Extraction ({mode.upper()}) — GLCM, Hu Moments, Palette & Keypoints",
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "features": details,
    }


# ---------------------------------------------------------------------------
# 11. Intelligent Analytics (Automated Quality Assessment)
# ---------------------------------------------------------------------------
def _estimate_noise_sigma_immerkaer(gray: np.ndarray) -> float:
    """Fast Immerkær (1996) Laplacian-kernel noise standard deviation estimator."""
    g = gray.astype(np.float64)
    h, w = g.shape
    if h < 5 or w < 5:
        return 0.0
    m = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(g, cv2.CV_64F, m)[1:-1, 1:-1]
    sigma = np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2))
    return float(sigma)


def analyze_image_quality(img_bgr: np.ndarray) -> dict[str, Any]:
    src = ensure_bgr(img_bgr)
    gray = ensure_gray(src)
    h, w = gray.shape

    mean_l = float(np.mean(gray))
    std_l = float(np.std(gray))
    p2, p98 = np.percentile(gray, [2, 98])
    dyn_range = float(p98 - p2)
    entropy = shannon_entropy(gray)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    noise_sigma = _estimate_noise_sigma_immerkaer(gray)

    hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    is_bw = mean_sat < 10.0

    # Color cast check (LAB a/b offset)
    lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_off = float(np.mean(lab[:, :, 1]) - 128.0)
    b_off = float(np.mean(lab[:, :, 2]) - 128.0)
    cast = "Neutral"
    if not is_bw and max(abs(a_off), abs(b_off)) > 6.5:
        if b_off > 6.5:
            cast = "Warm / Yellowed (possible sepia fade)"
        elif b_off < -6.5:
            cast = "Cool / Blue tint"
        elif a_off > 6.5:
            cast = "Magenta / Red cast"
        else:
            cast = "Green tint"

    # Defect/scratch heuristic
    mask = detect_defect_mask(src, sensitivity=42, morph_size=9)
    defect_pct = float(np.count_nonzero(mask)) / max(1, mask.size) * 100.0

    # Labels
    sharp_lbl = "Very Blurry" if sharpness < 50 else ("Soft" if sharpness < 140 else ("Sharp" if sharpness < 450 else "Very Sharp"))
    contrast_lbl = "Low / Faded" if std_l < 36 else ("Moderate" if std_l < 62 else "High")
    exp_lbl = "Underexposed" if mean_l < 75 else ("Overexposed" if mean_l > 185 else "Well Exposed")
    noise_lbl = "Clean" if noise_sigma < 3.0 else ("Mild Grain" if noise_sigma < 7.5 else "Noisy")

    # Composite quality score [0..100]
    q_sharp = min(35.0, (sharpness / 300.0) * 35.0)
    q_contrast = min(25.0, (std_l / 65.0) * 25.0)
    q_noise = max(0.0, 25.0 - noise_sigma * 2.2)
    q_exp = max(0.0, 15.0 - abs(mean_l - 125.0) * 0.14)
    overall = int(np.clip(round(q_sharp + q_contrast + q_noise + q_exp), 10, 100))

    recommendations = []
    if noise_sigma >= 5.0:
        recommendations.append({"module": "Old Photo Restoration / Filtering", "action": "Apply Non-Local Means or Median denoising", "priority": "High"})
    if defect_pct >= 0.08:
        recommendations.append({"module": "Old Photo Restoration", "action": f"Enable Scratch Inpainting ({defect_pct:.2f}% candidate defects)", "priority": "High"})
    if std_l < 42 or dyn_range < 145:
        recommendations.append({"module": "Histogram / Enhancement", "action": "Apply Auto-Levels + CLAHE to restore faded contrast", "priority": "High"})
    if sharpness < 140:
        recommendations.append({"module": "Sharpening / Restoration", "action": "Apply mild Unsharp Masking (amount 0.7–1.2)", "priority": "Medium"})
    if is_bw:
        recommendations.append({"module": "AI Image Colorization", "action": "Grayscale image detected — try Exemplar KNN or Levin Scribble colorization", "priority": "Info"})
    if not recommendations:
        recommendations.append({"module": "Ready", "action": "Image quality looks balanced. Try Feature Extraction or Frequency Analysis.", "priority": "Info"})

    return {
        "resolution": f"{w}×{h}",
        "overall_score": overall,
        "mean_brightness": round(mean_l, 2),
        "exposure_label": exp_lbl,
        "contrast_std": round(std_l, 2),
        "contrast_label": contrast_lbl,
        "dynamic_range": round(dyn_range, 1),
        "entropy": round(entropy, 3),
        "sharpness_score": round(sharpness, 2),
        "sharpness_label": sharp_lbl,
        "noise_sigma": round(noise_sigma, 2),
        "noise_label": noise_lbl,
        "mean_saturation": round(mean_sat, 2),
        "is_monochrome": is_bw,
        "color_cast": cast,
        "defect_estimate_pct": round(defect_pct, 3),
        "recommendations": recommendations,
    }
