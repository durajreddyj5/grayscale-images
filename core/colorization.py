"""Non-deep-learning classical ML & optimization-based grayscale colorization engine.

Implements five genuine, interpretable non-DL algorithms (zero neural networks):
1. exemplar_knn       : Dataset-driven Spatial-Texture Exemplar KNN + Luminance-Weighted
                        LAB Transfer + He et al. (2013) Guided Filter.
2. ridge_ml           : Supervised scikit-learn Multi-Scale Feature Ridge Regression (LAB).
3. welsh_single       : Classic Welsh et al. (2002) Single-Best Exemplar Transfer.
4. reference_transfer : User-provided Color Reference Transfer (Welsh et al. 2002).
5. scribble_opt       : Levin, Lischinski & Weiss (SIGGRAPH 2004) Sparse Linear
                        Optimization-Based Colorization from user color scribbles.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from config import EVAL_RESULTS_PATH, EXEMPLAR_MODEL_PATH, RIDGE_MODEL_PATH, TRAINING_HISTORY_PATH
from core.utils import (
    bgr_to_lab_float,
    ensure_bgr,
    ensure_gray,
    gray_u8_to_lab_l,
    guided_filter_gray,
    lab_float_to_rgb_u8,
)

PROTOTYPE_SIZE = 32


def extract_global_descriptor(gray_u8: np.ndarray) -> np.ndarray:
    """Compact spatial + gradient + histogram luminance descriptor (260 float32 dims).

    Designed so landscapes with matching sky/horizon/ground layouts and textures
    yield high cosine similarity, while remaining fast and low-memory.
    """
    g = ensure_gray(gray_u8).astype(np.float32) / 255.0

    # 12x12 mean-centered luminance layout (144)
    l_12 = cv2.resize(g, (12, 12), interpolation=cv2.INTER_AREA)
    l_12 = (l_12 - float(np.mean(l_12))) / (float(np.std(l_12)) + 1e-4)

    # 8x8 Sobel edge/texture magnitude (64)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mag_8 = cv2.resize(mag, (8, 8), interpolation=cv2.INTER_AREA)
    mag_8 = mag_8 / (float(np.max(mag_8)) + 1e-4)

    # 6x6 vertical luminance gradient (36) - captures sky-over-land vs dark-top
    gy_6 = cv2.resize(gy, (6, 6), interpolation=cv2.INTER_AREA)
    gy_6 = gy_6 / (float(np.std(gy_6)) + 1e-4)

    # 16-bin global intensity histogram (16)
    hist = cv2.calcHist([ensure_gray(gray_u8)], [0], None, [16], [0, 256]).ravel().astype(np.float32)
    hist = hist / (float(np.sum(hist)) + 1e-6)
    hist = (hist - float(np.mean(hist))) / (float(np.std(hist)) + 1e-4)

    vec = np.concatenate([
        l_12.ravel() * 1.4,
        mag_8.ravel() * 0.75,
        gy_6.ravel() * 0.65,
        hist * 0.7,
    ]).astype(np.float32)

    norm = float(np.linalg.norm(vec))
    return vec / (norm + 1e-8)


def extract_pixel_features(gray_u8: np.ndarray, grid_size: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Compute multi-scale grayscale + spatial features for Ridge ML color prediction."""
    g_small = cv2.resize(ensure_gray(gray_u8), (grid_size, grid_size), interpolation=cv2.INTER_AREA)
    l_f = gray_u8_to_lab_l(g_small) / 100.0  # [0, 1]

    yy, xx = np.mgrid[0:grid_size, 0:grid_size].astype(np.float32)
    xn = xx / max(grid_size - 1, 1)
    yn = yy / max(grid_size - 1, 1)
    xc = np.abs(xn - 0.5) * 2.0

    # Multi-scale Gaussian means & local texture std
    m2 = cv2.GaussianBlur(l_f, (0, 0), 1.2, borderType=cv2.BORDER_REFLECT)
    m5 = cv2.GaussianBlur(l_f, (0, 0), 3.0, borderType=cv2.BORDER_REFLECT)
    m10 = cv2.GaussianBlur(l_f, (0, 0), 6.5, borderType=cv2.BORDER_REFLECT)

    s2 = np.sqrt(np.maximum(cv2.GaussianBlur((l_f - m2) ** 2, (0, 0), 1.5, borderType=cv2.BORDER_REFLECT), 0.0))
    s5 = np.sqrt(np.maximum(cv2.GaussianBlur((l_f - m5) ** 2, (0, 0), 3.5, borderType=cv2.BORDER_REFLECT), 0.0))

    gx = cv2.Sobel(l_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    lap = cv2.Laplacian(l_f, cv2.CV_32F, ksize=3)

    # Row-level summary statistics (horizon cues!)
    row_mean = np.repeat(np.mean(l_f, axis=1, keepdims=True), grid_size, axis=1)
    global_mean = np.full_like(l_f, float(np.mean(l_f)))
    global_std = np.full_like(l_f, float(np.std(l_f)))

    feats = np.stack([
        l_f, l_f * l_f,
        xn, yn, yn * yn, xc,
        m2, m5, m10,
        s2, s5,
        np.abs(gx), gy, mag, lap,
        row_mean, global_mean, global_std,
        l_f * yn,
        l_f * (1.0 - yn),
        s2 * yn,
        s2 * (1.0 - yn),
        m5 * yn,
        mag * (1.0 - yn),
        (l_f - row_mean),
        (l_f - m10),
    ], axis=-1).astype(np.float32)

    return feats, l_f


def _reconstruct_with_guided_filter(
    full_gray_u8: np.ndarray,
    ab_low: np.ndarray,
    saturation: float = 1.0,
    guided_radius: int = 8,
    guided_eps: float = 0.015,
) -> np.ndarray:
    """Upsample predicted ab map, edge-refine against full-res L, and convert LAB->BGR uint8."""
    h, w = full_gray_u8.shape[:2]
    l_full = gray_u8_to_lab_l(full_gray_u8)  # [0, 100]
    guide = (l_full / 100.0).astype(np.float32)

    ab_up_a = cv2.resize(ab_low[:, :, 0].astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    ab_up_b = cv2.resize(ab_low[:, :, 1].astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)

    if guided_radius > 0:
        r = max(2, min(int(guided_radius), max(2, min(h, w) // 6)))
        ab_up_a = guided_filter_gray(guide, ab_up_a, radius=r, eps=guided_eps)
        ab_up_b = guided_filter_gray(guide, ab_up_b, radius=r, eps=guided_eps)

    if abs(saturation - 1.0) > 1e-3:
        ab_up_a *= float(saturation)
        ab_up_b *= float(saturation)

    lab = np.stack([l_full, np.clip(ab_up_a, -127.0, 127.0), np.clip(ab_up_b, -127.0, 127.0)], axis=-1)
    rgb = lab_float_to_rgb_u8(lab)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _welsh_transfer_core(
    target_gray_u8: np.ndarray,
    ref_bgr: np.ndarray,
    sample_count: int = 2400,
    saturation: float = 1.0,
    guided_radius: int = 8,
    seed: int = 42,
) -> np.ndarray:
    """Welsh et al. (2002) swatch/luminance-neighborhood LAB color transfer."""
    t_gray = ensure_gray(target_gray_u8)
    h, w = t_gray.shape[:2]

    # Work at capped grid for fast KD-Tree matching, then edge-preserving upsample
    work_dim = 128
    scale = min(1.0, work_dim / float(max(h, w)))
    tw = max(16, int(round(w * scale)))
    th = max(16, int(round(h * scale)))
    t_work = cv2.resize(t_gray, (tw, th), interpolation=cv2.INTER_AREA)
    t_l = gray_u8_to_lab_l(t_work)

    ref_small = cv2.resize(ensure_bgr(ref_bgr), (tw, th), interpolation=cv2.INTER_AREA)
    r_lab = bgr_to_lab_float(ref_small)
    r_l = r_lab[:, :, 0]
    r_ab = r_lab[:, :, 1:]

    # Luminance remap (match reference mean & std subtly to avoid mismatched exposures)
    r_mean, r_std = float(np.mean(r_l)), float(np.std(r_l)) + 1e-4
    t_mean, t_std = float(np.mean(t_l)), float(np.std(t_l)) + 1e-4
    t_l_remapped = (t_l - t_mean) * (r_std / t_std) + r_mean
    t_l_remapped = np.clip(t_l_remapped, 0.0, 100.0)

    def _feat(l_map: np.ndarray) -> np.ndarray:
        m = cv2.GaussianBlur(l_map, (5, 5), 1.2, borderType=cv2.BORDER_REFLECT)
        var = cv2.GaussianBlur((l_map - m) ** 2, (5, 5), 1.2, borderType=cv2.BORDER_REFLECT)
        sd = np.sqrt(np.maximum(var, 0.0))
        return np.stack([l_map * 1.0, sd * 1.25], axis=-1).reshape(-1, 2)

    r_feat = _feat(r_l)
    r_ab_flat = r_ab.reshape(-1, 2)
    t_feat = _feat(t_l_remapped)

    rng = np.random.default_rng(seed)
    n_ref = r_feat.shape[0]
    if n_ref > sample_count:
        idx = rng.choice(n_ref, size=sample_count, replace=False)
        r_feat_s = r_feat[idx]
        r_ab_s = r_ab_flat[idx]
    else:
        r_feat_s = r_feat
        r_ab_s = r_ab_flat

    tree = cKDTree(r_feat_s)
    dists, nn_idx = tree.query(t_feat, k=3)
    weights = 1.0 / (dists + 1.5)
    weights = weights / np.sum(weights, axis=1, keepdims=True)
    pred_ab = np.sum(r_ab_s[nn_idx] * weights[:, :, None], axis=1).reshape(th, tw, 2)

    return _reconstruct_with_guided_filter(
        t_gray,
        pred_ab,
        saturation=saturation,
        guided_radius=guided_radius,
        guided_eps=0.015,
    )


def scribble_colorize(
    gray_u8: np.ndarray,
    scribble_rgba: np.ndarray,
    sigma_scale: float = 1.0,
    max_solve_dim: int = 160,
    guided_radius: int = 7,
) -> tuple[np.ndarray, int]:
    """Levin, Lischinski & Weiss (SIGGRAPH 2004) Optimization-Based Colorization.

    Solves a sparse luminance-weighted linear least-squares system on U (a) and V (b)
    channels using scipy.sparse.linalg.spsolve — zero deep learning.

    Returns:
        (colorized_bgr, scribble_pixel_count)
    """
    g_full = ensure_gray(gray_u8)
    h, w = g_full.shape[:2]

    # Resize scribble canvas overlay to image size if needed
    if scribble_rgba.shape[:2] != (h, w):
        scribble_rgba = cv2.resize(scribble_rgba, (w, h), interpolation=cv2.INTER_NEAREST)

    scale = min(1.0, max_solve_dim / float(max(h, w)))
    sh = max(16, int(round(h * scale)))
    sw = max(16, int(round(w * scale)))

    g_s = cv2.resize(g_full, (sw, sh), interpolation=cv2.INTER_AREA)
    # Preserve thin scribbles during downsampling with INTER_NEAREST? Use alpha-max block pool or nearest.
    sc_s = cv2.resize(scribble_rgba, (sw, sh), interpolation=cv2.INTER_AREA)
    mask = sc_s[:, :, 3] > 28
    n_scribble = int(np.sum(mask))
    if n_scribble == 0:
        raise ValueError("Please paint at least one color scribble on the image before running Optimization Colorization.")

    # Convert painted RGB scribble pixels into CIE LAB a,b targets
    sc_rgb = sc_s[:, :, :3].astype(np.float32) / 255.0
    sc_lab = cv2.cvtColor(sc_rgb, cv2.COLOR_RGB2LAB)
    target_a = sc_lab[:, :, 1]
    target_b = sc_lab[:, :, 2]

    y = (gray_u8_to_lab_l(g_s) / 100.0).astype(np.float64)
    n_pix = sh * sw

    # Build sparse matrix A for 3x3 neighborhood weights (vectorized!)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    idx_grid = np.arange(n_pix, dtype=np.int32).reshape(sh, sw)
    is_marked = mask.ravel()

    # Compute local luminance variance per pixel (Levin eq. 2)
    y_f = y.astype(np.float32)
    mean_y = cv2.boxFilter(y_f, cv2.CV_32F, (3, 3), borderType=cv2.BORDER_REFLECT)
    var_y = cv2.boxFilter((y_f - mean_y) ** 2, cv2.CV_32F, (3, 3), borderType=cv2.BORDER_REFLECT)
    sigma2 = np.maximum(var_y.astype(np.float64) * 0.6 * (float(sigma_scale) ** 2), 1e-4)

    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    raw_w_sum = np.zeros(n_pix, dtype=np.float64)
    neighbor_entries: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for dy, dx in offsets:
        y0 = max(0, -dy)
        y1 = min(sh, sh - dy)
        x0 = max(0, -dx)
        x1 = min(sw, sw - dx)

        r_idx = idx_grid[y0:y1, x0:x1].ravel()
        c_idx = idx_grid[y0 + dy : y1 + dy, x0 + dx : x1 + dx].ravel()
        # Only add neighbor weights for unmarked rows
        keep = ~is_marked[r_idx]
        r_idx = r_idx[keep]
        c_idx = c_idx[keep]
        if r_idx.size == 0:
            continue
        diff = y.ravel()[r_idx] - y.ravel()[c_idx]
        w_rs = np.exp(-(diff * diff) / (2.0 * sigma2.ravel()[r_idx]))
        w_rs = np.maximum(w_rs, 1e-6)
        np.add.at(raw_w_sum, r_idx, w_rs)
        neighbor_entries.append((r_idx, c_idx, w_rs))

    # Off-diagonal normalized negative weights
    for r_idx, c_idx, w_rs in neighbor_entries:
        norm_w = -w_rs / raw_w_sum[r_idx]
        rows.append(r_idx)
        cols.append(c_idx)
        vals.append(norm_w)

    # Diagonal entries = 1.0 for every pixel
    diag = np.arange(n_pix, dtype=np.int32)
    rows.append(diag)
    cols.append(diag)
    vals.append(np.ones(n_pix, dtype=np.float64))

    mat_a = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_pix, n_pix),
    )

    ba = np.zeros(n_pix, dtype=np.float64)
    bb = np.zeros(n_pix, dtype=np.float64)
    ba[is_marked] = target_a.ravel()[is_marked]
    bb[is_marked] = target_b.ravel()[is_marked]

    sol_a = spsolve(mat_a, ba).reshape(sh, sw).astype(np.float32)
    sol_b = spsolve(mat_a, bb).reshape(sh, sw).astype(np.float32)

    pred_ab = np.stack([sol_a, sol_b], axis=-1)
    out_bgr = _reconstruct_with_guided_filter(
        g_full, pred_ab, saturation=1.0, guided_radius=guided_radius, guided_eps=0.008
    )
    return out_bgr, n_scribble


class ClassicalColorizationEngine:
    """Manages fitted non-DL models (Exemplar KNN bank + Ridge ML regressor) cleanly."""

    def __init__(self) -> None:
        self.exemplar_loaded = False
        self.ridge_loaded = False
        self.descriptors: np.ndarray | None = None      # (N, D) float32 L2-normalized
        self.proto_l: np.ndarray | None = None          # (N, 32, 32) float32 [0..100]
        self.proto_ab: np.ndarray | None = None         # (N, 32, 32, 2) float32 [-127..127]
        self.filenames: list[str] = []
        self.exemplar_meta: dict[str, Any] = {}
        self.ridge_bundle: dict[str, Any] | None = None
        self.reload()

    def reload(self) -> None:
        # Load Exemplar KNN model
        if EXEMPLAR_MODEL_PATH.is_file():
            try:
                data = np.load(str(EXEMPLAR_MODEL_PATH), allow_pickle=False)
                self.descriptors = data["descriptors"].astype(np.float32)
                self.proto_l = data["proto_l"].astype(np.float32) * (100.0 / 255.0)
                self.proto_ab = data["proto_ab"].astype(np.float32)
                self.filenames = [str(x) for x in data["filenames"].tolist()]
                self.exemplar_meta = json.loads(str(data["metadata"].tolist())) if "metadata" in data else {}
                self.exemplar_loaded = True
            except Exception as exc:
                self.exemplar_loaded = False
                self.exemplar_meta = {"load_error": str(exc)}
        else:
            self.exemplar_loaded = False
            self.exemplar_meta = {}

        # Load Ridge ML model (pure NumPy closed-form .npz — safe, fast, zero pickle)
        if RIDGE_MODEL_PATH.is_file():
            try:
                data = np.load(str(RIDGE_MODEL_PATH), allow_pickle=False)
                meta = json.loads(str(data["metadata"].tolist())) if "metadata" in data else {}
                self.ridge_bundle = {
                    "mean": data["mean"].astype(np.float32),
                    "std": data["std"].astype(np.float32),
                    "coef": data["coef"].astype(np.float32),
                    "intercept": data["intercept"].astype(np.float32),
                    **meta,
                }
                self.ridge_loaded = True
            except Exception:
                self.ridge_loaded = False
                self.ridge_bundle = None
        else:
            self.ridge_loaded = False
            self.ridge_bundle = None

    def get_status(self) -> dict[str, Any]:
        eval_summary = None
        if EVAL_RESULTS_PATH.is_file():
            try:
                eval_summary = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8")).get("summary")
            except Exception:
                eval_summary = None

        ex_size_mb = round(EXEMPLAR_MODEL_PATH.stat().st_size / (1024 * 1024), 2) if EXEMPLAR_MODEL_PATH.is_file() else 0.0
        rg_size_mb = round(RIDGE_MODEL_PATH.stat().st_size / (1024 * 1024), 3) if RIDGE_MODEL_PATH.is_file() else 0.0

        return {
            "paradigm": "Non-Deep-Learning Classical ML & Optimization-Based DIP",
            "uses_deep_learning": False,
            "exemplar_knn": {
                "fitted": self.exemplar_loaded,
                "model_file": str(EXEMPLAR_MODEL_PATH.name),
                "size_mb": ex_size_mb,
                "train_count": len(self.filenames) if self.exemplar_loaded else 0,
                "effective_bank_with_flip": len(self.filenames) * 2 if self.exemplar_loaded else 0,
                "best_k": self.exemplar_meta.get("best_k"),
                "best_tau": self.exemplar_meta.get("best_tau"),
                "best_sigma_l": self.exemplar_meta.get("best_sigma_l"),
                "fitted_at": self.exemplar_meta.get("fitted_at"),
            },
            "ridge_ml": {
                "fitted": self.ridge_loaded,
                "model_file": str(RIDGE_MODEL_PATH.name),
                "size_mb": rg_size_mb,
                "alpha": self.ridge_bundle.get("alpha") if self.ridge_bundle else None,
                "train_images_sampled": self.ridge_bundle.get("train_images_sampled") if self.ridge_bundle else None,
                "train_pixels": self.ridge_bundle.get("train_pixels") if self.ridge_bundle else None,
            },
            "available_methods": [
                {"id": "exemplar_knn", "label": "Exemplar KNN + Guided Filter (Classical ML)", "ready": self.exemplar_loaded},
                {"id": "ridge_ml", "label": "Multi-Scale Ridge Regression (Classical ML)", "ready": self.ridge_loaded},
                {"id": "welsh_single", "label": "Single-Best Welsh Transfer (2002)", "ready": self.exemplar_loaded},
                {"id": "reference_transfer", "label": "Color Reference Transfer (Upload/Pick Ref)", "ready": True},
                {"id": "scribble_opt", "label": "Optimization Scribble Colorization (Levin 2004)", "ready": True},
            ],
            "eval_summary": eval_summary,
            "has_training_history": TRAINING_HISTORY_PATH.is_file(),
        }

    def _query_topk_with_flip(self, gray_u8: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Search both original and horizontally flipped query against training descriptors.

        Returns (indices, similarities, flipped_flags) of length k sorted descending.
        """
        assert self.descriptors is not None
        d_orig = extract_global_descriptor(gray_u8)
        d_flip = extract_global_descriptor(cv2.flip(gray_u8, 1))

        sim_o = self.descriptors @ d_orig
        sim_f = self.descriptors @ d_flip
        use_flip = sim_f > sim_o
        best_sim = np.where(use_flip, sim_f, sim_o)

        k_eff = min(int(k), len(best_sim))
        top_part = np.argpartition(best_sim, -k_eff)[-k_eff:]
        order = top_part[np.argsort(best_sim[top_part])[::-1]]
        return order, best_sim[order], use_flip[order]

    def predict_exemplar_knn(
        self,
        gray_u8: np.ndarray,
        k: int | None = None,
        tau: float | None = None,
        sigma_l: float | None = None,
        saturation: float = 1.1,
        guided_radius: int = 8,
        exclude_filename: str | None = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]], float]:
        if not self.exemplar_loaded or self.descriptors is None or self.proto_ab is None or self.proto_l is None:
            raise RuntimeError("Exemplar KNN model is not fitted yet. Run training/train_colorizer.py first.")

        t0 = time.perf_counter()
        k_use = int(k if k is not None else self.exemplar_meta.get("best_k", 15))
        tau_use = float(tau if tau is not None else self.exemplar_meta.get("best_tau", 0.08))
        sigma_use = float(sigma_l if sigma_l is not None else self.exemplar_meta.get("best_sigma_l", 22.0))

        g = ensure_gray(gray_u8)
        extra = 1 if exclude_filename else 0
        idxs, sims, flips = self._query_topk_with_flip(g, k=k_use + extra)

        if exclude_filename:
            keep = [i for i, idx in enumerate(idxs) if self.filenames[idx] != exclude_filename][:k_use]
            idxs, sims, flips = idxs[keep], sims[keep], flips[keep]

        # Global similarity softmax weights
        logits = (sims - float(np.max(sims))) / max(tau_use, 1e-3)
        w_global = np.exp(logits).astype(np.float32)
        w_global /= float(np.sum(w_global) + 1e-8)

        # Query luminance at prototype resolution (32x32)
        g_32 = cv2.resize(g, (PROTOTYPE_SIZE, PROTOTYPE_SIZE), interpolation=cv2.INTER_AREA)
        q_l32 = gray_u8_to_lab_l(g_32)

        # Per-pixel luminance-aware blending of matched exemplar ab prototypes
        num_ab = np.zeros((PROTOTYPE_SIZE, PROTOTYPE_SIZE, 2), dtype=np.float32)
        den_w = np.zeros((PROTOTYPE_SIZE, PROTOTYPE_SIZE), dtype=np.float32)
        inv_2s2 = 1.0 / (2.0 * max(sigma_use, 1.0) ** 2)

        matches_info: list[dict[str, Any]] = []
        for rank, (idx, sim, is_fl, wg) in enumerate(zip(idxs, sims, flips, w_global)):
            pl = self.proto_l[idx][:, ::-1] if is_fl else self.proto_l[idx]
            pab = self.proto_ab[idx][:, ::-1, :] if is_fl else self.proto_ab[idx]
            dl = q_l32 - pl
            w_pix = float(wg) * np.exp(-(dl * dl) * inv_2s2).astype(np.float32)
            num_ab += pab * w_pix[:, :, None]
            den_w += w_pix
            if rank < 5:
                matches_info.append({
                    "filename": self.filenames[int(idx)],
                    "similarity": round(float(sim), 4),
                    "weight": round(float(wg), 4),
                    "flipped": bool(is_fl),
                })

        pred_ab = num_ab / np.maximum(den_w[:, :, None], 1e-6)
        out_bgr = _reconstruct_with_guided_filter(
            g, pred_ab, saturation=saturation, guided_radius=guided_radius, guided_eps=0.015
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out_bgr, matches_info, elapsed_ms

    def predict_ridge_ml(
        self,
        gray_u8: np.ndarray,
        saturation: float = 1.15,
        guided_radius: int = 8,
    ) -> tuple[np.ndarray, float]:
        if not self.ridge_loaded or self.ridge_bundle is None:
            raise RuntimeError("Ridge ML colorizer is not fitted yet. Run training/train_colorizer.py first.")

        t0 = time.perf_counter()
        g = ensure_gray(gray_u8)
        grid = int(self.ridge_bundle.get("grid_size", 48))
        feats, _ = extract_pixel_features(g, grid_size=grid)
        x_flat = feats.reshape(-1, feats.shape[-1])
        x_scaled = (x_flat - self.ridge_bundle["mean"]) / self.ridge_bundle["std"]
        pred_ab = (x_scaled @ self.ridge_bundle["coef"] + self.ridge_bundle["intercept"]).reshape(grid, grid, 2).astype(np.float32)

        out_bgr = _reconstruct_with_guided_filter(
            g, pred_ab, saturation=saturation, guided_radius=guided_radius, guided_eps=0.015
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out_bgr, elapsed_ms

    def predict_welsh_single(
        self,
        gray_u8: np.ndarray,
        dataset_manager: Any,
        saturation: float = 1.0,
        guided_radius: int = 8,
        exclude_filename: str | None = None,
    ) -> tuple[np.ndarray, dict[str, Any], float]:
        if not self.exemplar_loaded or self.descriptors is None:
            raise RuntimeError("Exemplar bank is not fitted yet. Run training/train_colorizer.py first.")

        t0 = time.perf_counter()
        g = ensure_gray(gray_u8)
        extra = 2 if exclude_filename else 1
        idxs, sims, flips = self._query_topk_with_flip(g, k=extra)
        chosen_idx, chosen_sim, chosen_flip = int(idxs[0]), float(sims[0]), bool(flips[0])
        if exclude_filename and self.filenames[chosen_idx] == exclude_filename and len(idxs) > 1:
            chosen_idx, chosen_sim, chosen_flip = int(idxs[1]), float(sims[1]), bool(flips[1])

        ref_name = self.filenames[chosen_idx]
        matched_from_full_bank = True
        if hasattr(dataset_manager, "has_color_file") and not dataset_manager.has_color_file(ref_name):
            # Cloud sample mode (full Dataset/ omitted): reconstruct reference from compact
            # stored 32x32 LAB prototype so Welsh (2002) transfer still runs without raw files!
            assert self.proto_l is not None and self.proto_ab is not None
            pl = self.proto_l[chosen_idx][:, ::-1] if chosen_flip else self.proto_l[chosen_idx]
            pab = self.proto_ab[chosen_idx][:, ::-1, :] if chosen_flip else self.proto_ab[chosen_idx]
            proto_lab = np.dstack([pl, pab])
            ref_rgb = lab_float_to_rgb_u8(proto_lab)
            ref_bgr = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2BGR)
            ref_bgr = cv2.resize(ref_bgr, (150, 150), interpolation=cv2.INTER_CUBIC)
            matched_from_full_bank = False
        else:
            ref_bgr = dataset_manager.load_color_bgr(ref_name)
            if chosen_flip:
                ref_bgr = cv2.flip(ref_bgr, 1)

        out_bgr = _welsh_transfer_core(
            g, ref_bgr, sample_count=2000, saturation=saturation, guided_radius=guided_radius
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return (
            out_bgr,
            {
                "filename": ref_name,
                "similarity": round(chosen_sim, 4),
                "flipped": chosen_flip,
                "source": "full_dataset" if matched_from_full_bank else "compact_prototype",
            },
            elapsed_ms,
        )

    def predict_reference_transfer(
        self,
        gray_u8: np.ndarray,
        ref_bgr: np.ndarray,
        saturation: float = 1.0,
        guided_radius: int = 8,
    ) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        out_bgr = _welsh_transfer_core(
            gray_u8, ref_bgr, sample_count=2500, saturation=saturation, guided_radius=guided_radius
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out_bgr, elapsed_ms

    def predict_scribble(
        self,
        gray_u8: np.ndarray,
        scribble_rgba: np.ndarray,
        sigma_scale: float = 1.0,
        guided_radius: int = 7,
    ) -> tuple[np.ndarray, int, float]:
        t0 = time.perf_counter()
        out_bgr, n_px = scribble_colorize(
            gray_u8, scribble_rgba, sigma_scale=sigma_scale, guided_radius=guided_radius
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out_bgr, n_px, elapsed_ms
