"""Fit non-deep-learning colorization models on the 80% train split,
tune hyperparameters on the 10% validation split, and evaluate strictly
on the unseen 10% test split (zero data leakage).

Outputs:
  models/exemplar_colorizer.npz   (Spatial-Texture descriptor + 32x32 LAB prototype bank)
  models/ridge_colorizer.pkl      (scikit-learn StandardScaler + Ridge multi-scale regressor)
  models/training_history.json    (Real validation hyperparameter sweep curves)
  models/evaluation_results.json  (Real unseen test-split metrics across all methods)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    BASE_DIR,
    EVAL_RESULTS_PATH,
    EXEMPLAR_MODEL_PATH,
    MODELS_DIR,
    RIDGE_MODEL_PATH,
    SPLITS_JSON_PATH,
    TRAINING_HISTORY_PATH,
)
from core.colorization import (
    PROTOTYPE_SIZE,
    ClassicalColorizationEngine,
    extract_global_descriptor,
    extract_pixel_features,
)
from core.metrics import compute_image_metrics
from core.utils import bgr_to_lab_float, ensure_gray, gray_u8_to_lab_l, imread_bgr, lab_float_to_rgb_u8


def build_exemplar_bank(color_dir: Path, train_files: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = time.time()
    n = len(train_files)
    descriptors = np.empty((n, 260), dtype=np.float32)
    proto_l = np.empty((n, PROTOTYPE_SIZE, PROTOTYPE_SIZE), dtype=np.uint8)
    proto_ab = np.empty((n, PROTOTYPE_SIZE, PROTOTYPE_SIZE, 2), dtype=np.int8)

    for i, fname in enumerate(train_files):
        bgr = imread_bgr(color_dir / fname)
        gray = ensure_gray(bgr)
        descriptors[i] = extract_global_descriptor(gray)

        small = cv2.resize(bgr, (PROTOTYPE_SIZE, PROTOTYPE_SIZE), interpolation=cv2.INTER_AREA)
        lab = bgr_to_lab_float(small)
        proto_l[i] = np.clip(np.round(lab[:, :, 0] * (255.0 / 100.0)), 0, 255).astype(np.uint8)
        proto_ab[i] = np.clip(np.round(lab[:, :, 1:]), -127, 127).astype(np.int8)

        if (i + 1) % 1000 == 0 or (i + 1) == n:
            print(f"  [Exemplar Bank] {i+1}/{n} ({time.time()-t0:.1f}s)")

    return descriptors, proto_l, proto_ab


def tune_exemplar_on_val(
    color_dir: Path,
    val_files: list[str],
    descriptors: np.ndarray,
    proto_l_u8: np.ndarray,
    proto_ab_i8: np.ndarray,
    max_val_eval: int = 240,
) -> tuple[dict, list[dict]]:
    """Grid-search (K, tau, sigma_L) on validation split using MAE/PSNR on ab/RGB."""
    print(f"  [Validation Sweep] Tuning on {min(len(val_files), max_val_eval)} val images...")
    rng = np.random.default_rng(42)
    subset = sorted(rng.choice(val_files, size=min(len(val_files), max_val_eval), replace=False).tolist())

    proto_l = proto_l_u8.astype(np.float32) * (100.0 / 255.0)
    proto_ab = proto_ab_i8.astype(np.float32)

    # Precompute queries + top-60 neighbors once for fast exact sweep
    k_max = 45
    cached = []
    for fname in subset:
        bgr = imread_bgr(color_dir / fname)
        gray = ensure_gray(bgr)
        d_o = extract_global_descriptor(gray)
        d_f = extract_global_descriptor(cv2.flip(gray, 1))
        sim_o = descriptors @ d_o
        sim_f = descriptors @ d_f
        use_f = sim_f > sim_o
        bs = np.where(use_f, sim_f, sim_o)
        part = np.argpartition(bs, -k_max)[-k_max:]
        order = part[np.argsort(bs[part])[::-1]]

        g32 = cv2.resize(gray, (PROTOTYPE_SIZE, PROTOTYPE_SIZE), interpolation=cv2.INTER_AREA)
        q_l32 = gray_u8_to_lab_l(g32)
        gt32 = bgr_to_lab_float(cv2.resize(bgr, (PROTOTYPE_SIZE, PROTOTYPE_SIZE), interpolation=cv2.INTER_AREA))[:, :, 1:]
        cached.append((order, bs[order], use_f[order], q_l32, gt32))

    grid_k = [5, 10, 15, 25, 35, 45]
    grid_tau = [0.05, 0.08, 0.14]
    grid_sigma = [16.0, 24.0, 38.0]

    sweep_results = []
    best_cfg = {"k": 15, "tau": 0.08, "sigma_l": 24.0, "val_ab_mae": 999.0}

    for k in grid_k:
        for tau in grid_tau:
            for sigma_l in grid_sigma:
                inv_2s2 = 1.0 / (2.0 * sigma_l * sigma_l)
                errs = []
                sq_errs = []
                for order, sims, flips, q_l32, gt32 in cached:
                    idx_k = order[:k]
                    s_k = sims[:k]
                    fl_k = flips[:k]
                    logits = (s_k - float(np.max(s_k))) / tau
                    wg = np.exp(logits).astype(np.float32)
                    wg /= float(np.sum(wg) + 1e-8)

                    num = np.zeros((PROTOTYPE_SIZE, PROTOTYPE_SIZE, 2), dtype=np.float32)
                    den = np.zeros((PROTOTYPE_SIZE, PROTOTYPE_SIZE), dtype=np.float32)
                    for idx, is_fl, w_i in zip(idx_k, fl_k, wg):
                        pl = proto_l[idx][:, ::-1] if is_fl else proto_l[idx]
                        pab = proto_ab[idx][:, ::-1, :] if is_fl else proto_ab[idx]
                        dl = q_l32 - pl
                        wp = float(w_i) * np.exp(-(dl * dl) * inv_2s2).astype(np.float32)
                        num += pab * wp[:, :, None]
                        den += wp
                    pred = num / np.maximum(den[:, :, None], 1e-6)
                    diff = pred - gt32
                    errs.append(float(np.mean(np.abs(diff))))
                    sq_errs.append(float(np.mean(diff * diff)))

                mean_mae = round(float(np.mean(errs)), 4)
                mean_rmse = round(float(np.sqrt(np.mean(sq_errs))), 4)
                row = {"k": k, "tau": tau, "sigma_l": sigma_l, "val_ab_mae": mean_mae, "val_ab_rmse": mean_rmse}
                sweep_results.append(row)
                if mean_mae < best_cfg["val_ab_mae"]:
                    best_cfg = dict(row)

    print(f"  [Best Exemplar Val Config] K={best_cfg['k']}, tau={best_cfg['tau']}, sigma_L={best_cfg['sigma_l']}, val_ab_MAE={best_cfg['val_ab_mae']}")
    return best_cfg, sweep_results


def fit_ridge_model(
    color_dir: Path,
    train_files: list[str],
    val_files: list[str],
    n_train_images: int = 900,
    pixels_per_image: int = 400,
    grid_size: int = 48,
) -> tuple[dict, list[dict]]:
    t0 = time.time()
    rng = np.random.default_rng(42)
    train_sub = rng.choice(train_files, size=min(len(train_files), n_train_images), replace=False).tolist()
    val_sub = rng.choice(val_files, size=min(len(val_files), 200), replace=False).tolist()

    xs, ys = [], []
    for fname in train_sub:
        bgr = imread_bgr(color_dir / fname)
        gray = ensure_gray(bgr)
        feats, _ = extract_pixel_features(gray, grid_size=grid_size)
        lab_ab = bgr_to_lab_float(cv2.resize(bgr, (grid_size, grid_size), interpolation=cv2.INTER_AREA))[:, :, 1:]
        flat_f = feats.reshape(-1, feats.shape[-1])
        flat_y = lab_ab.reshape(-1, 2)
        pick = rng.choice(flat_f.shape[0], size=min(pixels_per_image, flat_f.shape[0]), replace=False)
        xs.append(flat_f[pick])
        ys.append(flat_y[pick])

    X_train = np.vstack(xs)
    Y_train = np.vstack(ys)

    vxs, vys = [], []
    for fname in val_sub:
        bgr = imread_bgr(color_dir / fname)
        gray = ensure_gray(bgr)
        feats, _ = extract_pixel_features(gray, grid_size=grid_size)
        lab_ab = bgr_to_lab_float(cv2.resize(bgr, (grid_size, grid_size), interpolation=cv2.INTER_AREA))[:, :, 1:]
        vxs.append(feats.reshape(-1, feats.shape[-1])[::4])
        vys.append(lab_ab.reshape(-1, 2)[::4])

    X_val = np.vstack(vxs)
    Y_val = np.vstack(vys)

    # Exact closed-form Standardization + Ridge Regression in NumPy:
    # min ||X_s W + b - Y||_2^2 + alpha * ||W||_F^2
    mean = X_train.mean(axis=0).astype(np.float64)
    std = np.maximum(X_train.std(axis=0).astype(np.float64), 1e-6)
    X_train_s = (X_train.astype(np.float64) - mean) / std
    X_val_s = (X_val.astype(np.float64) - mean) / std
    Y_tr = Y_train.astype(np.float64)
    Y_va = Y_val.astype(np.float64)
    intercept = Y_tr.mean(axis=0)
    Y_tr_c = Y_tr - intercept

    XtX = X_train_s.T @ X_train_s
    XtY = X_train_s.T @ Y_tr_c
    eye = np.eye(XtX.shape[0], dtype=np.float64)

    alphas = [1.0, 10.0, 100.0, 500.0, 2000.0, 8000.0, 25000.0]
    curve = []
    best_alpha = 1000.0
    best_val_mae = 999.0
    best_coef = None

    for alpha in alphas:
        coef = np.linalg.solve(XtX + alpha * eye, XtY)
        pred_tr = X_train_s @ coef + intercept
        pred_va = X_val_s @ coef + intercept
        tr_mae = float(np.mean(np.abs(pred_tr - Y_tr)))
        va_mae = float(np.mean(np.abs(pred_va - Y_va)))
        va_rmse = float(np.sqrt(np.mean((pred_va - Y_va) ** 2)))
        curve.append({
            "alpha": alpha,
            "train_ab_mae": round(tr_mae, 4),
            "val_ab_mae": round(va_mae, 4),
            "val_ab_rmse": round(va_rmse, 4),
        })
        if va_mae < best_val_mae:
            best_val_mae = va_mae
            best_alpha = alpha
            best_coef = coef

    assert best_coef is not None
    print(f"  [Ridge ML] Best alpha={best_alpha}, val_ab_MAE={best_val_mae:.4f} ({time.time()-t0:.1f}s)")
    bundle = {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "coef": best_coef.astype(np.float32),
        "intercept": intercept.astype(np.float32),
        "meta": {
            "alpha": best_alpha,
            "grid_size": grid_size,
            "train_images_sampled": len(train_sub),
            "train_pixels": int(X_train.shape[0]),
            "val_ab_mae": round(best_val_mae, 4),
            "fitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    return bundle, curve


def evaluate_on_test_split(color_dir: Path, test_files: list[str], engine: ClassicalColorizationEngine) -> dict:
    """Evaluate strictly unseen test split (ALL 713 images for fast methods, 150 sample for Welsh KD-Tree)."""
    print(f"  [Test Evaluation] Evaluating {len(test_files)} unseen test images...")
    t0 = time.time()

    methods = ["zero_chroma_baseline", "ridge_ml", "exemplar_knn"]
    records: dict[str, list[dict]] = {m: [] for m in methods}
    welsh_records: list[dict] = []

    class _MiniDM:
        def load_color_bgr(self, fname: str) -> np.ndarray:
            return imread_bgr(color_dir / fname)

    mini_dm = _MiniDM()
    sample_gallery = []

    for i, fname in enumerate(test_files):
        gt_bgr = imread_bgr(color_dir / fname)
        gray = ensure_gray(gt_bgr)

        # Zero-chroma grayscale baseline (a=0, b=0)
        zb0 = time.perf_counter()
        l_full = gray_u8_to_lab_l(gray)
        z_lab = np.stack([l_full, np.zeros_like(l_full), np.zeros_like(l_full)], axis=-1)
        z_bgr = cv2.cvtColor(lab_float_to_rgb_u8(z_lab), cv2.COLOR_RGB2BGR)
        z_ms = (time.perf_counter() - zb0) * 1000.0
        records["zero_chroma_baseline"].append(compute_image_metrics(gt_bgr, z_bgr, z_ms))

        # Ridge ML
        r_bgr, r_ms = engine.predict_ridge_ml(gray, saturation=1.0, guided_radius=6)
        records["ridge_ml"].append(compute_image_metrics(gt_bgr, r_bgr, r_ms))

        # Exemplar KNN + Guided Filter (primary non-DL model)
        e_bgr, matches, e_ms = engine.predict_exemplar_knn(gray, saturation=1.0, guided_radius=6)
        e_m = compute_image_metrics(gt_bgr, e_bgr, e_ms)
        records["exemplar_knn"].append(e_m)

        # Welsh single-best on first 180 unseen test images (keeps total eval crisp & fast)
        if i < 180:
            w_bgr, _, w_ms = engine.predict_welsh_single(gray, mini_dm, saturation=1.0, guided_radius=6)
            welsh_records.append(compute_image_metrics(gt_bgr, w_bgr, w_ms))

        if len(sample_gallery) < 36:
            sample_gallery.append({
                "filename": fname,
                "exemplar_knn": e_m,
                "top_match": matches[0]["filename"] if matches else None,
                "top_similarity": matches[0]["similarity"] if matches else None,
            })

    records["welsh_single"] = welsh_records

    def _agg(rows: list[dict], eval_count: int) -> dict:
        keys = ["mae", "mse", "psnr", "ssim", "delta_e", "ab_mae", "ab_rmse", "inference_ms"]
        return {
            "count": eval_count,
            **{k: round(float(np.mean([r[k] for r in rows])), 3 if k != "ssim" else 4) for k in keys},
        }

    summary = {m: _agg(rows, len(rows)) for m, rows in records.items()}
    print(f"  [Test Eval Done in {time.time()-t0:.1f}s]")
    for m, s in summary.items():
        print(f"    {m:22s} | MAE={s['mae']:6.3f} | MSE={s['mse']:7.2f} | PSNR={s['psnr']:6.2f} dB | SSIM={s['ssim']:.4f} | ΔE={s['delta_e']:5.2f} | {s['inference_ms']:5.1f} ms")

    return {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_split_total": len(test_files),
        "uses_deep_learning": False,
        "summary": summary,
        "sample_results": sample_gallery,
        "notes": (
            "All metrics are computed strictly on the held-out unseen 10% test split "
            "(zero overlap with training exemplars or Ridge regression pixels). "
            "Single-best Welsh transfer evaluated on a 180-image deterministic subset of the test split."
        ),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS_JSON_PATH.read_text(encoding="utf-8"))
    color_dir = BASE_DIR / splits["color_dir"]
    train_files = splits["train"]
    val_files = splits["val"]
    test_files = splits["test"]

    print(f"Fitting classical ML colorizers on {len(train_files)} train / {len(val_files)} val / {len(test_files)} test (zero DL)")
    desc, proto_l, proto_ab = build_exemplar_bank(color_dir, train_files)
    best_cfg, ex_sweep = tune_exemplar_on_val(color_dir, val_files, desc, proto_l, proto_ab)

    meta = {
        "paradigm": "Non-DL Spatial-Texture Exemplar KNN + Guided Filter",
        "train_count": len(train_files),
        "best_k": int(best_cfg["k"]),
        "best_tau": float(best_cfg["tau"]),
        "best_sigma_l": float(best_cfg["sigma_l"]),
        "val_ab_mae": float(best_cfg["val_ab_mae"]),
        "val_ab_rmse": float(best_cfg["val_ab_rmse"]),
        "prototype_size": PROTOTYPE_SIZE,
        "fitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    np.savez_compressed(
        str(EXEMPLAR_MODEL_PATH),
        descriptors=desc,
        proto_l=proto_l,
        proto_ab=proto_ab,
        filenames=np.array(train_files),
        metadata=np.array(json.dumps(meta)),
    )
    print(f"Saved {EXEMPLAR_MODEL_PATH.name} ({EXEMPLAR_MODEL_PATH.stat().st_size / (1024*1024):.2f} MB)")

    ridge_bundle, ridge_curve = fit_ridge_model(color_dir, train_files, val_files)
    np.savez_compressed(
        str(RIDGE_MODEL_PATH),
        mean=ridge_bundle["mean"],
        std=ridge_bundle["std"],
        coef=ridge_bundle["coef"],
        intercept=ridge_bundle["intercept"],
        metadata=np.array(json.dumps(ridge_bundle["meta"])),
    )
    print(f"Saved {RIDGE_MODEL_PATH.name} ({RIDGE_MODEL_PATH.stat().st_size / 1024:.1f} KB)")

    history = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "uses_deep_learning": False,
        "exemplar_best": best_cfg,
        "exemplar_sweep": ex_sweep,
        "ridge_best_alpha": ridge_bundle["meta"]["alpha"],
        "ridge_sweep": ridge_curve,
    }
    TRAINING_HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")

    engine = ClassicalColorizationEngine()
    eval_res = evaluate_on_test_split(color_dir, test_files, engine)
    EVAL_RESULTS_PATH.write_text(json.dumps(eval_res, indent=2), encoding="utf-8")
    print(f"Saved evaluation results to {EVAL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
