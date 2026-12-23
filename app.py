"""Integrated Flask backend for the AI-Based Intelligent Image Processing,
Restoration & Colorization System (DSC4019 Mini-Project — Duraj Reddy).

Pure non-deep-learning classical DIP, statistical ML & optimization stack:
OpenCV + NumPy + SciPy + scikit-image + Pillow + Flask.
"""

from __future__ import annotations

import json
import mimetypes
import re
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

import config
from core.colorization import ClassicalColorizationEngine
from core.dataset_manager import DatasetManager
from core.image_ops import (
    analyze_image_quality,
    process_compression,
    process_edge_detection,
    process_enhancement,
    process_features,
    process_filtering,
    process_frequency,
    process_histogram,
    process_morphology,
    process_segmentation,
    process_sharpening,
)
from core.metrics import compute_image_metrics
from core.pipeline import run_combined_pipeline
from core.restoration import restore_old_photo, synthesize_old_photo_damage
from core.utils import (
    decode_bytes_to_bgr,
    decode_data_url_to_rgba,
    encode_image_b64,
    ensure_bgr,
    ensure_gray,
    gray_u8_to_lab_l,
    image_metadata,
    imread_bgr,
    lab_float_to_rgb_u8,
    make_error_heatmap_b64,
    resize_max_dim,
)

app = Flask(__name__)
app.config["SECRET_KEY"] = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
config.DATA_DIR.mkdir(parents=True, exist_ok=True)

dataset_mgr = DatasetManager()
color_engine = ClassicalColorizationEngine()

IMAGE_ID_RE = re.compile(r"^[a-f0-9]{16}$")


def _cleanup_old_uploads() -> None:
    files = sorted(
        (p for p in config.UPLOADS_DIR.glob("*") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
    )
    excess = len(files) - config.MAX_UPLOAD_CACHE_FILES
    for p in files[: max(0, excess)]:
        try:
            p.unlink()
        except OSError:
            pass


def _save_upload_image(img_bgr: np.ndarray, orig_name: str = "upload.png") -> tuple[str, Path]:
    _cleanup_old_uploads()
    image_id = uuid.uuid4().hex[:16]
    out_path = config.UPLOADS_DIR / f"{image_id}.png"
    ok, buf = cv2.imencode(".png", resize_max_dim(ensure_bgr(img_bgr), config.MAX_WORKING_DIM))
    if not ok:
        raise ValueError("Failed to persist uploaded image.")
    buf.tofile(str(out_path))
    meta_path = config.UPLOADS_DIR / f"{image_id}.json"
    meta_path.write_text(json.dumps({"original_name": Path(orig_name).name}), encoding="utf-8")
    return image_id, out_path


def _load_source_image(payload: dict[str, Any] | None = None) -> tuple[np.ndarray, str, str]:
    """Load working BGR image from multipart file, cached image_id, or read-only Dataset filename.

    Returns (img_bgr, source_label, source_kind) where source_kind is 'upload' or 'dataset'.
    """
    if request.files and "file" in request.files and request.files["file"].filename:
        f = request.files["file"]
        ext = Path(f.filename).suffix.lower()
        if ext not in config.ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file format: {ext}")
        raw = f.read()
        bgr = resize_max_dim(decode_bytes_to_bgr(raw), config.MAX_WORKING_DIM)
        return bgr, Path(f.filename).name, "upload"

    data = payload if payload is not None else (request.get_json(silent=True) or {})
    ds_name = str(data.get("dataset_filename") or "").strip()
    if ds_name:
        bgr = dataset_mgr.load_color_bgr(ds_name)
        return bgr, ds_name, "dataset"

    image_id = str(data.get("image_id") or "").strip()
    if image_id:
        if not IMAGE_ID_RE.match(image_id):
            raise ValueError("Invalid image identifier.")
        img_path = config.UPLOADS_DIR / f"{image_id}.png"
        if not img_path.is_file():
            raise FileNotFoundError("Session image expired or not found. Please re-upload or select a dataset sample.")
        bgr = imread_bgr(img_path)
        meta_path = config.UPLOADS_DIR / f"{image_id}.json"
        name = image_id
        if meta_path.is_file():
            try:
                name = json.loads(meta_path.read_text(encoding="utf-8")).get("original_name", image_id)
            except Exception:
                pass
        return bgr, name, "upload"

    # Fallback: parse inline data URL if provided
    inline_url = str(data.get("image_data_url") or "").strip()
    if inline_url.startswith("data:image/"):
        rgba = decode_data_url_to_rgba(inline_url)
        bgr = resize_max_dim(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR), config.MAX_WORKING_DIM)
        return bgr, "canvas_image.png", "upload"

    raise ValueError("No image provided. Upload an image or select one from the Dataset Gallery first.")


def _parse_request_params() -> dict[str, Any]:
    if request.content_type and "multipart/form-data" in request.content_type:
        raw_params = request.form.get("params", "{}")
        try:
            d = json.loads(raw_params)
        except Exception:
            d = {}
        for k, v in request.form.items():
            if k != "params" and k not in d:
                d[k] = v
        return d
    return request.get_json(silent=True) or {}


def _error_response(exc: Exception, status: int = 400):
    return jsonify({"ok": False, "error": str(exc)}), status


@app.errorhandler(413)
def handle_file_too_large(_err):
    return jsonify({"ok": False, "error": f"File exceeds maximum size of {config.MAX_CONTENT_LENGTH // (1024*1024)} MB."}), 413


# ---------------------------------------------------------------------------
# Pages & Health
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", meta=config.PROJECT_META)


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "dataset_ready": dataset_mgr.is_ready(),
        "exemplar_model_loaded": color_engine.exemplar_loaded,
        "ridge_model_loaded": color_engine.ridge_loaded,
        "uses_deep_learning": False,
    })


# ---------------------------------------------------------------------------
# Overview & Dataset Gallery (Strictly Read-Only on Dataset/)
# ---------------------------------------------------------------------------
@app.route("/api/overview")
def api_overview():
    return jsonify({
        "ok": True,
        "project": config.PROJECT_META,
        "dataset": dataset_mgr.get_summary(),
        "models": color_engine.get_status(),
    })


@app.route("/api/dataset/summary")
def api_dataset_summary():
    return jsonify({"ok": True, "summary": dataset_mgr.get_summary()})


@app.route("/api/dataset/list")
def api_dataset_list():
    split = request.args.get("split", "test")
    page = int(request.args.get("page", "1") or 1)
    page_size = int(request.args.get("page_size", "24") or 24)
    search = request.args.get("search", "")
    return jsonify({"ok": True, **dataset_mgr.list_images(split=split, page=page, page_size=page_size, search=search)})


@app.route("/api/dataset/image/<path:filename>")
def api_dataset_image(filename: str):
    kind = request.args.get("kind", "color").lower()
    try:
        if kind == "gray":
            gp = dataset_mgr.get_gray_path(filename)
            if gp is not None:
                return send_file(str(gp), mimetype=mimetypes.guess_type(str(gp))[0] or "image/jpeg")
            # Dynamically generate grayscale if paired gray file does not exist
            gray = dataset_mgr.load_gray(filename, dynamic=True)
            ok, buf = cv2.imencode(".jpg", gray, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok:
                raise ValueError("Failed to encode dynamic grayscale image.")
            from io import BytesIO
            return send_file(BytesIO(buf.tobytes()), mimetype="image/jpeg")
        if kind == "dyn_gray":
            gray = dataset_mgr.load_gray(filename, dynamic=True)
            ok, buf = cv2.imencode(".jpg", gray, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            from io import BytesIO
            return send_file(BytesIO(buf.tobytes()), mimetype="image/jpeg")
        cp = dataset_mgr.get_color_path(filename)
        return send_file(str(cp), mimetype=mimetypes.guess_type(str(cp))[0] or "image/jpeg")
    except (ValueError, FileNotFoundError) as exc:
        return _error_response(exc, 404)


# ---------------------------------------------------------------------------
# Upload & Working Image Management
# ---------------------------------------------------------------------------
@app.route("/api/upload", methods=["POST"])
def api_upload():
    try:
        f = request.files.get("file")
        if not f or not f.filename:
            raise ValueError("Please choose an image file to upload.")
        ext = Path(f.filename).suffix.lower()
        if ext not in config.ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported format '{ext}'. Allowed: {', '.join(sorted(config.ALLOWED_EXTENSIONS))}")
        raw = f.read()
        bgr = decode_bytes_to_bgr(raw)
        bgr_work = resize_max_dim(bgr, config.MAX_WORKING_DIM)
        image_id, _ = _save_upload_image(bgr_work, orig_name=f.filename)
        meta = image_metadata(bgr_work, filename=Path(f.filename).name, file_bytes=len(raw))
        meta["original_resolution"] = f"{bgr.shape[1]}×{bgr.shape[0]}"
        quality = analyze_image_quality(bgr_work)
        return jsonify({
            "ok": True,
            "image_id": image_id,
            "source_kind": "upload",
            "preview_url": encode_image_b64(bgr_work, fmt="png"),
            "gray_preview_url": encode_image_b64(ensure_gray(bgr_work), fmt="png"),
            "metadata": meta,
            "quality": quality,
        })
    except Exception as exc:
        return _error_response(exc, 400)


@app.route("/api/select_dataset", methods=["POST"])
def api_select_dataset():
    try:
        data = request.get_json(silent=True) or {}
        fname = str(data.get("filename") or "").strip()
        bgr = dataset_mgr.load_color_bgr(fname)
        meta = image_metadata(bgr, filename=fname, file_bytes=dataset_mgr.get_color_path(fname).stat().st_size)
        meta["split"] = dataset_mgr.get_split_of(fname)
        quality = analyze_image_quality(bgr)
        return jsonify({
            "ok": True,
            "dataset_filename": fname,
            "source_kind": "dataset",
            "split": meta["split"],
            "preview_url": encode_image_b64(bgr, fmt="png"),
            "gray_preview_url": encode_image_b64(ensure_gray(bgr), fmt="png"),
            "metadata": meta,
            "quality": quality,
        })
    except Exception as exc:
        return _error_response(exc, 400)


# ---------------------------------------------------------------------------
# All 11 Classical DIP Modules
# ---------------------------------------------------------------------------
DIP_HANDLERS = {
    "enhancement": process_enhancement,
    "histogram": process_histogram,
    "filtering": process_filtering,
    "sharpening": process_sharpening,
    "frequency": process_frequency,
    "compression": process_compression,
    "segmentation": process_segmentation,
    "edges": process_edge_detection,
    "morphology": process_morphology,
    "features": process_features,
}


@app.route("/api/dip/<module>", methods=["POST"])
def api_dip(module: str):
    try:
        params = _parse_request_params()
        bgr, name, kind = _load_source_image(params)
        if module == "analytics":
            t0 = time.perf_counter()
            qa = analyze_image_quality(bgr)
            return jsonify({
                "ok": True,
                "module": module,
                "source_name": name,
                "source_kind": kind,
                "input_image": encode_image_b64(bgr, fmt="png"),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "analytics": qa,
            })
        handler = DIP_HANDLERS.get(module)
        if handler is None:
            return _error_response(ValueError(f"Unknown DIP module: {module}"), 404)
        res = handler(bgr, params)
        res.update({
            "ok": True,
            "module": module,
            "source_name": name,
            "source_kind": kind,
            "input_image": res.get("input_used_image") or encode_image_b64(bgr, fmt="png"),
        })
        return jsonify(res)
    except Exception as exc:
        return _error_response(exc, 400)


# ---------------------------------------------------------------------------
# Module A: Non-DL Image Colorization
# ---------------------------------------------------------------------------
@app.route("/api/colorize", methods=["POST"])
def api_colorize():
    try:
        params = _parse_request_params()
        src_bgr, name, kind = _load_source_image(params)
        method = str(params.get("method", "exemplar_knn")).lower()
        saturation = float(np.clip(float(params.get("saturation", 1.1)), 0.2, 2.2))
        guided_radius = int(np.clip(int(params.get("guided_radius", 8)), 0, 20))
        k_val = int(params["k"]) if params.get("k") else None
        sigma_l = float(params["sigma_l"]) if params.get("sigma_l") else None

        # Determine if we have ground-truth color image (dataset sample OR uploaded color photo)
        src_meta = image_metadata(src_bgr)
        has_gt = (kind == "dataset") or (not src_meta["is_grayscale"])
        gt_bgr = src_bgr if has_gt else None

        # Dynamically generate grayscale input (preserving original color as ground truth!)
        gray_u8 = ensure_gray(src_bgr)
        exclude_fn = name if kind == "dataset" else None

        matches = []
        extra_info: dict[str, Any] = {}

        if method == "exemplar_knn":
            pred_bgr, matches, ms = color_engine.predict_exemplar_knn(
                gray_u8,
                k=k_val,
                sigma_l=sigma_l,
                saturation=saturation,
                guided_radius=guided_radius,
                exclude_filename=exclude_fn,
            )
            method_label = "Exemplar KNN + Luminance-Weighted LAB + Guided Filter"
        elif method == "ridge_ml":
            pred_bgr, ms = color_engine.predict_ridge_ml(
                gray_u8, saturation=saturation, guided_radius=guided_radius
            )
            method_label = "Multi-Scale Ridge Regression (Classical ML)"
        elif method == "welsh_single":
            pred_bgr, m, ms = color_engine.predict_welsh_single(
                gray_u8,
                dataset_mgr,
                saturation=saturation,
                guided_radius=guided_radius,
                exclude_filename=exclude_fn,
            )
            matches = [m]
            method_label = "Welsh et al. (2002) Single-Best Exemplar Transfer"
        elif method == "reference_transfer":
            ref_bgr = None
            if request.files and "ref_file" in request.files and request.files["ref_file"].filename:
                ref_bgr = resize_max_dim(decode_bytes_to_bgr(request.files["ref_file"].read()), 384)
            elif params.get("ref_dataset_filename"):
                ref_bgr = dataset_mgr.load_color_bgr(str(params["ref_dataset_filename"]).strip())
            elif params.get("ref_image_data_url"):
                rgba = decode_data_url_to_rgba(str(params["ref_image_data_url"]))
                ref_bgr = resize_max_dim(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR), 384)
            if ref_bgr is None:
                raise ValueError("Please upload or pick a color reference image for Reference Transfer.")
            pred_bgr, ms = color_engine.predict_reference_transfer(
                gray_u8, ref_bgr, saturation=saturation, guided_radius=guided_radius
            )
            extra_info["reference_preview"] = encode_image_b64(resize_max_dim(ref_bgr, 200), fmt="jpeg", quality=85)
            method_label = "User-Guided Reference Color Transfer (Welsh 2002)"
        elif method == "scribble_opt":
            sc_url = str(params.get("scribble_data_url") or "")
            if not sc_url.startswith("data:image/"):
                raise ValueError("Please paint color scribbles on the grayscale canvas first.")
            sc_rgba = decode_data_url_to_rgba(sc_url)
            sigma_sc = float(np.clip(float(params.get("sigma_scale", 1.0)), 0.25, 4.0))
            pred_bgr, n_px, ms = color_engine.predict_scribble(
                gray_u8, sc_rgba, sigma_scale=sigma_sc, guided_radius=max(3, guided_radius)
            )
            extra_info["scribble_pixels"] = n_px
            method_label = "Levin et al. (2004) Optimization-Based Scribble Colorization"
        else:
            raise ValueError(f"Unsupported colorization method: {method}")

        metrics = compute_image_metrics(gt_bgr, pred_bgr, ms) if gt_bgr is not None else None
        error_heatmap = make_error_heatmap_b64(gt_bgr, pred_bgr) if gt_bgr is not None else None

        # Attach thumbnail URLs only for exemplar files available on disk (avoids 404s on cloud sample mode)
        enriched_matches = [
            {
                **m,
                "thumb_url": (
                    f"/api/dataset/image/{m['filename']}?kind=color"
                    if dataset_mgr.has_color_file(m["filename"])
                    else None
                ),
            }
            for m in matches
        ]

        return jsonify({
            "ok": True,
            "method": method,
            "method_label": method_label,
            "uses_deep_learning": False,
            "source_name": name,
            "source_kind": kind,
            "split": dataset_mgr.get_split_of(name) if kind == "dataset" else "user_upload",
            "has_ground_truth": has_gt,
            "grayscale_image": encode_image_b64(gray_u8, fmt="png"),
            "predicted_image": encode_image_b64(pred_bgr, fmt="png"),
            "ground_truth_image": encode_image_b64(gt_bgr, fmt="png") if gt_bgr is not None else None,
            "error_heatmap": error_heatmap,
            "inference_ms": round(ms, 2),
            "metrics": metrics,
            "matches": enriched_matches,
            "extra": extra_info,
            "disclaimer": (
                "Classical non-deep-learning colorization predicts plausible colors from "
                "dataset exemplars, regression priors, references, or user scribbles. "
                "Exact historical colors cannot be recovered from luminance alone."
            ),
        })
    except Exception as exc:
        return _error_response(exc, 400)


@app.route("/api/colorize/batch", methods=["POST"])
def api_colorize_batch():
    try:
        data = request.get_json(silent=True) or {}
        method = str(data.get("method", "exemplar_knn")).lower()
        split = str(data.get("split", "test"))
        filenames = data.get("filenames") or []
        limit = max(1, min(int(data.get("limit", 8)), config.MAX_BATCH_SIZE))
        saturation = float(np.clip(float(data.get("saturation", 1.05)), 0.3, 2.0))

        if not filenames:
            pool = dataset_mgr.available_filenames(split)
            filenames = pool[:limit]
        else:
            filenames = filenames[:limit]

        results = []
        all_metrics = []
        for fname in filenames:
            gt_bgr = dataset_mgr.load_color_bgr(fname)
            gray_u8 = ensure_gray(gt_bgr)
            if method == "ridge_ml":
                pred_bgr, ms = color_engine.predict_ridge_ml(gray_u8, saturation=saturation)
            elif method == "welsh_single":
                pred_bgr, _, ms = color_engine.predict_welsh_single(
                    gray_u8, dataset_mgr, saturation=saturation, exclude_filename=fname
                )
            else:
                pred_bgr, _, ms = color_engine.predict_exemplar_knn(
                    gray_u8, saturation=saturation, exclude_filename=fname
                )
            m = compute_image_metrics(gt_bgr, pred_bgr, ms)
            all_metrics.append(m)
            results.append({
                "filename": fname,
                "split": dataset_mgr.get_split_of(fname),
                "gray_image": encode_image_b64(gray_u8, fmt="jpeg", quality=84),
                "predicted_image": encode_image_b64(pred_bgr, fmt="jpeg", quality=88),
                "original_image": encode_image_b64(gt_bgr, fmt="jpeg", quality=88),
                "metrics": m,
            })

        agg = {}
        if all_metrics:
            for k in ("mae", "mse", "psnr", "ssim", "delta_e", "inference_ms"):
                agg[k] = round(float(np.mean([r[k] for r in all_metrics])), 4 if k == "ssim" else 3)

        return jsonify({
            "ok": True,
            "method": method,
            "count": len(results),
            "aggregate": agg,
            "results": results,
        })
    except Exception as exc:
        return _error_response(exc, 400)


# ---------------------------------------------------------------------------
# Module B: Old Photo Restoration
# ---------------------------------------------------------------------------
@app.route("/api/restore", methods=["POST"])
def api_restore():
    try:
        params = _parse_request_params()
        src_bgr, name, kind = _load_source_image(params)

        user_mask = None
        mask_url = str(params.get("user_mask_data_url") or "")
        if mask_url.startswith("data:image/"):
            rgba = decode_data_url_to_rgba(mask_url)
            # Treat any painted alpha > 20 or bright pixel as mask
            user_mask = (rgba[:, :, 3] > 20).astype(np.uint8) * 255

        res = restore_old_photo(src_bgr, params, user_mask=user_mask)
        return jsonify({
            "ok": True,
            "source_name": name,
            "source_kind": kind,
            "input_image": encode_image_b64(src_bgr, fmt="png"),
            "restored_image": encode_image_b64(res["restored_bgr"], fmt="png"),
            "defect_mask_image": encode_image_b64(res["defect_mask"], fmt="png"),
            "applied_steps": res["applied_steps"],
            "elapsed_ms": res["elapsed_ms"],
            "diagnostics": res["diagnostics"],
            "disclaimer": res["disclaimer"],
        })
    except Exception as exc:
        return _error_response(exc, 400)


@app.route("/api/restore/simulate", methods=["POST"])
def api_restore_simulate():
    """Generate a synthetic vintage/scratched/noisy demo photo from current image for live testing."""
    try:
        params = _parse_request_params()
        src_bgr, name, _ = _load_source_image(params)
        mode = str(params.get("mode", "vintage_combo"))
        damaged, _ = synthesize_old_photo_damage(src_bgr, mode=mode)
        image_id, _ = _save_upload_image(damaged, orig_name=f"vintage_{name}")
        return jsonify({
            "ok": True,
            "image_id": image_id,
            "mode": mode,
            "preview_url": encode_image_b64(damaged, fmt="png"),
            "gray_preview_url": encode_image_b64(ensure_gray(damaged), fmt="png"),
            "metadata": image_metadata(damaged, filename=f"vintage_{name}"),
            "quality": analyze_image_quality(damaged),
        })
    except Exception as exc:
        return _error_response(exc, 400)


# ---------------------------------------------------------------------------
# Combined Restoration + Colorization Pipeline
# ---------------------------------------------------------------------------
@app.route("/api/pipeline", methods=["POST"])
def api_pipeline():
    try:
        params = _parse_request_params()
        src_bgr, name, kind = _load_source_image(params)

        user_mask = None
        mask_url = str(params.get("user_mask_data_url") or "")
        if mask_url.startswith("data:image/"):
            rgba = decode_data_url_to_rgba(mask_url)
            user_mask = (rgba[:, :, 3] > 20).astype(np.uint8) * 255

        ref_bgr = None
        if params.get("ref_dataset_filename"):
            ref_bgr = dataset_mgr.load_color_bgr(str(params["ref_dataset_filename"]).strip())

        out = run_combined_pipeline(
            src_bgr,
            params,
            color_engine=color_engine,
            dataset_manager=dataset_mgr,
            user_mask=user_mask,
            ref_bgr=ref_bgr,
        )
        out["ok"] = True
        out["source_name"] = name
        out["source_kind"] = kind
        return jsonify(out)
    except Exception as exc:
        return _error_response(exc, 400)


# ---------------------------------------------------------------------------
# Evaluation Dashboard (Real Metrics Only)
# ---------------------------------------------------------------------------
@app.route("/api/evaluation")
def api_evaluation():
    eval_data = None
    hist_data = None
    if config.EVAL_RESULTS_PATH.is_file():
        eval_data = json.loads(config.EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    if config.TRAINING_HISTORY_PATH.is_file():
        hist_data = json.loads(config.TRAINING_HISTORY_PATH.read_text(encoding="utf-8"))
    return jsonify({
        "ok": True,
        "uses_deep_learning": False,
        "models": color_engine.get_status(),
        "dataset": dataset_mgr.get_summary(),
        "evaluation": eval_data,
        "training_history": hist_data,
    })


@app.route("/api/evaluation/compare", methods=["POST"])
def api_evaluation_compare():
    """Live side-by-side comparison on any unseen test/dataset image across all non-DL models."""
    try:
        data = request.get_json(silent=True) or {}
        fname = str(data.get("filename") or "").strip()
        if not fname:
            test_list = dataset_mgr.available_filenames("test")
            if not test_list:
                raise ValueError("No test split images found.")
            fname = test_list[0]

        gt_bgr = dataset_mgr.load_color_bgr(fname)
        gray_u8 = ensure_gray(gt_bgr)

        rows = []
        # Zero-chroma baseline
        t0 = time.perf_counter()
        l_f = gray_u8_to_lab_l(gray_u8)
        z_bgr = cv2.cvtColor(lab_float_to_rgb_u8(np.stack([l_f, np.zeros_like(l_f), np.zeros_like(l_f)], axis=-1)), cv2.COLOR_RGB2BGR)
        z_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            "id": "zero_chroma_baseline",
            "label": "Zero-Chroma Baseline (Gray)",
            "image": encode_image_b64(z_bgr, fmt="png"),
            "heatmap": make_error_heatmap_b64(gt_bgr, z_bgr),
            "metrics": compute_image_metrics(gt_bgr, z_bgr, z_ms),
        })

        if color_engine.ridge_loaded:
            r_bgr, r_ms = color_engine.predict_ridge_ml(gray_u8, saturation=1.0, guided_radius=6)
            rows.append({
                "id": "ridge_ml",
                "label": "Multi-Scale Ridge ML",
                "image": encode_image_b64(r_bgr, fmt="png"),
                "heatmap": make_error_heatmap_b64(gt_bgr, r_bgr),
                "metrics": compute_image_metrics(gt_bgr, r_bgr, r_ms),
            })

        if color_engine.exemplar_loaded:
            e_bgr, matches, e_ms = color_engine.predict_exemplar_knn(gray_u8, saturation=1.0, guided_radius=6, exclude_filename=fname)
            rows.append({
                "id": "exemplar_knn",
                "label": "Exemplar KNN + Guided Filter",
                "image": encode_image_b64(e_bgr, fmt="png"),
                "heatmap": make_error_heatmap_b64(gt_bgr, e_bgr),
                "metrics": compute_image_metrics(gt_bgr, e_bgr, e_ms),
                "top_match": matches[0] if matches else None,
            })

            w_bgr, wm, w_ms = color_engine.predict_welsh_single(gray_u8, dataset_mgr, saturation=1.0, guided_radius=6, exclude_filename=fname)
            rows.append({
                "id": "welsh_single",
                "label": "Welsh (2002) Single Exemplar",
                "image": encode_image_b64(w_bgr, fmt="png"),
                "heatmap": make_error_heatmap_b64(gt_bgr, w_bgr),
                "metrics": compute_image_metrics(gt_bgr, w_bgr, w_ms),
                "top_match": wm,
            })

        return jsonify({
            "ok": True,
            "filename": fname,
            "split": dataset_mgr.get_split_of(fname),
            "original_image": encode_image_b64(gt_bgr, fmt="png"),
            "gray_image": encode_image_b64(gray_u8, fmt="png"),
            "methods": rows,
        })
    except Exception as exc:
        return _error_response(exc, 400)


if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
