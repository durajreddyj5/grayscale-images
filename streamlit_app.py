"""Streamlit deployment entrypoint for the AI-Based Intelligent Image Processing,
Restoration & Colorization System (DSC4019 — Duraj Reddy, M.Tech Data Science).

Reuses 100% of core/ non-deep-learning classical DIP, ML & optimization modules.
Flask backend (app.py / wsgi.py) remains preserved alongside this entrypoint.
"""

from __future__ import annotations

import html as html_lib
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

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
    lab_float_to_rgb_u8,
    make_error_heatmap_b64,
    resize_max_dim,
)

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DIP Studio — Restoration & Colorization",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #0b1019; color: #e6edf7; }
      section[data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid rgba(148,163,184,0.14); }
      .hero-box {
        background: linear-gradient(135deg, rgba(45,212,191,0.13) 0%, rgba(56,189,248,0.08) 55%, rgba(21,30,46,0.95) 100%);
        border: 1px solid rgba(45,212,191,0.28);
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 18px;
      }
      .pill {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        font-size: 11px; font-weight: 600; margin-right: 6px; margin-bottom: 6px;
        background: rgba(45,212,191,0.14); border: 1px solid rgba(45,212,191,0.35); color: #2dd4bf;
      }
      .pill-blue { background: rgba(56,189,248,0.14); border-color: rgba(56,189,248,0.35); color: #38bdf8; }
      .pill-green { background: rgba(52,211,153,0.14); border-color: rgba(52,211,153,0.35); color: #34d399; }
      .kpi-card {
        background: #151e2e; border: 1px solid rgba(148,163,184,0.16);
        border-radius: 12px; padding: 14px 16px;
      }
      .kpi-lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #7c8ea8; font-weight: 600; }
      .kpi-val { font-size: 22px; font-weight: 700; color: #e6edf7; margin-top: 3px; font-family: ui-monospace, monospace; }
      .kpi-sub { font-size: 11.5px; color: #9aa8be; margin-top: 2px; }
      .kpi-accent .kpi-val { color: #2dd4bf; }
      .palette-bar { display: flex; height: 22px; border-radius: 6px; overflow: hidden; border: 1px solid rgba(148,163,184,0.2); margin-top: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Resources & Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_dataset_manager() -> DatasetManager:
    return DatasetManager()


@st.cache_resource(show_spinner=False)
def get_color_engine() -> ClassicalColorizationEngine:
    return ClassicalColorizationEngine()


@st.cache_data(show_spinner=False)
def load_json_if_exists(path_str: str) -> dict[str, Any] | None:
    p = Path(path_str)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    arr = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB) if arr.ndim == 3 else arr


def bgr_to_png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", np.clip(img, 0, 255).astype(np.uint8))
    return buf.tobytes() if ok else b""


def data_url_to_bgr(data_url: str) -> np.ndarray:
    rgba = decode_data_url_to_rgba(data_url)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def show_img(img: np.ndarray, caption: str | None = None, is_bgr: bool = True) -> None:
    disp = bgr_to_rgb(img) if (is_bgr and img.ndim == 3) else img
    st.image(disp, caption=caption, width="stretch")


def render_kpi(label: str, value: str, sub: str = "", accent: bool = False) -> None:
    cls = "kpi-card kpi-accent" if accent else "kpi-card"
    st.markdown(
        f'<div class="{cls}"><div class="kpi-lbl">{html_lib.escape(label)}</div>'
        f'<div class="kpi-val">{html_lib.escape(value)}</div>'
        f'<div class="kpi-sub">{html_lib.escape(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def render_compare_slider(before_url: str, after_url: str, before_label: str = "Before", after_label: str = "After", height: int = 410) -> None:
    """Interactive draggable before/after curtain slider using pure HTML/CSS/JS."""
    uid = f"cmp_{int(time.time() * 1000) % 1000000}"
    b_lbl = html_lib.escape(before_label)
    a_lbl = html_lib.escape(after_label)
    html_doc = f"""
    <style>
      body {{ margin:0; padding:0; background:transparent; font-family: system-ui, sans-serif; }}
      .wrap {{ position:relative; width:100%; max-width:740px; height:{height - 10}px; margin:0 auto; overflow:hidden;
               border-radius:10px; border:1px solid rgba(148,163,184,0.25); background:#080c13; user-select:none; touch-action:none; }}
      .wrap img {{ position:absolute; inset:0; width:100%; height:100%; object-fit:contain; pointer-events:none; }}
      .after {{ position:absolute; inset:0; clip-path: inset(0 0 0 50%); }}
      .cap {{ position:absolute; top:10px; left:10px; background:rgba(11,16,25,0.82); color:#e6edf7;
              font-size:11px; font-weight:600; padding:3px 9px; border-radius:999px; border:1px solid rgba(255,255,255,0.14); }}
      .cap-r {{ left:auto; right:10px; color:#2dd4bf; }}
      .bar {{ position:absolute; top:0; bottom:0; left:50%; width:2px; background:#2dd4bf; transform:translateX(-1px); cursor:ew-resize; }}
      .knob {{ position:absolute; top:50%; left:50%; transform:translate(-50%,-50%); width:34px; height:34px; border-radius:50%;
               background:#111827; border:2px solid #2dd4bf; color:#2dd4bf; display:grid; place-items:center; font-weight:700; font-size:13px; }}
    </style>
    <div class="wrap" id="{uid}">
      <img src="{before_url}" alt="{b_lbl}" />
      <div class="after" id="{uid}_a"><img src="{after_url}" alt="{a_lbl}" /></div>
      <span class="cap">{b_lbl}</span>
      <span class="cap cap-r">{a_lbl}</span>
      <div class="bar" id="{uid}_h"><div class="knob">↔</div></div>
    </div>
    <script>
      const box = document.getElementById("{uid}");
      const aft = document.getElementById("{uid}_a");
      const bar = document.getElementById("{uid}_h");
      let drag = false;
      const move = (x) => {{
        const r = box.getBoundingClientRect();
        const p = Math.max(0, Math.min(100, ((x - r.left) / Math.max(1, r.width)) * 100));
        aft.style.clipPath = `inset(0 0 0 ${{p}}%)`;
        bar.style.left = `${{p}}%`;
      }};
      box.addEventListener("pointerdown", e => {{ drag = true; box.setPointerCapture(e.pointerId); move(e.clientX); }});
      box.addEventListener("pointermove", e => {{ if (drag) move(e.clientX); }});
      box.addEventListener("pointerup", () => drag = false);
      box.addEventListener("pointercancel", () => drag = false);
    </script>
    """
    if hasattr(st, "iframe"):
        st.iframe(html_doc, height=height)
    else:
        components.html(html_doc, height=height)


def render_palette(palette: list[dict[str, Any]]) -> None:
    if not palette:
        return
    segs = "".join(
        f'<div style="width:{p["pct"]}%;background:{p["hex"]};" title="{p["hex"]} ({p["pct"]}%)"></div>'
        for p in palette
    )
    legend = " &nbsp; ".join(
        f'<span style="font-family:monospace;font-size:12px;"><span style="display:inline-block;width:10px;height:10px;background:{p["hex"]};border-radius:2px;margin-right:4px;"></span>{p["hex"]} ({p["pct"]}%)</span>'
        for p in palette
    )
    st.markdown(f'<div class="palette-bar">{segs}</div><div style="margin-top:6px;">{legend}</div>', unsafe_allow_html=True)


def set_active_image(img_bgr: np.ndarray, name: str, source_kind: str, split: str = "") -> None:
    work = resize_max_dim(ensure_bgr(img_bgr), config.MAX_WORKING_DIM)
    st.session_state["active_bgr"] = work
    st.session_state["active_name"] = name
    st.session_state["active_kind"] = source_kind
    st.session_state["active_split"] = split


def ensure_default_image(dm: DatasetManager) -> None:
    if "active_bgr" in st.session_state and st.session_state["active_bgr"] is not None:
        return
    pool = dm.available_filenames("test")
    if pool:
        fn = pool[0]
        set_active_image(dm.load_color_bgr(fn), fn, "dataset", dm.get_split_of(fn))


# ---------------------------------------------------------------------------
# Sidebar Navigation (All 18 Required Sections)
# ---------------------------------------------------------------------------
SECTIONS = [
    "Dashboard",
    "Image Upload",
    "Image Enhancement",
    "Histogram Analysis",
    "Filtering",
    "Sharpening",
    "Frequency Analysis",
    "Compression",
    "Segmentation",
    "Edge Detection",
    "Morphological Operations",
    "Feature Extraction",
    "Intelligent Analytics",
    "AI Image Colorization",
    "Old Photo Restoration",
    "Combined Restoration Pipeline",
    "Evaluation",
    "About Project",
]

dm = get_dataset_manager()
engine = get_color_engine()
ensure_default_image(dm)

with st.sidebar:
    st.markdown("### 🖼️ DIP Studio")
    st.caption("DSC4019 • M.Tech Data Science • Non-DL Classical ML")

    if "nav_section" not in st.session_state:
        st.session_state["nav_section"] = "Dashboard"
    section = st.radio("Navigation", SECTIONS, index=SECTIONS.index(st.session_state["nav_section"]), label_visibility="collapsed")
    st.session_state["nav_section"] = section

    st.divider()
    st.markdown("**Active Image**")
    up_side = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"], key="sidebar_uploader", label_visibility="collapsed")
    if up_side is not None:
        raw = up_side.getvalue()
        sig = (up_side.name, len(raw))
        if st.session_state.get("_last_side_upload") != sig:
            try:
                bgr = decode_bytes_to_bgr(raw)
                set_active_image(bgr, up_side.name, "upload", "user_upload")
                st.session_state["_last_side_upload"] = sig
            except Exception as exc:
                st.error(str(exc))

    pool_test = dm.available_filenames("test")
    if pool_test:
        chosen_sample = st.selectbox(
            "Or pick unseen test sample",
            ["(keep current)"] + pool_test[:24],
            index=0,
            key="sidebar_sample_pick",
        )
        if chosen_sample != "(keep current)" and st.session_state.get("active_name") != chosen_sample:
            set_active_image(dm.load_color_bgr(chosen_sample), chosen_sample, "dataset", dm.get_split_of(chosen_sample))

    if "active_bgr" in st.session_state:
        cur = st.session_state["active_bgr"]
        show_img(cur, caption=f"{st.session_state['active_name']} ({cur.shape[1]}×{cur.shape[0]})")

    st.divider()
    status_badge = "🟢 Classical ML Ready" if engine.exemplar_loaded else "🟡 Models Not Fitted"
    st.caption(f"{status_badge}  \nZero Deep Learning • Read-only Dataset")
    if dm.sample_mode:
        st.caption(f"Cloud mode: {len(dm.available_filenames('test'))} sample test pairs bundled.")


def require_active() -> tuple[np.ndarray, str, str]:
    if "active_bgr" not in st.session_state or st.session_state["active_bgr"] is None:
        st.warning("Upload an image or select a dataset sample in the sidebar first.")
        st.stop()
    return st.session_state["active_bgr"], st.session_state["active_name"], st.session_state["active_kind"]


# ---------------------------------------------------------------------------
# 1. Dashboard
# ---------------------------------------------------------------------------
if section == "Dashboard":
    ds = dm.get_summary()
    md = engine.get_status()
    ev = md.get("eval_summary") or {}
    ex_ev = ev.get("exemplar_knn") or {}
    counts = ds.get("split_counts") or {"train": 0, "val": 0, "test": 0}

    st.markdown(
        f"""
        <div class="hero-box">
          <span class="pill">DSC4019 Mini-Project</span>
          <span class="pill pill-blue">Non-Deep-Learning Classical ML</span>
          <span class="pill pill-green">Dataset Read-Only</span>
          <h2 style="margin:6px 0 6px;">{html_lib.escape(config.PROJECT_META["title"])}</h2>
          <p style="margin:0;color:#9aa8be;">
            Unified Streamlit workbench combining <strong>11 traditional digital image processing &amp; analysis modules</strong>,
            <strong>old photograph restoration</strong>, and <strong>classical ML grayscale colorization</strong>
            (Exemplar KNN + Guided Filter, Multi-Scale Ridge Regression, Welsh 2002 Transfer &amp; Levin 2004 Optimization).
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Color / Gray Pairs", f"{ds.get('matching_pairs', 0):,}", f"{ds.get('corrupt_color_count', 0)} corrupt • {ds.get('duplicate_count', 0)} dups excluded", accent=True)
    with c2:
        render_kpi("Train / Val / Test", f"{counts['train']} / {counts['val']} / {counts['test']}", f"80/10/10 split (seed {ds.get('split_seed', 42)})")
    with c3:
        render_kpi("Exemplar KNN PSNR", f"{ex_ev.get('psnr', '—')} dB", f"SSIM {ex_ev.get('ssim', '—')} • ΔE {ex_ev.get('delta_e', '—')} ({ex_ev.get('count', 0)} test)")
    with c4:
        render_kpi("Model Footprint", f"{md['exemplar_knn']['size_mb']} MB", f"Ridge {md['ridge_ml']['size_mb']*1024:.1f} KB • {ex_ev.get('inference_ms', '—')} ms/img")

    st.write("")
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Unseen Test-Split PSNR Comparison")
        if ev:
            chart_df = pd.DataFrame(
                {
                    "Method": ["Zero-Chroma", "Welsh Single", "Ridge ML", "Exemplar KNN"],
                    "PSNR (dB)": [
                        ev.get("zero_chroma_baseline", {}).get("psnr", 0),
                        ev.get("welsh_single", {}).get("psnr", 0),
                        ev.get("ridge_ml", {}).get("psnr", 0),
                        ev.get("exemplar_knn", {}).get("psnr", 0),
                    ],
                }
            ).set_index("Method")
            st.bar_chart(chart_df, color="#2dd4bf")
        st.info("Per project requirement, **no deep learning models** are used anywhere. Models are fit strictly on the 5,698 training images and evaluated honestly on 713 unseen test images.")

    with right:
        st.subheader("Quick Unseen Test Samples")
        sample_names = dm.available_filenames("test")[:6]
        cols = st.columns(3)
        for i, fn in enumerate(sample_names):
            with cols[i % 3]:
                show_img(dm.load_color_bgr(fn), caption=fn)
                if st.button("Load", key=f"dash_load_{fn}", width="stretch"):
                    set_active_image(dm.load_color_bgr(fn), fn, "dataset", dm.get_split_of(fn))
                    st.rerun()


# ---------------------------------------------------------------------------
# 2. Image Upload
# ---------------------------------------------------------------------------
elif section == "Image Upload":
    st.title("Image Upload & Workspace")
    c1, c2 = st.columns([1, 1.2])
    with c1:
        up = st.file_uploader("Upload a custom image (JPG, PNG, BMP, WebP, TIFF)", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"], key="main_uploader")
        if up is not None:
            bgr = decode_bytes_to_bgr(up.getvalue())
            set_active_image(bgr, up.name, "upload", "user_upload")
            st.success(f"Loaded {up.name}")

        st.markdown("**Or simulate a vintage damaged photo for restoration testing:**")
        dmg_mode = st.selectbox("Damage simulation preset", ["vintage_combo", "faded", "noisy", "scratched", "blurry"])
        if st.button("Simulate Vintage Damage on Active Image", width="stretch"):
            src, name, _ = require_active()
            damaged, _ = synthesize_old_photo_damage(src, mode=dmg_mode)
            set_active_image(damaged, f"vintage_{name}", "upload", "simulated_damage")
            st.success("Generated damaged demo photo!")
            st.rerun()

    with c2:
        src, name, _ = require_active()
        meta = image_metadata(src, filename=name)
        qa = analyze_image_quality(src)
        a, b = st.columns(2)
        with a:
            show_img(src, caption="Original")
        with b:
            show_img(ensure_gray(src), caption="Grayscale", is_bgr=False)
        k1, k2, k3 = st.columns(3)
        k1.metric("Resolution", f"{meta['width']}×{meta['height']}")
        k2.metric("Quality Score", f"{qa['overall_score']}/100")
        k3.metric("Noise σ", qa["noise_sigma"])
        k4, k5, k6 = st.columns(3)
        k4.metric("Sharpness", qa["sharpness_label"])
        k5.metric("Exposure", qa["exposure_label"])
        k6.metric("Entropy", qa["entropy"])


# ---------------------------------------------------------------------------
# 3. Image Enhancement
# ---------------------------------------------------------------------------
elif section == "Image Enhancement":
    st.title("Image Enhancement")
    src, _, _ = require_active()
    ctrl, view = st.columns([1, 2.2])
    with ctrl:
        op = st.selectbox("Operation", ["gamma", "brightness_contrast", "contrast_stretch", "log", "negative", "bit_plane"])
        params: dict[str, Any] = {"operation": op}
        if op == "gamma":
            params["gamma"] = st.slider("Gamma (γ)", 0.2, 3.0, 1.35, 0.05)
        elif op == "brightness_contrast":
            params["alpha"] = st.slider("Contrast Gain (α)", 0.4, 2.5, 1.25, 0.05)
            params["beta"] = st.slider("Brightness Offset (β)", -80, 80, 12, 2)
        elif op == "contrast_stretch":
            params["low_pct"] = st.slider("Low Percentile %", 0.0, 10.0, 2.0, 0.5)
            params["high_pct"] = st.slider("High Percentile %", 85.0, 100.0, 98.0, 0.5)
        elif op == "log":
            params["c_scale"] = st.slider("Log Scale", 0.4, 2.0, 1.0, 0.05)
        elif op == "bit_plane":
            params["bit_plane"] = st.slider("Bit Plane (0=LSB .. 7=MSB)", 0, 7, 7)

    res = process_enhancement(src, params)
    out_bgr = data_url_to_bgr(res["output_image"])
    with view:
        st.caption(f"{res['note']} • {res['latency_ms']} ms")
        render_compare_slider(encode_image_b64(src, "png"), res["output_image"], "Input", "Enhanced")
        s = res["stats"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Mean Intensity", f"{s['before_mean']} → {s['after_mean']}")
        m2.metric("Contrast STD", f"{s['before_std']} → {s['after_std']}")
        m3.metric("Entropy", f"{s['before_entropy']} → {s['after_entropy']}")
        st.download_button("Download Enhanced PNG", bgr_to_png_bytes(out_bgr), "enhanced.png", "image/png")


# ---------------------------------------------------------------------------
# 4. Histogram Analysis
# ---------------------------------------------------------------------------
elif section == "Histogram Analysis":
    st.title("Histogram Analysis")
    src, _, _ = require_active()
    ctrl, view = st.columns([1, 2.2])
    with ctrl:
        op = st.selectbox("Method", ["clahe", "equalize", "rgb_equalize", "analyze"])
        params = {"operation": op}
        if op == "clahe":
            params["clip_limit"] = st.slider("CLAHE Clip Limit", 0.5, 8.0, 2.4, 0.1)
            params["tile_size"] = st.slider("Tile Grid Size", 2, 16, 8)
    res = process_histogram(src, params)
    out_bgr = data_url_to_bgr(res["output_image"])
    with view:
        st.caption(f"{res['note']} • {res['latency_ms']} ms")
        render_compare_slider(encode_image_b64(src, "png"), res["output_image"], "Before", "After")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Before RGB + Gray Histogram**")
            bh = res["before_hist"]
            st.line_chart(pd.DataFrame({"R": bh["r"], "G": bh["g"], "B": bh["b"], "Gray": bh["gray"]}))
        with c2:
            st.markdown("**After RGB + Gray Histogram**")
            ah = res["after_hist"]
            st.line_chart(pd.DataFrame({"R": ah["r"], "G": ah["g"], "B": ah["b"], "Gray": ah["gray"]}))
        st.download_button("Download Result PNG", bgr_to_png_bytes(out_bgr), "histogram.png", "image/png")


# ---------------------------------------------------------------------------
# 5. Filtering
# ---------------------------------------------------------------------------
elif section == "Filtering":
    st.title("Spatial Filtering & Noise Removal")
    src, _, _ = require_active()
    ctrl, view = st.columns([1, 2.2])
    with ctrl:
        add_noise = st.selectbox("Optional Noise Simulator", ["none", "gaussian", "salt_pepper", "speckle"])
        noise_amt = st.slider("Noise Strength", 5, 45, 18) if add_noise != "none" else 18
        flt = st.selectbox("Filter Type", ["gaussian", "median", "bilateral", "mean", "nlm"])
        ksize = st.slider("Kernel Size (odd)", 3, 15, 5, 2)
        sigma = st.slider("Gaussian σ", 0.4, 4.0, 1.4, 0.1)
        nlm_h = st.slider("NLM Strength (h)", 2.0, 22.0, 10.0, 0.5)
    res = process_filtering(src, {"add_noise": add_noise, "noise_amount": noise_amt, "filter": flt, "ksize": ksize, "sigma": sigma, "nlm_h": nlm_h})
    with view:
        st.caption(f"{res['note']} • {res['latency_ms']} ms")
        render_compare_slider(res["input_used_image"], res["output_image"], "Input / Noisy", "Filtered")
        m = res["metrics"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("MAE vs Clean", m["mae"])
        k2.metric("MSE vs Clean", m["mse"])
        k3.metric("PSNR vs Clean", f"{m['psnr']} dB")
        k4.metric("SSIM vs Clean", m["ssim"])
        st.download_button("Download Filtered PNG", bgr_to_png_bytes(data_url_to_bgr(res["output_image"])), "filtered.png", "image/png")


# ---------------------------------------------------------------------------
# 6. Sharpening
# ---------------------------------------------------------------------------
elif section == "Sharpening":
    st.title("Image Sharpening")
    src, _, _ = require_active()
    ctrl, view = st.columns([1, 2.2])
    with ctrl:
        op = st.selectbox("Algorithm", ["unsharp", "highboost", "laplacian", "sobel_boost"])
        amt = st.slider("Strength / Amount", 0.2, 3.0, 1.2, 0.1)
        sig = st.slider("Blur Radius (σ)", 0.4, 3.5, 1.2, 0.1)
    res = process_sharpening(src, {"operation": op, "amount": amt, "sigma": sig})
    with view:
        st.caption(f"{res['note']} • {res['latency_ms']} ms")
        render_compare_slider(encode_image_b64(src, "png"), res["output_image"], "Original", "Sharpened")
        s = res["stats"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Sharpness Before", s["sharpness_before"])
        c2.metric("Sharpness After", s["sharpness_after"])
        c3.metric("Gain Ratio", f"{s['gain_ratio']}×")
        st.download_button("Download Sharpened PNG", bgr_to_png_bytes(data_url_to_bgr(res["output_image"])), "sharpened.png", "image/png")


# ---------------------------------------------------------------------------
# 7. Frequency Analysis
# ---------------------------------------------------------------------------
elif section == "Frequency Analysis":
    st.title("2D FFT Frequency Analysis")
    src, _, _ = require_active()
    ctrl, view = st.columns([1, 2.2])
    with ctrl:
        ft = st.selectbox("Filter Type", ["none", "gaussian_lpf", "gaussian_hpf", "butterworth_lpf", "butterworth_hpf", "ideal_lpf", "ideal_hpf", "bandpass"])
        d0 = st.slider("Cutoff D0", 5, 140, 36)
        d1 = st.slider("Band-Pass High D1", 20, 200, 88)
        order = st.slider("Butterworth Order (n)", 1, 6, 2)
    res = process_frequency(src, {"filter_type": ft, "cutoff": d0, "cutoff_high": d1, "order": order})
    with view:
        st.caption(f"{res['note']} • Energy retained: {res['energy_retained_pct']}% • {res['latency_ms']} ms")
        r1c1, r1c2 = st.columns(2)
        r1c1.image(data_url_to_bgr(res["spectrum_image"])[:, :, ::-1], caption="Log-Magnitude Spectrum", width="stretch")
        r1c2.image(data_url_to_bgr(res["filtered_spectrum_image"])[:, :, ::-1], caption="Filtered Spectrum", width="stretch")
        r2c1, r2c2 = st.columns(2)
        r2c1.image(data_url_to_bgr(res["phase_image"])[:, :, ::-1], caption="Phase Spectrum", width="stretch")
        r2c2.image(data_url_to_bgr(res["output_image"])[:, :, ::-1], caption="Inverse FFT Output", width="stretch")
        st.markdown("**Radial Power Profile (DC → Nyquist)**")
        st.line_chart(pd.DataFrame({"Mean log(1+|F|)": res["radial_profile"]}), color="#38bdf8")


# ---------------------------------------------------------------------------
# 8. Compression
# ---------------------------------------------------------------------------
elif section == "Compression":
    st.title("Image Compression & Quality Analysis")
    src, _, _ = require_active()
    ctrl, view = st.columns([1, 2.2])
    with ctrl:
        method = st.selectbox("Codec / Method", ["jpeg", "webp", "png", "svd"])
        quality = st.slider("Quality (JPEG / WebP / PNG)", 5, 100, 45)
        rank = st.slider("SVD Rank (k)", 1, min(120, min(src.shape[:2])), min(24, min(src.shape[:2])))
    res = process_compression(src, {"method": method, "quality": quality, "svd_rank": rank})
    with view:
        st.caption(f"{res['note']} • {res['latency_ms']} ms")
        render_compare_slider(encode_image_b64(src, "png"), res["output_image"], "Original", "Compressed")
        s, m = res["stats"], res["metrics"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Raw → Compressed", f"{s['raw_kb']} → {s['compressed_kb']} KB")
        k2.metric("Compression Ratio", f"{s['compression_ratio']}×")
        k3.metric("Space Saving", f"{s['space_saving_pct']}%")
        k4.metric("PSNR / SSIM", f"{m['psnr']} dB / {m['ssim']}")
        cdf = pd.DataFrame(res["jpeg_curve"]).set_index("quality")[["psnr"]]
        st.markdown("**JPEG Quality vs PSNR (dB)**")
        st.line_chart(cdf, color="#2dd4bf")


# ---------------------------------------------------------------------------
# 9. Segmentation
# ---------------------------------------------------------------------------
elif section == "Segmentation":
    st.title("Image Segmentation")
    src, _, _ = require_active()
    ctrl, view = st.columns([1, 2.2])
    with ctrl:
        method = st.selectbox("Method", ["otsu", "global", "adaptive_mean", "adaptive_gaussian", "kmeans", "watershed"])
        th = st.slider("Global Threshold", 0, 255, 127)
        bs = st.slider("Adaptive Block Size", 3, 41, 11, 2)
        k = st.slider("K-Means Clusters (K)", 2, 10, 5)
    res = process_segmentation(src, {"method": method, "threshold": th, "block_size": bs, "k": k})
    with view:
        st.caption(f"{res['note']} • {res['latency_ms']} ms")
        render_compare_slider(encode_image_b64(src, "png"), res["output_image"], "Original", "Segmented")
        if res["stats"].get("palette"):
            st.markdown("**K-Means Dominant Color Palette**")
            render_palette(res["stats"]["palette"])
        st.download_button("Download Segmented PNG", bgr_to_png_bytes(data_url_to_bgr(res["output_image"])), "segmented.png", "image/png")


# ---------------------------------------------------------------------------
# 10. Edge Detection
# ---------------------------------------------------------------------------
elif section == "Edge Detection":
    st.title("Edge Detection")
    src, _, _ = require_active()
    ctrl, view = st.columns([1, 2.2])
    with ctrl:
        method = st.selectbox("Operator", ["canny", "sobel", "prewitt", "scharr", "roberts", "log"])
        t1 = st.slider("Canny Low Threshold", 10, 200, 60, 2)
        t2 = st.slider("Canny High Threshold", 40, 255, 150, 2)
    res = process_edge_detection(src, {"method": method, "low_threshold": t1, "high_threshold": t2})
    with view:
        st.caption(f"{res['note']} • {res['latency_ms']} ms")
        render_compare_slider(encode_image_b64(src, "png"), res["output_image"], "Original", "Edges")
        s = res["stats"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Edge Density", f"{s['edge_density_pct']}%")
        c2.metric("Edge Pixels", f"{s['edge_pixels']:,}")
        c3.metric("Mean Gradient", s["mean_gradient"])


# ---------------------------------------------------------------------------
# 11. Morphological Operations
# ---------------------------------------------------------------------------
elif section == "Morphological Operations":
    st.title("Morphological Operations")
    src, _, _ = require_active()
    ctrl, view = st.columns([1, 2.2])
    with ctrl:
        op = st.selectbox("Operation", ["opening", "closing", "erode", "dilate", "gradient", "tophat", "blackhat", "skeleton"])
        shape = st.selectbox("Kernel Shape", ["rect", "ellipse", "cross"])
        ksize = st.slider("Kernel Size", 3, 17, 5, 2)
        iters = st.slider("Iterations", 1, 6, 1)
        binarize = st.checkbox("Apply Otsu Binarization First", value=False)
    res = process_morphology(src, {"operation": op, "kernel_shape": shape, "ksize": ksize, "iterations": iters, "binarize": binarize})
    with view:
        st.caption(f"{res['note']} • {res['latency_ms']} ms")
        render_compare_slider(encode_image_b64(src, "png"), res["output_image"], "Input", op.title())
        c1, c2 = st.columns(2)
        c1.metric("White Pixel %", f"{res['stats']['white_pixel_pct']}%")
        c2.metric("Mean Intensity", res["stats"]["mean_intensity"])


# ---------------------------------------------------------------------------
# 12. Feature Extraction
# ---------------------------------------------------------------------------
elif section == "Feature Extraction":
    st.title("Feature Extraction")
    src, _, _ = require_active()
    mode = st.selectbox("Feature View", ["all", "hog", "harris", "shitomasi", "orb"])
    res = process_features(src, {"mode": mode})
    f = res["features"]
    c1, c2 = st.columns([1.2, 1])
    with c1:
        show_img(data_url_to_bgr(res["output_image"]), caption=f"{res['note']} ({res['latency_ms']} ms)")
    with c2:
        if f.get("hog"):
            show_img(data_url_to_bgr(f["hog"]["visualization"]), caption=f"HOG Visualization ({f['hog']['vector_length']} dims)")
    st.markdown("**GLCM Texture Features & Keypoints**")
    g = f["glcm"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Contrast", g["contrast"])
    k2.metric("Homogeneity", g["homogeneity"])
    k3.metric("Energy", g["energy"])
    k4.metric("Correlation", g["correlation"])
    k5.metric("Entropy", f["entropy"])
    st.markdown("**Dominant Color Palette (K-Means)**")
    render_palette(f["dominant_palette"])
    st.caption(f"Log Hu Moments: `{f['hu_moments_log']}`")


# ---------------------------------------------------------------------------
# 13. Intelligent Analytics
# ---------------------------------------------------------------------------
elif section == "Intelligent Analytics":
    st.title("Intelligent Image Quality Analytics")
    src, name, _ = require_active()
    qa = analyze_image_quality(src)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Quality Score", f"{qa['overall_score']}/100", qa["resolution"], accent=True)
    with c2:
        render_kpi("Sharpness", str(qa["sharpness_score"]), qa["sharpness_label"])
    with c3:
        render_kpi("Noise σ", str(qa["noise_sigma"]), qa["noise_label"])
    with c4:
        render_kpi("Contrast STD", str(qa["contrast_std"]), f"{qa['contrast_label']} • DR {qa['dynamic_range']}")
    st.write("")
    left, right = st.columns([1, 1.2])
    with left:
        show_img(src, caption=name)
    with right:
        st.markdown(f"- **Exposure:** {qa['exposure_label']} (mean L = `{qa['mean_brightness']}`)")
        st.markdown(f"- **Entropy:** `{qa['entropy']}` bits")
        st.markdown(f"- **Mean HSV Saturation:** `{qa['mean_saturation']}` ({'Monochrome' if qa['is_monochrome'] else 'Color'})")
        st.markdown(f"- **Color Cast:** {qa['color_cast']}")
        st.markdown(f"- **Candidate Scratch/Defect Area:** `{qa['defect_estimate_pct']}%`")
        st.subheader("Recommended Actions")
        for r in qa["recommendations"]:
            fn = st.warning if r["priority"] == "High" else st.info
            fn(f"**[{r['priority']}] {r['module']}:** {r['action']}")


# ---------------------------------------------------------------------------
# 14. AI Image Colorization (Non-DL Classical ML & Optimization)
# ---------------------------------------------------------------------------
elif section == "AI Image Colorization":
    st.title("AI Image Colorization")
    st.info(
        "**Non-Deep-Learning Classical ML & Optimization Engine** — Zero neural networks. "
        "Predicts plausible colors using Exemplar KNN + Guided Filter, Multi-Scale Ridge Regression, "
        "Welsh (2002) Transfer, Color Reference Transfer, or Levin et al. (2004) Sparse Optimization. "
        "Exact historical colors cannot be recovered from luminance alone."
    )

    src, name, kind = require_active()
    gray_u8 = ensure_gray(src)
    has_gt = (kind == "dataset") or (not image_metadata(src)["is_grayscale"])
    exclude_fn = name if kind == "dataset" else None

    ctrl, view = st.columns([1, 2.2])
    with ctrl:
        method = st.selectbox(
            "Algorithm",
            ["exemplar_knn", "ridge_ml", "welsh_single", "reference_transfer", "scribble_opt"],
            format_func=lambda m: {
                "exemplar_knn": "Exemplar KNN + Guided Filter (Best Auto)",
                "ridge_ml": "Multi-Scale Ridge Regression (Classical ML)",
                "welsh_single": "Single-Best Welsh Transfer (2002)",
                "reference_transfer": "Color Reference Transfer (Custom Ref)",
                "scribble_opt": "Levin (2004) Optimization Color Hints",
            }[m],
        )
        k_val = st.slider("Neighbors (K)", 3, 80, 45) if method == "exemplar_knn" else 45
        sig_l = st.slider("Luminance σL", 6, 50, 16) if method == "exemplar_knn" else 16
        sat = st.slider("Saturation Boost", 0.4, 2.0, 1.15, 0.05)
        rad = st.slider("Guided Filter Radius", 0, 18, 8)

        ref_bgr = None
        if method == "reference_transfer":
            ref_up = st.file_uploader("Upload color reference image", type=["jpg", "jpeg", "png", "webp"], key="ref_up")
            pool = dm.available_filenames("test")
            if ref_up is not None:
                ref_bgr = resize_max_dim(decode_bytes_to_bgr(ref_up.getvalue()), 384)
            elif pool:
                ref_fn = st.selectbox("Or pick reference from dataset", pool, index=min(3, len(pool) - 1))
                ref_bgr = dm.load_color_bgr(ref_fn)
            if ref_bgr is not None:
                show_img(ref_bgr, caption="Color Reference")

        hints: list[tuple[float, float, str]] = []
        if method == "scribble_opt":
            preset = st.selectbox("Color Hint Preset (Levin 2004 Solver)", ["Sky + Foliage", "Sea + Warm Beach", "Sunset + Dark Hills", "Custom Pins"])
            if preset == "Sky + Foliage":
                hints = [(0.5, 0.16, "#3b82f6"), (0.2, 0.22, "#60a5fa"), (0.5, 0.78, "#22c55e"), (0.25, 0.85, "#15803d")]
            elif preset == "Sea + Warm Beach":
                hints = [(0.5, 0.15, "#7dd3fc"), (0.5, 0.52, "#0284c7"), (0.5, 0.85, "#d4a373")]
            elif preset == "Sunset + Dark Hills":
                hints = [(0.5, 0.18, "#f59e0b"), (0.5, 0.35, "#fb7185"), (0.5, 0.78, "#1e3a5f")]
            else:
                st.caption("Place up to 3 color strokes by relative (x, y) position:")
                c1x = st.slider("Hint 1 X", 0.05, 0.95, 0.50, 0.05)
                c1y = st.slider("Hint 1 Y", 0.05, 0.95, 0.18, 0.05)
                c1c = st.color_picker("Hint 1 Color", "#38bdf8")
                c2x = st.slider("Hint 2 X", 0.05, 0.95, 0.50, 0.05)
                c2y = st.slider("Hint 2 Y", 0.05, 0.95, 0.78, 0.05)
                c2c = st.color_picker("Hint 2 Color", "#22c55e")
                c3x = st.slider("Hint 3 X", 0.05, 0.95, 0.20, 0.05)
                c3y = st.slider("Hint 3 Y", 0.05, 0.95, 0.50, 0.05)
                c3c = st.color_picker("Hint 3 Color", "#d4a373")
                hints = [(c1x, c1y, c1c), (c2x, c2y, c2c), (c3x, c3y, c3c)]

        run_btn = st.button("Colorize Image", type="primary", width="stretch")

    with view:
        if run_btn or "col_res" not in st.session_state or st.session_state.get("col_last_name") != name:
            matches = []
            try:
                if method == "exemplar_knn":
                    pred_bgr, matches, ms = engine.predict_exemplar_knn(gray_u8, k=k_val, sigma_l=sig_l, saturation=sat, guided_radius=rad, exclude_filename=exclude_fn)
                elif method == "ridge_ml":
                    pred_bgr, ms = engine.predict_ridge_ml(gray_u8, saturation=sat, guided_radius=rad)
                elif method == "welsh_single":
                    pred_bgr, m_one, ms = engine.predict_welsh_single(gray_u8, dm, saturation=sat, guided_radius=rad, exclude_filename=exclude_fn)
                    matches = [m_one]
                elif method == "reference_transfer":
                    if ref_bgr is None:
                        st.error("Please select or upload a color reference image.")
                        st.stop()
                    pred_bgr, ms = engine.predict_reference_transfer(gray_u8, ref_bgr, saturation=sat, guided_radius=rad)
                else:
                    h_img, w_img = gray_u8.shape[:2]
                    rgba = np.zeros((h_img, w_img, 4), dtype=np.uint8)
                    for hx, hy, hex_c in hints:
                        rgb_t = tuple(int(hex_c.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
                        cx, cy = int(hx * w_img), int(hy * h_img)
                        cv2.line(rgba, (max(4, cx - w_img // 6), cy), (min(w_img - 5, cx + w_img // 6), cy), (*rgb_t, 255), max(4, min(h_img, w_img) // 28))
                    pred_bgr, _, ms = engine.predict_scribble(gray_u8, rgba, guided_radius=max(3, rad))

                st.session_state["col_last_name"] = name
                st.session_state["col_res"] = (pred_bgr, matches, ms, method)
            except Exception as exc:
                st.error(str(exc))
                st.stop()

        pred_bgr, matches, ms, used_m = st.session_state["col_res"]
        render_compare_slider(encode_image_b64(gray_u8, "png"), encode_image_b64(pred_bgr, "png"), "Grayscale Input", f"Predicted ({used_m})")

        if has_gt:
            met = compute_image_metrics(src, pred_bgr, ms)
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("MAE", met["mae"])
            k2.metric("MSE", met["mse"])
            k3.metric("PSNR", f"{met['psnr']} dB")
            k4.metric("SSIM", met["ssim"])
            k5.metric("CIE76 ΔE", met["delta_e"])
            k6.metric("Time", f"{ms:.1f} ms")
            c_gt, c_err = st.columns(2)
            with c_gt:
                show_img(src, caption="Original Ground Truth")
            with c_err:
                show_img(data_url_to_bgr(make_error_heatmap_b64(src, pred_bgr)), caption="ΔE Color Error Heatmap")
        else:
            st.metric("Inference Time", f"{ms:.1f} ms")

        if matches:
            st.markdown("**Top Matched Training Exemplars (Explainable Classical ML):**")
            mcols = st.columns(min(5, len(matches)))
            for i, mt in enumerate(matches[:5]):
                with mcols[i]:
                    if dm.has_color_file(mt["filename"]):
                        show_img(dm.load_color_bgr(mt["filename"]), caption=f"{mt['filename']} (sim {mt['similarity']})")
                    else:
                        st.caption(f"Bank exemplar `{mt['filename']}`  \nsim `{mt['similarity']}`")

        st.download_button("Download Colorized PNG", bgr_to_png_bytes(pred_bgr), f"colorized_{used_m}.png", "image/png")


# ---------------------------------------------------------------------------
# 15. Old Photo Restoration
# ---------------------------------------------------------------------------
elif section == "Old Photo Restoration":
    st.title("Old Photo Restoration")
    st.warning(
        "**Restoration vs Colorization:** Traditional restoration removes noise, scratches, blur, and fading from the tonal record. "
        "Missing historical colors **cannot** be recovered exactly — use the Combined Pipeline if you also want ML-predicted plausible colorization."
    )
    src, name, _ = require_active()
    ctrl, view = st.columns([1, 2.2])
    with ctrl:
        if st.button("Simulate Vintage Damage First", width="stretch"):
            dmg, _ = synthesize_old_photo_damage(src, mode="vintage_combo")
            set_active_image(dmg, f"vintage_{name}", "upload", "simulated_damage")
            st.rerun()
        auto_d = st.checkbox("Auto-Detect Scratches & Dust", True)
        en_inp = st.checkbox("Inpaint Detected / Uploaded Mask", True)
        sens = st.slider("Defect Sensitivity", 10, 100, 42, 2)
        inp_algo = st.selectbox("Inpainting Method", ["telea", "ns"])
        mask_up = st.file_uploader("Optional custom defect mask PNG", type=["png", "jpg"], key="res_mask_up")
        en_med = st.checkbox("Median Filter (Salt & Pepper)", False)
        en_gau = st.checkbox("Gaussian Denoising", False)
        en_nlm = st.checkbox("Non-Local Means Denoising", True)
        nlm_h = st.slider("NLM Strength (h)", 1.5, 20.0, 9.0, 0.5)
        en_wb = st.checkbox("Gray-World White Balance", True)
        en_lvl = st.checkbox("Auto-Levels (Faded Print)", True)
        en_he = st.checkbox("Histogram Equalization (Y)", False)
        en_cl = st.checkbox("CLAHE Contrast Enhancement", True)
        cl_clip = st.slider("CLAHE Clip Limit", 0.5, 6.0, 1.6, 0.1)
        en_deb = st.checkbox("Regularized Wiener Deblur", False)
        en_us = st.checkbox("Unsharp Mask Sharpening", True)
        out_gray = st.checkbox("Output Restored Grayscale", False)

    user_mask = None
    if mask_up is not None:
        m_bgr = decode_bytes_to_bgr(mask_up.getvalue())
        user_mask = (ensure_gray(m_bgr) > 20).astype(np.uint8) * 255

    res = restore_old_photo(src, {
        "auto_detect_defects": auto_d, "enable_inpaint": en_inp, "defect_sensitivity": sens,
        "inpaint_method": inp_algo, "enable_median": en_med, "enable_gaussian": en_gau,
        "enable_nlm": en_nlm, "nlm_h": nlm_h, "enable_white_balance": en_wb,
        "enable_auto_levels": en_lvl, "enable_he": en_he, "enable_clahe": en_cl,
        "clahe_clip": cl_clip, "enable_deblur": en_deb, "enable_unsharp": en_us,
        "output_grayscale": out_gray,
    }, user_mask=user_mask)

    with view:
        render_compare_slider(encode_image_b64(src, "png"), encode_image_b64(res["restored_bgr"], "png"), "Original", "Restored")
        c1, c2, c3 = st.columns(3)
        c1.image(bgr_to_rgb(src), caption="Original", width="stretch")
        c2.image(res["defect_mask"], caption=f"Defect Mask ({res['diagnostics']['defect_percent']}%)", width="stretch")
        c3.image(bgr_to_rgb(res["restored_bgr"]), caption=f"Restored ({res['elapsed_ms']} ms)", width="stretch")
        d = res["diagnostics"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Contrast STD", f"{d['before_contrast_std']} → {d['after_contrast_std']}")
        k2.metric("Entropy", f"{d['before_entropy']} → {d['after_entropy']}")
        k3.metric("Sharpness", f"{d['before_sharpness']} → {d['after_sharpness']}")
        k4.metric("Inpainted Pixels", f"{d['defect_pixels']:,}")
        st.caption("**Applied steps:** " + (" → ".join(res["applied_steps"]) or "None"))
        st.download_button("Download Restored PNG", bgr_to_png_bytes(res["restored_bgr"]), "restored_photo.png", "image/png")


# ---------------------------------------------------------------------------
# 16. Combined Restoration Pipeline
# ---------------------------------------------------------------------------
elif section == "Combined Restoration Pipeline":
    st.title("Combined Restoration & Colorization Pipeline")
    src, _, _ = require_active()
    ctrl, view = st.columns([1, 2.2])
    with ctrl:
        opts = {
            "stage_analyze": st.checkbox("1. Quality Analysis", True),
            "stage_denoise": st.checkbox("2. Noise Removal (NLM)", True),
            "stage_scratches": st.checkbox("3. Scratch Reduction (Inpaint)", True),
            "stage_contrast": st.checkbox("4. Contrast Enhancement (CLAHE)", True),
            "stage_sharpen": st.checkbox("5. Sharpening (Unsharp)", True),
            "stage_gray_preview": st.checkbox("6. Grayscale Preview", True),
            "stage_colorize": st.checkbox("7. Non-DL Colorization", True),
            "color_method": st.selectbox("Colorizer Method", ["exemplar_knn", "ridge_ml", "welsh_single"]),
            "denoise_strength": st.slider("Denoise Strength", 1.5, 18.0, 4.5, 0.5),
            "saturation": st.slider("Color Saturation", 0.4, 2.0, 1.15, 0.05),
        }
    out = run_combined_pipeline(src, opts, color_engine=engine, dataset_manager=dm)
    with view:
        st.caption(f"Total pipeline runtime: {out['total_ms']} ms")
        render_compare_slider(out["input_image"], out["final_image"], "Uploaded Input", "Final Output")
        st.info(out["disclaimer"])
        st.subheader("Stage-by-Stage Progression")
        img_stages = [s for s in out["stages"] if s["image"]]
        scols = st.columns(min(4, max(1, len(img_stages))))
        for i, stg in enumerate(img_stages):
            with scols[i % len(scols)]:
                show_img(data_url_to_bgr(stg["image"]), caption=f"{stg['title']} ({stg['latency_ms']} ms)")
                st.caption(stg["note"])
        c1, c2 = st.columns(2)
        c1.download_button("Download Final PNG", bgr_to_png_bytes(data_url_to_bgr(out["final_image"])), "pipeline_final.png", "image/png")
        c2.download_button("Download Restored Gray PNG", bgr_to_png_bytes(data_url_to_bgr(out["restored_gray_image"])), "pipeline_gray.png", "image/png")


# ---------------------------------------------------------------------------
# 17. Evaluation & Dataset Gallery
# ---------------------------------------------------------------------------
elif section == "Evaluation":
    st.title("Evaluation & Dataset Gallery")
    tab_metrics, tab_gallery, tab_batch = st.tabs(["Model Evaluation (Unseen Test)", "Dataset Gallery & Audit", "Batch Colorization"])

    with tab_metrics:
        ev = load_json_if_exists(str(config.EVAL_RESULTS_PATH))
        hist = load_json_if_exists(str(config.TRAINING_HISTORY_PATH))
        if not ev:
            st.warning("Run `python training/train_colorizer.py` to generate evaluation results.")
        else:
            st.success(f"All metrics computed strictly on the held-out unseen **10% test split ({ev['test_split_total']} images)** — zero data leakage, zero deep learning.")
            labels = {
                "exemplar_knn": "Exemplar KNN + Guided Filter",
                "ridge_ml": "Multi-Scale Ridge ML",
                "zero_chroma_baseline": "Zero-Chroma Baseline (Gray)",
                "welsh_single": "Welsh (2002) Single Exemplar",
            }
            rows = [{"Method": labels.get(k, k), **v} for k, v in ev["summary"].items()]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**PSNR Comparison (Higher is Better)**")
                st.bar_chart(pd.DataFrame(rows).set_index("Method")[["psnr"]], color="#2dd4bf")
            with c2:
                st.markdown("**MAE Comparison (Lower is Better)**")
                st.bar_chart(pd.DataFrame(rows).set_index("Method")[["mae"]], color="#38bdf8")

            if hist:
                hc1, hc2 = st.columns(2)
                with hc1:
                    bt, bs = hist["exemplar_best"]["tau"], hist["exemplar_best"]["sigma_l"]
                    k_df = pd.DataFrame([r for r in hist["exemplar_sweep"] if r["tau"] == bt and r["sigma_l"] == bs]).set_index("k")[["val_ab_mae"]]
                    st.markdown(f"**Exemplar KNN Sweep (τ={bt}, σL={bs})**")
                    st.line_chart(k_df, color="#2dd4bf")
                with hc2:
                    r_df = pd.DataFrame(hist["ridge_sweep"])
                    r_df["alpha_lbl"] = r_df["alpha"].astype(str)
                    st.markdown("**Ridge ML Regularization Curve (ab MAE)**")
                    st.line_chart(r_df.set_index("alpha_lbl")[["train_ab_mae", "val_ab_mae"]])

            st.subheader("Live Multi-Method Test Image Comparator")
            pool = dm.available_filenames("test")
            cmp_fn = st.selectbox("Select unseen test image", pool[:40])
            if st.button("Compare All 4 Methods Live", type="primary"):
                gt = dm.load_color_bgr(cmp_fn)
                g = ensure_gray(gt)
                lf = gray_u8_to_lab_l(g)
                z_bgr = cv2.cvtColor(lab_float_to_rgb_u8(np.stack([lf, np.zeros_like(lf), np.zeros_like(lf)], axis=-1)), cv2.COLOR_RGB2BGR)
                r_bgr, r_ms = engine.predict_ridge_ml(g, saturation=1.0, guided_radius=6)
                e_bgr, _, e_ms = engine.predict_exemplar_knn(g, saturation=1.0, guided_radius=6, exclude_filename=cmp_fn)
                w_bgr, _, w_ms = engine.predict_welsh_single(g, dm, saturation=1.0, guided_radius=6, exclude_filename=cmp_fn)
                cols = st.columns(6)
                items = [
                    ("Ground Truth", gt, None),
                    ("Grayscale", ensure_bgr(g), None),
                    ("Zero-Chroma", z_bgr, compute_image_metrics(gt, z_bgr)),
                    ("Ridge ML", r_bgr, compute_image_metrics(gt, r_bgr, r_ms)),
                    ("Exemplar KNN", e_bgr, compute_image_metrics(gt, e_bgr, e_ms)),
                    ("Welsh (2002)", w_bgr, compute_image_metrics(gt, w_bgr, w_ms)),
                ]
                for col, (lbl, im, met) in zip(cols, items):
                    with col:
                        show_img(im, caption=lbl)
                        if met:
                            st.caption(f"PSNR `{met['psnr']}`  \nSSIM `{met['ssim']}`  \nMAE `{met['mae']}`")

    with tab_gallery:
        ds = dm.get_summary()
        c = ds.get("split_counts", {})
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Color / Gray Pairs", f"{ds.get('matching_pairs', 0):,}")
        g2.metric("Train (80%)", f"{c.get('train', 0):,}")
        g3.metric("Validation (10%)", f"{c.get('val', 0):,}")
        g4.metric("Test Unseen (10%)", f"{c.get('test', 0):,}")
        st.caption(f"Corrupt: `{ds.get('corrupt_color_count', 0)}` • Exact MD5 duplicates excluded: `{ds.get('duplicate_count', 0)}` • Originals modified: **NO**")
        if dm.sample_mode:
            st.info("Cloud deployment mode: displaying the 24 bundled unseen test pairs (`sample_dataset/`). Full 7,129-pair audit metrics remain preserved in `data/dataset_audit.json`.")
        split_pick = "test" if dm.sample_mode else st.selectbox("Split", ["test", "val", "train", "duplicates"])
        items = dm.available_filenames(split_pick)[:16]
        cols = st.columns(4)
        for i, fn in enumerate(items):
            with cols[i % 4]:
                c_img = dm.load_color_bgr(fn)
                g_img = dm.load_gray(fn, dynamic=False)
                show_img(np.hstack([c_img, ensure_bgr(g_img)]), caption=f"{fn} (color | gray)")

    with tab_batch:
        b_method = st.selectbox("Batch Method", ["exemplar_knn", "ridge_ml", "welsh_single"], key="batch_m")
        b_n = st.slider("Number of unseen test images", 2, min(12, len(dm.available_filenames("test"))), min(6, len(dm.available_filenames("test"))))
        if st.button("Run Batch Colorization", type="primary"):
            pool = dm.available_filenames("test")[:b_n]
            mets = []
            for fn in pool:
                gt = dm.load_color_bgr(fn)
                g = ensure_gray(gt)
                if b_method == "ridge_ml":
                    pr, ms = engine.predict_ridge_ml(g, saturation=1.05)
                elif b_method == "welsh_single":
                    pr, _, ms = engine.predict_welsh_single(g, dm, saturation=1.05, exclude_filename=fn)
                else:
                    pr, _, ms = engine.predict_exemplar_knn(g, saturation=1.05, exclude_filename=fn)
                m = compute_image_metrics(gt, pr, ms)
                mets.append(m)
                cc = st.columns(3)
                cc[0].image(g, caption=f"{fn} — Gray", width="stretch")
                cc[1].image(bgr_to_rgb(pr), caption=f"Predicted (PSNR {m['psnr']} dB)", width="stretch")
                cc[2].image(bgr_to_rgb(gt), caption=f"Ground Truth ({ms:.1f} ms)", width="stretch")
            st.success(
                f"Batch Aggregate ({len(mets)} imgs): "
                f"MAE {np.mean([x['mae'] for x in mets]):.3f} • "
                f"PSNR {np.mean([x['psnr'] for x in mets]):.2f} dB • "
                f"SSIM {np.mean([x['ssim'] for x in mets]):.4f} • "
                f"Time {np.mean([x['inference_ms'] for x in mets]):.1f} ms"
            )


# ---------------------------------------------------------------------------
# 18. About Project
# ---------------------------------------------------------------------------
else:
    st.title("About Project")
    m = config.PROJECT_META
    st.markdown(f"### {m['title']}")
    st.markdown(
        f"""
        - **Student:** {m['student']} ({m['program']})
        - **Course:** {m['course']}
        - **Dataset:** [{m['dataset_name']}]({m['dataset_url']}) — `7,129` RGB/Gray `.jpg` pairs (`7,123` unique after excluding 6 exact MD5 duplicates; originals untouched).
        - **Colorization Paradigm:** **{m['colorization_paradigm']}** (zero neural networks, zero PyTorch/TensorFlow/Keras).
        - **Deployment Entrypoints:** `streamlit_app.py` (Streamlit Community Cloud) and `app.py` / `wsgi.py` (Flask / Gunicorn).
        """
    )
    st.subheader("Model Card")
    st.markdown(
        """
        - **Exemplar KNN + Guided Filter** (`models/exemplar_colorizer.npz`, 16.95 MB): 260-dim spatial/gradient/histogram descriptor over 5,698 training images (11,396 effective layouts with horizontal flip augmentation) + `32×32` LAB prototype blending + He et al. (2013) edge-preserving Guided Filter.
        - **Multi-Scale Ridge Regression** (`models/ridge_colorizer.npz`, 1.5 KB): Exact closed-form NumPy Ridge regression over 26 multi-scale luminance, spatial, and texture features.
        - **Welsh (2002) & Reference Transfer:** KD-Tree luminance-neighborhood color transfer.
        - **Levin et al. (SIGGRAPH 2004):** Sparse linear least-squares optimization colorization (`scipy.sparse.linalg.spsolve`).
        """
    )
    st.subheader("Honest Academic Limitations")
    st.markdown(
        """
        1. Classical non-DL colorization predicts *plausible* colors from luminance and landscape layout priors — it cannot perform deep semantic recognition or guarantee recovery of exact historical colors.
        2. Traditional restoration excels at grain, thin scratches, dust specks, fading, and mild blur, but cannot reconstruct large missing regions or severely torn structures.
        """
    )
