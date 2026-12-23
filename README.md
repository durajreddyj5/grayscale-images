# AI-Based Intelligent Image Processing, Restoration & Colorization System

**Course:** DSC4019 — Digital Image Processing (M.Tech Data Science Mini-Project)  
**Student:** Duraj Reddy  
**Dataset:** [Landscape Image Colorization (`theblackmamba31`)](https://www.kaggle.com/datasets/theblackmamba31/landscape-image-colorization)  
**Colorization & Restoration Paradigm:** **Non-Deep-Learning Classical ML, Digital Image Processing & Optimization** (zero neural networks, zero PyTorch/TensorFlow/Keras dependency)

---

## Key Design Guarantee

Per explicit project direction, **no deep learning models** are used anywhere in this system. Instead, the grayscale-to-color module implements **five genuine, interpretable, classical computer vision & machine learning algorithms** trained strictly on the 80% training split and evaluated honestly on the unseen 10% test split.

---

## 1. Dataset Audit (`data/dataset_audit.json` & `data/splits.json`)

The original dataset inside `Dataset/landscape Images/` is **strictly read-only** — zero files are deleted, moved, renamed, or overwritten.

| Property | Measured Value |
|---|---|
| Color images (`Dataset/landscape Images/color`) | **7,129** (`.jpg`, RGB) |
| Matching gray images (`Dataset/landscape Images/gray`) | **7,129** (`.jpg`, L) |
| Corrupt images (color / gray) | **0 / 0** |
| Resolution mismatches | **0** |
| Exact MD5 duplicate pairs (excluded from split leakage) | **6** (`234/2202`, `3064/1763`, `4252/3827`, `5046/5045`, `5778/2833`, `928/2797`) |
| Valid unique image pairs | **7,123** |
| Unique resolutions | **18** (7,106 are `150×150`, width fixed `150`, height `72–150`) |
| Train / Validation / Test split (`seed=42`, 80/10/10) | **5,698 / 712 / 713** |
| Gray-vs-Color consistency (200 sampled pairs) | MAE vs BT.601 gray: **0.147**; vs CIE LAB `L`: **7.753** |

> Because the provided `gray/` images follow BT.601 luminance rather than sRGB-gamma CIE LAB `L`, the colorization pipeline dynamically extracts aligned CIE LAB `L` from original color images during fitting and evaluation while preserving all original `gray/` files untouched for inspection in the Dataset Gallery.

Re-run the audit safely at any time:
```bash
python training/audit_dataset.py
```

---

## 2. Integrated Dashboard Modules (18 Sidebar Sections)

1. **Dashboard** — Live KPIs, dataset split stats, model benchmark chart, unseen test quick-loader.
2. **Image Upload** — Drag-and-drop uploader, resolution/mode/quality inspection, synthetic vintage damage generator.
3. **Image Enhancement** — Brightness/contrast, Gamma, Log transform, Negative, Percentile stretch, Bit-plane slicing.
4. **Histogram Analysis** — Grayscale & RGB histograms + CDF overlay, Global HE (Y), per-channel RGB HE, CLAHE.
5. **Filtering** — Noise simulator (Gaussian, Salt & Pepper, Speckle) + Mean, Gaussian, Median, Bilateral, Non-Local Means.
6. **Sharpening** — Unsharp masking, High-boost, Laplacian, Sobel gradient boost.
7. **Frequency Analysis** — 2D FFT log-magnitude/phase spectrum, Ideal/Butterworth/Gaussian LPF/HPF/BPF, radial power profile.
8. **Compression** — JPEG, WebP, PNG lossless, SVD low-rank approximation, compression ratio, bpp, PSNR/SSIM curve.
9. **Segmentation** — Global, Otsu, Adaptive Mean/Gaussian, K-Means color quantization & palette, Watershed.
10. **Edge Detection** — Canny, Sobel, Prewitt, Scharr, Roberts Cross, Laplacian of Gaussian (LoG).
11. **Morphological Operations** — Erosion, dilation, opening, closing, gradient, top-hat, black-hat, skeletonization.
12. **Feature Extraction** — HOG descriptor & map, Harris/Shi-Tomasi/ORB keypoints, GLCM texture, log Hu moments, dominant palette.
13. **Intelligent Analytics** — Automated sharpness, noise σ (Immerkær), exposure, dynamic range, color cast, scratch score, prioritized recommendations.
14. **AI Image Colorization (Non-DL Classical ML & Optimization)** —
    - **Exemplar KNN + Luminance-Weighted LAB + Guided Filter** (`models/exemplar_colorizer.npz`, 16.95 MB): Matches query & horizontally flipped 260-dim spatial-texture descriptor against all 5,698 train exemplars (11,396 effective layouts), blends top-K `32×32` LAB prototypes weighted by cosine similarity × luminance proximity, upsamples via He et al. (2013) O(N) edge-preserving Guided Filter against full-resolution `L`, reconstructs LAB→RGB.
    - **Multi-Scale Ridge Regression** (`models/ridge_colorizer.npz`, 1.5 KB): Exact closed-form NumPy Ridge regression over 26 spatial/multi-scale gradient/texture features predicting `(a, b)`.
    - **Single-Best Welsh et al. (2002) Transfer**: Classic KD-Tree luminance-neighborhood color transfer from the closest training photo.
    - **User-Guided Color Reference Transfer**: Upload or pick any color reference photograph.
    - **Levin, Lischinski & Weiss (SIGGRAPH 2004) Scribble Colorization**: Paint coarse color strokes directly on the grayscale canvas; solves the exact sparse luminance-weighted linear system via `scipy.sparse.linalg.spsolve`.
15. **Old Photo Restoration** — Auto scratch/dust detection (top-hat/black-hat + component shape filter), interactive paint mask canvas, Telea/Navier-Stokes inpainting, Median, Gaussian, Non-Local Means, Gray-World White Balance, Auto-Levels, HE/CLAHE, Regularized Wiener Deblur, Unsharp Masking.
16. **Combined Restoration Pipeline** — Independently toggleable 8-stage workflow from Quality Analysis → Denoise → Scratch Removal → Contrast → Sharpen → Grayscale Preview → Classical ML Colorization with intermediate strip previews & latency per stage.
17. **Evaluation & Dataset Gallery** — Real unseen 713-image test metrics, validation hyperparameter curves, live multi-method comparator, searchable read-only Dataset Gallery across splits, and Batch Colorization runner.
18. **About Project** — Architecture, methodology, dataset citation, and honest limitations.

---

## 3. Unseen Test-Split Evaluation Results (`models/evaluation_results.json`)

Strictly evaluated on held-out unseen test images (zero overlap with training exemplars or Ridge regression pixels; saturation = 1.0, guided radius = 6):

| Method | Test Images | MAE ↓ | MSE ↓ | PSNR ↑ (dB) | SSIM ↑ | CIE76 ΔE ↓ | ab MAE ↓ | Inference Time ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exemplar KNN + Guided Filter** | **713** | **12.715** | **415.578** | **24.098** | **0.9461** | **13.887** | **8.650** | **5.811 ms** |
| Multi-Scale Ridge ML | 713 | 13.047 | 437.423 | 23.817 | 0.9444 | 14.271 | 8.866 | 3.232 ms |
| Zero-Chroma Baseline (Gray) | 713 | 14.151 | 533.859 | 23.287 | 0.9446 | 15.317 | 9.468 | 1.093 ms |
| Welsh (2002) Single Exemplar | 180 | 15.127 | 613.451 | 22.587 | 0.9254 | 16.429 | 10.150 | 22.345 ms |

Best validation-tuned hyperparameters (`models/training_history.json`):
- **Exemplar KNN**: `K=45`, `τ=0.14`, `σ_L=16.0` (val `ab` MAE `8.582`)
- **Ridge ML**: `α=25000.0` (val `ab` MAE `8.7881`)

Re-fit & re-evaluate anytime:
```bash
python training/train_colorizer.py
```

---

## 4. Running Locally

```bash
pip install -r requirements.txt
python training/audit_dataset.py     # Optional (already generated in data/)
python training/train_colorizer.py   # Optional (already generated in models/)
python app.py                        # Opens on http://127.0.0.1:5000
```

Production WSGI check:
```bash
gunicorn wsgi:app --bind 0.0.0.0:5000 --workers 1 --threads 4 --timeout 120
```

---

## 5. Deployment on Streamlit Community Cloud (Recommended — Free Tier)

This repository includes a complete Streamlit entrypoint ([`streamlit_app.py`](streamlit_app.py)) with all 18 sections reusing `core/`, plus a dark theme config (`.streamlit/config.toml`) and a bundled 24-pair unseen test demo subset (`sample_dataset/`, `632 KB`).

### Deploy Steps
1. Open https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Yup, I have an app**.
3. Fill in:
   - **Repository:** `durajreddyj5/grayscale-images`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
4. (Optional) Under **Advanced settings**, choose Python `3.12`.
5. Click **Deploy!** — Streamlit installs `requirements.txt` and launches the live app with the 16.97 MB classical ML models (`models/`) pre-loaded.

### Local Streamlit Run
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Alternative: Flask / Gunicorn (Local or Render)
The full Flask backend (`app.py`, `wsgi.py`, `Procfile`, `render.yaml`) remains intact alongside Streamlit:
```bash
python app.py
# or production WSGI:
gunicorn wsgi:app --bind 0.0.0.0:5000 --workers 1 --threads 4 --timeout 120
```

---

## 6. Honest Academic Limitations

1. **Colorization vs Historical Truth:** Colorization predicts *plausible* natural colors conditioned on luminance and landscape layout priors. Exact historical colors cannot be recovered uniquely from grayscale pixels.
2. **Non-DL Trade-offs:** Without deep semantic object segmentation, rare or unusual scenes (indoor portraits, distinct man-made objects) receive softer, more conservative colors from Exemplar KNN / Ridge ML. Use **Color Reference Transfer** or **Levin (2004) Scribbles** for crisp user-directed color control.
3. **Restoration Scope:** Traditional denoising, morphological inpainting, CLAHE, and unsharp masking excel at mild grain, thin scratches, dust specks, and print fading, but cannot hallucinate severely missing facial geometry or large torn sections.
