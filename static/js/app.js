/* Integrated DIP Studio — Vanilla JS Controller (Zero React / Zero Deep Learning) */
(() => {
  const { esc, toast, downloadDataUrl, createCompareSlider, setupPainter, drawHistogram, drawLineChart, drawBarChart } = window.DIPWidgets;

  const state = {
    activeSection: "dashboard",
    overview: null,
    activeImage: null, // { kind: 'upload'|'dataset', image_id?, dataset_filename?, name, preview_url, gray_preview_url, metadata, quality, split? }
    pickerMode: "active", // 'active' | 'color_ref' | 'eval_compare'
    modalSplit: "test",
    modalPage: 1,
    modalSearch: "",
    gallerySplit: "test",
    galleryPage: 1,
    gallerySearch: "",
    scribblePainter: null,
    maskPainter: null,
    evalLoaded: false,
    lastColorResult: null,
    lastRestoreResult: null,
    lastPipelineResult: null,
    colorRefDatasetFilename: null,
    colorRefFile: null,
  };

  const SECTION_META = {
    dashboard: ["Dashboard", "System overview, real dataset audit, and classical ML model benchmarks"],
    upload: ["Image Upload", "Upload an image or select a read-only sample from the Landscape dataset"],
    enhancement: ["Image Enhancement", "Brightness/contrast, gamma, log transform, negative, stretching & bit-planes"],
    histogram: ["Histogram Analysis", "Grayscale & RGB intensity distributions, CDF, Global HE & CLAHE"],
    filtering: ["Filtering", "Mean, Gaussian, Median, Bilateral & Non-Local Means denoising with noise simulator"],
    sharpening: ["Sharpening", "Unsharp masking, high-boost, Laplacian & Sobel gradient enhancement"],
    frequency: ["Frequency Analysis", "2D FFT magnitude/phase spectrum, ideal/Butterworth/Gaussian frequency filters"],
    compression: ["Compression", "JPEG, WebP, PNG & SVD low-rank approximation with ratio and PSNR curves"],
    segmentation: ["Segmentation", "Global, Otsu, Adaptive thresholding, K-Means clustering & Watershed"],
    edges: ["Edge Detection", "Canny, Sobel, Prewitt, Scharr, Roberts Cross & Laplacian of Gaussian"],
    morphology: ["Morphological Operations", "Erosion, dilation, opening, closing, gradient, top/black-hat & skeleton"],
    features: ["Feature Extraction", "HOG descriptor, Harris/Shi-Tomasi/ORB keypoints, GLCM, Hu moments & palette"],
    analytics: ["Intelligent Analytics", "Automated image quality assessment & recommended processing pipeline"],
    colorization: ["AI Image Colorization", "Non-deep-learning classical ML, exemplar transfer & Levin (2004) optimization"],
    restoration: ["Old Photo Restoration", "Noise, scratch inpainting, fading, contrast & blur restoration (non-DL)"],
    pipeline: ["Combined Restoration Pipeline", "Stage-toggleable end-to-end restoration followed by classical ML colorization"],
    evaluation: ["Evaluation & Dataset Gallery", "Real unseen 713-image test metrics, sweep curves, gallery & batch processing"],
    about: ["About Project", "DSC4019 Digital Image Processing — Duraj Reddy, M.Tech Data Science"],
  };

  // Helper: Loading bar + API wrapper
  let pendingRequests = 0;
  function setLoading(delta) {
    pendingRequests = Math.max(0, pendingRequests + delta);
    document.getElementById("loadingBar")?.classList.toggle("hidden", pendingRequests === 0);
  }

  async function apiFetch(url, options = {}) {
    setLoading(1);
    try {
      const res = await fetch(url, options);
      const data = await res.json();
      if (!res.ok || data.ok === false) {
        throw new Error(data.error || `Request failed (${res.status})`);
      }
      return data;
    } finally {
      setLoading(-1);
    }
  }

  function sourcePayload(extra = {}) {
    if (!state.activeImage) {
      throw new Error("Please upload an image or pick one from the Dataset Gallery first.");
    }
    const base = state.activeImage.kind === "dataset"
      ? { dataset_filename: state.activeImage.dataset_filename }
      : { image_id: state.activeImage.image_id };
    return { ...base, ...extra };
  }

  function updateActiveChip() {
    const thumb = document.getElementById("activeThumb");
    const nameEl = document.getElementById("activeImageName");
    const metaEl = document.getElementById("activeImageMeta");
    if (!state.activeImage) {
      thumb.classList.add("hidden");
      nameEl.textContent = "No image selected";
      metaEl.textContent = "Upload or pick a dataset sample";
      return;
    }
    const m = state.activeImage.metadata || {};
    thumb.src = state.activeImage.preview_url;
    thumb.classList.remove("hidden");
    nameEl.textContent = state.activeImage.name;
    const sp = state.activeImage.split ? ` • ${state.activeImage.split}` : "";
    metaEl.textContent = `${m.width || "?"}×${m.height || "?"}${m.is_grayscale ? " • Gray" : " • RGB"}${sp}`;

    // Refresh painter base images when active image changes
    const scImg = document.getElementById("scribbleBaseImg");
    if (scImg) {
      scImg.src = state.activeImage.gray_preview_url;
      state.scribblePainter?.clear();
    }
    const rsImg = document.getElementById("restoreMaskBaseImg");
    if (rsImg) {
      rsImg.src = state.activeImage.preview_url;
      state.maskPainter?.clear();
    }
    const colEmpty = document.getElementById("colPreviewHint");
    if (colEmpty) colEmpty.classList.add("hidden");
    const colGrayPrev = document.getElementById("colGrayPreviewImg");
    if (colGrayPrev) { colGrayPrev.src = state.activeImage.gray_preview_url; colGrayPrev.classList.remove("hidden"); }
    const upPrev = document.getElementById("uploadActivePreview");
    if (upPrev) renderUploadActiveCard();
  }

  async function uploadFile(file) {
    const fd = new FormData();
    fd.append("file", file);
    const data = await apiFetch("/api/upload", { method: "POST", body: fd });
    state.activeImage = {
      kind: "upload",
      image_id: data.image_id,
      name: data.metadata.filename,
      preview_url: data.preview_url,
      gray_preview_url: data.gray_preview_url,
      metadata: data.metadata,
      quality: data.quality,
    };
    updateActiveChip();
    toast(`Loaded ${data.metadata.filename} (${data.metadata.width}×${data.metadata.height})`, "ok");
    return data;
  }

  async function selectDatasetImage(filename, quiet = false) {
    const data = await apiFetch("/api/select_dataset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename }),
    });
    state.activeImage = {
      kind: "dataset",
      dataset_filename: filename,
      name: filename,
      split: data.split,
      preview_url: data.preview_url,
      gray_preview_url: data.gray_preview_url,
      metadata: data.metadata,
      quality: data.quality,
    };
    updateActiveChip();
    if (!quiet) toast(`Selected dataset sample ${filename} (${data.split})`, "ok");
    return data;
  }

  function navigate(section) {
    if (!SECTION_META[section]) return;
    state.activeSection = section;
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.section === section));
    document.querySelectorAll(".panel-view").forEach((v) => v.classList.toggle("active", v.id === `view-${section}`));
    const [title, sub] = SECTION_META[section];
    document.getElementById("pageTitle").textContent = title;
    document.getElementById("pageSubtitle").textContent = sub;
    document.getElementById("sidebar").classList.remove("open");

    if (section === "evaluation" && !state.evalLoaded) loadEvaluationDashboard();
    if (section === "analytics" && state.activeImage) runDipModule("analytics");
  }

  // ---------------------------------------------------------------------------
  // 1. Dashboard View
  // ---------------------------------------------------------------------------
  function renderDashboard() {
    const el = document.getElementById("view-dashboard");
    const ov = state.overview || {};
    const ds = ov.dataset || {};
    const md = ov.models || {};
    const ev = md.eval_summary || {};
    const ex = md.exemplar_knn || {};
    const rg = md.ridge_ml || {};
    const exEval = ev.exemplar_knn || {};
    const counts = ds.split_counts || { train: 0, val: 0, test: 0 };

    el.innerHTML = `
      <div class="hero">
        <div>
          <div class="row">
            <span class="badge badge-teal">DSC4019 Mini-Project</span>
            <span class="badge badge-blue">Non-Deep-Learning Classical ML</span>
            <span class="badge badge-green">Dataset Read-Only</span>
          </div>
          <h2>${esc(window.__PROJECT_META__.title)}</h2>
          <p>
            Unified workbench combining <strong>11 traditional digital image processing &amp; analysis modules</strong>,
            <strong>old photograph restoration</strong>, and <strong>non-deep-learning grayscale colorization</strong>
            (Spatial-Texture Exemplar KNN + Guided Filter, Multi-Scale Ridge Regression, Welsh 2002 Transfer &amp; Levin 2004 Optimization).
          </p>
          <div class="row mt-2">
            <button class="btn btn-primary" data-goto="colorization">Open Image Colorization</button>
            <button class="btn btn-secondary" data-goto="restoration">Open Old Photo Restoration</button>
            <button class="btn btn-secondary" data-goto="pipeline">Combined Pipeline</button>
            <button class="btn btn-secondary" data-goto="evaluation">Evaluation &amp; Gallery</button>
          </div>
        </div>
      </div>

      <div class="grid-4 mt-3">
        <div class="kpi accent">
          <div class="kpi-label">Color / Gray Pairs</div>
          <div class="kpi-value">${(ds.matching_pairs ?? 0).toLocaleString()}</div>
          <div class="kpi-sub">${ds.corrupt_color_count ?? 0} corrupt • ${ds.duplicate_count ?? 0} exact dups excluded</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Train / Val / Test</div>
          <div class="kpi-value" style="font-size:19px;">${counts.train} / ${counts.val} / ${counts.test}</div>
          <div class="kpi-sub">Deterministic 80 / 10 / 10 (seed ${ds.split_seed ?? 42})</div>
        </div>
        <div class="kpi emerald">
          <div class="kpi-label">Exemplar KNN PSNR</div>
          <div class="kpi-value">${exEval.psnr ? `${exEval.psnr} dB` : "Not fitted"}</div>
          <div class="kpi-sub">SSIM ${exEval.ssim ?? "—"} • ΔE ${exEval.delta_e ?? "—"} (${exEval.count ?? 0} unseen test)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Model Footprint</div>
          <div class="kpi-value">${ex.fitted ? `${ex.size_mb} MB` : "—"}</div>
          <div class="kpi-sub">Ridge ${rg.fitted ? `${(rg.size_mb * 1024).toFixed(1)} KB` : "—"} • ~${exEval.inference_ms ?? "—"} ms/img</div>
        </div>
      </div>

      <div class="grid-2 mt-3">
        <div class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">Classical ML Colorization Workflow</h3>
              <p class="card-desc">Zero neural networks • Fully interpretable CIE LAB pipeline</p>
            </div>
            <span class="badge ${ex.fitted ? "badge-green" : "badge-amber"}">${ex.fitted ? "Fitted & Ready" : "Needs Fit"}</span>
          </div>
          <div class="flow-row">
            <span class="flow-step">Color Dataset (7,123 unique)</span><span class="flow-arrow">→</span>
            <span class="flow-step">80/10/10 Split</span><span class="flow-arrow">→</span>
            <span class="flow-step">Dynamic LAB L Input</span><span class="flow-arrow">→</span>
            <span class="flow-step">Exemplar KNN / Ridge / Levin</span><span class="flow-arrow">→</span>
            <span class="flow-step">Guided Filter</span><span class="flow-arrow">→</span>
            <span class="flow-step">LAB → RGB</span>
          </div>
          <div class="notice notice-info mt-2">
            <span>ℹ️</span>
            <span>Per project requirement, <strong>no deep learning models</strong> are used anywhere. Models are fit strictly on the 5,698 training images and evaluated honestly on 713 unseen test images.</span>
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">Unseen Test Split Snapshot</h3>
              <p class="card-desc">Live metrics from models/evaluation_results.json</p>
            </div>
          </div>
          <div class="chart-box"><canvas id="dashPsnrChart"></canvas></div>
        </div>
      </div>

      <div class="card mt-3">
        <div class="card-header">
          <div>
            <h3 class="card-title">Quick Unseen Test Samples</h3>
            <p class="card-desc">Click any landscape image to load it as your active working photo across all 18 modules</p>
          </div>
          <button class="btn btn-secondary btn-sm" id="dashOpenGalleryBtn">Full Dataset Gallery</button>
        </div>
        <div class="picker-grid" id="dashSampleGrid" style="max-height:none;"></div>
      </div>
    `;

    el.querySelectorAll("[data-goto]").forEach((btn) => btn.addEventListener("click", () => navigate(btn.dataset.goto)));
    document.getElementById("dashOpenGalleryBtn")?.addEventListener("click", () => {
      navigate("evaluation");
      setTimeout(() => document.querySelector('#evalTabs [data-tab="gallery"]')?.click(), 60);
    });

    if (ev.exemplar_knn) {
      const lbls = ["Zero-Chroma", "Welsh Single", "Ridge ML", "Exemplar KNN"];
      const vals = [
        ev.zero_chroma_baseline?.psnr || 0,
        ev.welsh_single?.psnr || 0,
        ev.ridge_ml?.psnr || 0,
        ev.exemplar_knn?.psnr || 0,
      ];
      drawBarChart(document.getElementById("dashPsnrChart"), lbls, vals, ["#64748b", "#f59e0b", "#38bdf8", "#2dd4bf"], " dB");
    }

    loadQuickSamples();
  }

  async function loadQuickSamples() {
    const grid = document.getElementById("dashSampleGrid");
    if (!grid) return;
    try {
      const data = await apiFetch("/api/dataset/list?split=test&page=1&page_size=8");
      grid.innerHTML = data.items.map((it) => `
        <button class="thumb-card" data-fn="${esc(it.filename)}">
          <div class="thumb-pair">
            <img src="${it.color_url}" loading="lazy" alt="${esc(it.filename)}" />
            <img src="${it.gray_url}" loading="lazy" alt="${esc(it.filename)} gray" />
          </div>
          <div class="thumb-meta"><span class="mono">${esc(it.filename)}</span><span class="badge badge-teal" style="padding:1px 6px;font-size:9.5px;">test</span></div>
        </button>
      `).join("");
      grid.querySelectorAll(".thumb-card").forEach((b) => {
        b.addEventListener("click", async () => {
          await selectDatasetImage(b.dataset.fn);
        });
      });
      // Automatically pre-load the very first test sample so every module works immediately!
      if (!state.activeImage && data.items.length) {
        await selectDatasetImage(data.items[0].filename, true);
      }
    } catch (err) {
      grid.innerHTML = `<div class="muted">${esc(err.message)}</div>`;
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Image Upload View
  // ---------------------------------------------------------------------------
  function renderUploadView() {
    const el = document.getElementById("view-upload");
    el.innerHTML = `
      <div class="grid-2">
        <div class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">Upload Custom Photograph</h3>
              <p class="card-desc">Supports JPG, JPEG, PNG, BMP, WebP, TIFF (stored temporarily in uploads/, never touching Dataset/)</p>
            </div>
          </div>
          <div class="dropzone" id="uploadDropzone">
            <div class="dropzone-icon">⬆</div>
            <div><strong>Drag &amp; drop an image here</strong></div>
            <div class="muted mt-1">or click to browse files from your computer</div>
          </div>
          <div class="row mt-2">
            <button class="btn btn-secondary" id="uploadPickDsBtn">Pick from Dataset (7,123 unique)</button>
            <button class="btn btn-secondary" id="uploadSimVintageBtn">Simulate Vintage Scratched Photo</button>
          </div>
        </div>
        <div class="card" id="uploadActivePreview"></div>
      </div>
    `;
    const dz = document.getElementById("uploadDropzone");
    dz.addEventListener("click", () => document.getElementById("globalFileInput").click());
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
    dz.addEventListener("drop", async (e) => {
      e.preventDefault(); dz.classList.remove("drag");
      const file = e.dataTransfer.files?.[0];
      if (file) {
        try { await uploadFile(file); } catch (err) { toast(err.message, "err"); }
      }
    });
    document.getElementById("uploadPickDsBtn").addEventListener("click", () => openPickerModal("active"));
    document.getElementById("uploadSimVintageBtn").addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/restore/simulate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(sourcePayload({ mode: "vintage_combo" })),
        });
        state.activeImage = {
          kind: "upload",
          image_id: res.image_id,
          name: res.metadata.filename,
          preview_url: res.preview_url,
          gray_preview_url: res.gray_preview_url,
          metadata: res.metadata,
          quality: res.quality,
        };
        updateActiveChip();
        toast("Generated faded, noisy & scratched demo photo!", "ok");
      } catch (err) { toast(err.message, "err"); }
    });
    renderUploadActiveCard();
  }

  function renderUploadActiveCard() {
    const box = document.getElementById("uploadActivePreview");
    if (!box) return;
    if (!state.activeImage) {
      box.innerHTML = `<div class="empty-state">No active image loaded yet. Upload a photo or choose a sample from the Dataset.</div>`;
      return;
    }
    const m = state.activeImage.metadata || {};
    const q = state.activeImage.quality || {};
    box.innerHTML = `
      <div class="card-header">
        <div>
          <h3 class="card-title">Active Workspace Image</h3>
          <p class="card-desc mono">${esc(state.activeImage.name)}</p>
        </div>
        <span class="badge ${state.activeImage.kind === "dataset" ? "badge-teal" : "badge-blue"}">${esc(state.activeImage.split || state.activeImage.kind)}</span>
      </div>
      <div class="grid-2">
        <div class="stage-frame" style="min-height:180px;"><img src="${state.activeImage.preview_url}" alt="Original" /><span class="stage-caption">Original</span></div>
        <div class="stage-frame" style="min-height:180px;"><img src="${state.activeImage.gray_preview_url}" alt="Grayscale" /><span class="stage-caption">Grayscale</span></div>
      </div>
      <div class="stat-grid mt-2">
        <div class="stat-box"><div class="lbl">Resolution</div><div class="val">${m.width}×${m.height}</div></div>
        <div class="stat-box"><div class="lbl">Color Mode</div><div class="val">${m.is_grayscale ? "Gray" : "RGB"}</div></div>
        <div class="stat-box"><div class="lbl">Quality Score</div><div class="val">${q.overall_score ?? "—"}/100</div></div>
        <div class="stat-box"><div class="lbl">Noise σ</div><div class="val">${q.noise_sigma ?? "—"}</div></div>
        <div class="stat-box"><div class="lbl">Sharpness</div><div class="val">${q.sharpness_label ?? "—"}</div></div>
        <div class="stat-box"><div class="lbl">Entropy</div><div class="val">${q.entropy ?? "—"}</div></div>
      </div>
      <div class="row mt-2">
        <button class="btn btn-primary btn-sm" data-nav="colorization">Colorize</button>
        <button class="btn btn-secondary btn-sm" data-nav="restoration">Restore</button>
        <button class="btn btn-secondary btn-sm" data-nav="pipeline">Combined Pipeline</button>
        <button class="btn btn-secondary btn-sm" data-nav="analytics">Full Analytics</button>
      </div>
    `;
    box.querySelectorAll("[data-nav]").forEach((b) => b.addEventListener("click", () => navigate(b.dataset.nav)));
  }

  // ---------------------------------------------------------------------------
  // 3–13. Classical DIP & Analysis Views (Declarative Specs)
  // ---------------------------------------------------------------------------
  const DIP_SPECS = {
    enhancement: {
      btn: "Apply Enhancement",
      controls: [
        { id: "operation", type: "select", label: "Operation", options: [["gamma", "Gamma Correction"], ["brightness_contrast", "Brightness & Contrast"], ["contrast_stretch", "Percentile Contrast Stretch"], ["log", "Logarithmic Transform"], ["negative", "Photographic Negative"], ["bit_plane", "Bit-Plane Slicing"]] },
        { id: "gamma", type: "range", label: "Gamma (γ)", min: 0.2, max: 3.0, step: 0.05, val: 1.35 },
        { id: "alpha", type: "range", label: "Contrast Gain (α)", min: 0.4, max: 2.5, step: 0.05, val: 1.25 },
        { id: "beta", type: "range", label: "Brightness Offset (β)", min: -80, max: 80, step: 2, val: 12 },
        { id: "low_pct", type: "range", label: "Stretch Low %", min: 0, max: 10, step: 0.5, val: 2 },
        { id: "high_pct", type: "range", label: "Stretch High %", min: 85, max: 100, step: 0.5, val: 98 },
        { id: "bit_plane", type: "range", label: "Bit Plane (0=LSB..7=MSB)", min: 0, max: 7, step: 1, val: 7 },
      ],
    },
    histogram: {
      btn: "Analyze / Apply Histogram",
      controls: [
        { id: "operation", type: "select", label: "Method", options: [["clahe", "CLAHE (LAB Luminance)"], ["equalize", "Global Equalization (Y)"], ["rgb_equalize", "Per-Channel RGB Equalize"], ["analyze", "Analyze Only"]] },
        { id: "clip_limit", type: "range", label: "CLAHE Clip Limit", min: 0.5, max: 8.0, step: 0.1, val: 2.4 },
        { id: "tile_size", type: "range", label: "CLAHE Tile Grid", min: 2, max: 16, step: 1, val: 8 },
      ],
    },
    filtering: {
      btn: "Apply Spatial Filter",
      controls: [
        { id: "add_noise", type: "select", label: "Optional Noise Simulator", options: [["none", "None (Original Image)"], ["gaussian", "Add Gaussian Noise"], ["salt_pepper", "Add Salt & Pepper"], ["speckle", "Add Speckle Noise"]] },
        { id: "noise_amount", type: "range", label: "Noise Strength", min: 5, max: 45, step: 1, val: 18 },
        { id: "filter", type: "select", label: "Filter Type", options: [["gaussian", "Gaussian Smoothing"], ["median", "Median Filter"], ["bilateral", "Bilateral (Edge-Preserving)"], ["mean", "Mean (Box) Filter"], ["nlm", "Non-Local Means"]] },
        { id: "ksize", type: "range", label: "Kernel Size (odd)", min: 3, max: 15, step: 2, val: 5 },
        { id: "sigma", type: "range", label: "Gaussian σ", min: 0.4, max: 4.0, step: 0.1, val: 1.4 },
        { id: "nlm_h", type: "range", label: "NLM Strength (h)", min: 2, max: 22, step: 0.5, val: 10 },
      ],
    },
    sharpening: {
      btn: "Apply Sharpening",
      controls: [
        { id: "operation", type: "select", label: "Algorithm", options: [["unsharp", "Unsharp Masking"], ["highboost", "High-Boost Filtering"], ["laplacian", "Laplacian Sharpening"], ["sobel_boost", "Sobel Gradient Boost"]] },
        { id: "amount", type: "range", label: "Strength / Amount", min: 0.2, max: 3.0, step: 0.1, val: 1.2 },
        { id: "sigma", type: "range", label: "Blur Radius (σ)", min: 0.4, max: 3.5, step: 0.1, val: 1.2 },
      ],
    },
    frequency: {
      btn: "Compute 2D FFT",
      controls: [
        { id: "filter_type", type: "select", label: "Frequency Filter", options: [["none", "Spectrum Only (No Filter)"], ["gaussian_lpf", "Gaussian Low-Pass"], ["gaussian_hpf", "Gaussian High-Pass"], ["butterworth_lpf", "Butterworth Low-Pass"], ["butterworth_hpf", "Butterworth High-Pass"], ["ideal_lpf", "Ideal Low-Pass"], ["ideal_hpf", "Ideal High-Pass"], ["bandpass", "Ideal Band-Pass"]] },
        { id: "cutoff", type: "range", label: "Cutoff D0", min: 5, max: 140, step: 1, val: 36 },
        { id: "cutoff_high", type: "range", label: "Band-Pass High D1", min: 20, max: 200, step: 2, val: 88 },
        { id: "order", type: "range", label: "Butterworth Order (n)", min: 1, max: 6, step: 1, val: 2 },
      ],
    },
    compression: {
      btn: "Run Compression",
      controls: [
        { id: "method", type: "select", label: "Codec / Method", options: [["jpeg", "JPEG (Lossy DCT)"], ["webp", "WebP (Lossy)"], ["png", "PNG (Lossless DEFLATE)"], ["svd", "SVD Low-Rank Approximation"]] },
        { id: "quality", type: "range", label: "Quality (JPEG/WebP/PNG)", min: 5, max: 100, step: 1, val: 45 },
        { id: "svd_rank", type: "range", label: "SVD Rank (k)", min: 1, max: 120, step: 1, val: 24 },
      ],
    },
    segmentation: {
      btn: "Segment Image",
      controls: [
        { id: "method", type: "select", label: "Segmentation Method", options: [["otsu", "Otsu Auto Threshold"], ["global", "Global Binary Threshold"], ["adaptive_mean", "Adaptive Mean"], ["adaptive_gaussian", "Adaptive Gaussian"], ["kmeans", "K-Means Color Clustering"], ["watershed", "Marker-Controlled Watershed"]] },
        { id: "threshold", type: "range", label: "Global Threshold (T)", min: 0, max: 255, step: 1, val: 127 },
        { id: "block_size", type: "range", label: "Adaptive Block Size", min: 3, max: 41, step: 2, val: 11 },
        { id: "k", type: "range", label: "K-Means Clusters (K)", min: 2, max: 10, step: 1, val: 5 },
      ],
    },
    edges: {
      btn: "Detect Edges",
      controls: [
        { id: "method", type: "select", label: "Operator", options: [["canny", "Canny Edge Detector"], ["sobel", "Sobel Gradient"], ["prewitt", "Prewitt Gradient"], ["scharr", "Scharr Gradient"], ["roberts", "Roberts Cross"], ["log", "Laplacian of Gaussian (LoG)"]] },
        { id: "low_threshold", type: "range", label: "Canny Low Threshold", min: 10, max: 200, step: 2, val: 60 },
        { id: "high_threshold", type: "range", label: "Canny High Threshold", min: 40, max: 255, step: 2, val: 150 },
      ],
    },
    morphology: {
      btn: "Apply Morphology",
      controls: [
        { id: "operation", type: "select", label: "Operation", options: [["opening", "Opening"], ["closing", "Closing"], ["erode", "Erosion"], ["dilate", "Dilation"], ["gradient", "Morphological Gradient"], ["tophat", "Top-Hat (Bright Specs)"], ["blackhat", "Black-Hat (Dark Specs)"], ["skeleton", "Skeletonization (Otsu)"]] },
        { id: "kernel_shape", type: "select", label: "Structuring Element", options: [["rect", "Rectangle"], ["ellipse", "Ellipse"], ["cross", "Cross"]] },
        { id: "ksize", type: "range", label: "Kernel Size", min: 3, max: 17, step: 2, val: 5 },
        { id: "iterations", type: "range", label: "Iterations", min: 1, max: 6, step: 1, val: 1 },
        { id: "binarize", type: "checkbox", label: "Apply Otsu Binarization First", checked: false },
      ],
    },
    features: {
      btn: "Extract Features",
      controls: [
        { id: "mode", type: "select", label: "Feature View", options: [["all", "All Features (HOG + Harris + GLCM + Palette)"], ["hog", "HOG Gradient Descriptor"], ["harris", "Harris Corners"], ["shitomasi", "Shi-Tomasi Corners"], ["orb", "ORB Keypoints"]] },
      ],
    },
    analytics: {
      btn: "Run Quality Analysis",
      controls: [],
    },
  };

  function renderDipView(mod) {
    const spec = DIP_SPECS[mod];
    const el = document.getElementById(`view-${mod}`);
    const controlsHtml = spec.controls.map((c) => {
      if (c.type === "select") {
        return `<div class="field"><label class="field-label">${esc(c.label)}</label><select class="input" data-p="${c.id}">${c.options.map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join("")}</select></div>`;
      }
      if (c.type === "checkbox") {
        return `<label class="toggle-row"><span>${esc(c.label)}</span><input type="checkbox" data-p="${c.id}" ${c.checked ? "checked" : ""} /></label>`;
      }
      return `<div class="field"><label class="field-label"><span>${esc(c.label)}</span><span class="field-val" id="val-${mod}-${c.id}">${c.val}</span></label><input type="range" data-p="${c.id}" min="${c.min}" max="${c.max}" step="${c.step}" value="${c.val}" /></div>`;
    }).join("");

    if (mod === "analytics") {
      el.innerHTML = `
        <div class="card">
          <div class="row-between">
            <div>
              <h3 class="card-title">Automated Image Quality &amp; Defect Assessment</h3>
              <p class="card-desc">Measures sharpness (Laplacian variance), noise (Immerkær), exposure, dynamic range, color cast &amp; candidate scratches.</p>
            </div>
            <button class="btn btn-primary" id="run-analytics">${spec.btn}</button>
          </div>
          <div id="out-analytics" class="mt-3"><div class="empty-state">Click "${spec.btn}" to inspect the active image.</div></div>
        </div>
      `;
      document.getElementById("run-analytics").addEventListener("click", () => runDipModule("analytics"));
      return;
    }

    el.innerHTML = `
      <div class="studio-layout">
        <div class="card stack">
          <div class="card-header" style="margin-bottom:2px;">
            <h3 class="card-title">Parameters</h3>
          </div>
          ${controlsHtml}
          <button class="btn btn-primary btn-block" id="run-${mod}">${spec.btn}</button>
        </div>
        <div class="card stack" id="out-${mod}">
          <div class="empty-state">Adjust parameters on the left and click <strong>${spec.btn}</strong>.</div>
        </div>
      </div>
    `;

    el.querySelectorAll('input[type="range"]').forEach((rng) => {
      rng.addEventListener("input", () => {
        const lbl = document.getElementById(`val-${mod}-${rng.dataset.p}`);
        if (lbl) lbl.textContent = rng.value;
      });
    });
    document.getElementById(`run-${mod}`).addEventListener("click", () => runDipModule(mod));
  }

  async function runDipModule(mod) {
    const out = document.getElementById(`out-${mod}`);
    try {
      const params = {};
      document.querySelectorAll(`#view-${mod} [data-p]`).forEach((inp) => {
        params[inp.dataset.p] = inp.type === "checkbox" ? inp.checked : inp.value;
      });
      const res = await apiFetch(`/api/dip/${mod}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(sourcePayload(params)),
      });

      if (mod === "analytics") {
        const a = res.analytics;
        out.innerHTML = `
          <div class="grid-4">
            <div class="kpi accent"><div class="kpi-label">Quality Score</div><div class="kpi-value">${a.overall_score}/100</div><div class="kpi-sub">${esc(a.resolution)}</div></div>
            <div class="kpi"><div class="kpi-label">Sharpness</div><div class="kpi-value">${a.sharpness_score}</div><div class="kpi-sub">${esc(a.sharpness_label)}</div></div>
            <div class="kpi"><div class="kpi-label">Noise σ</div><div class="kpi-value">${a.noise_sigma}</div><div class="kpi-sub">${esc(a.noise_label)}</div></div>
            <div class="kpi"><div class="kpi-label">Contrast STD</div><div class="val kpi-value">${a.contrast_std}</div><div class="kpi-sub">${esc(a.contrast_label)} • DR ${a.dynamic_range}</div></div>
          </div>
          <div class="grid-2 mt-2">
            <div class="card card-tight">
              <div class="stage-frame"><img src="${res.input_image}" alt="Analyzed" /><span class="stage-caption">Analyzed (${res.latency_ms} ms)</span></div>
            </div>
            <div class="card card-tight stack">
              <div class="stat-grid">
                <div class="stat-box"><div class="lbl">Exposure</div><div class="val" style="font-size:13px;">${esc(a.exposure_label)}</div></div>
                <div class="stat-box"><div class="lbl">Mean L</div><div class="val">${a.mean_brightness}</div></div>
                <div class="stat-box"><div class="lbl">Entropy</div><div class="val">${a.entropy}</div></div>
                <div class="stat-box"><div class="lbl">Saturation</div><div class="val">${a.mean_saturation}</div></div>
                <div class="stat-box"><div class="lbl">Color Cast</div><div class="val" style="font-size:12px;">${esc(a.color_cast)}</div></div>
                <div class="stat-box"><div class="lbl">Defect Est.</div><div class="val">${a.defect_estimate_pct}%</div></div>
              </div>
              <div class="card-title mt-1">Recommended Processing Steps</div>
              <div class="stack" style="gap:7px;">
                ${a.recommendations.map((r) => `
                  <div class="notice ${r.priority === "High" ? "notice-warn" : "notice-info"}">
                    <span class="badge ${r.priority === "High" ? "badge-amber" : "badge-blue"}">${esc(r.priority)}</span>
                    <span><strong>${esc(r.module)}:</strong> ${esc(r.action)}</span>
                  </div>`).join("")}
              </div>
            </div>
          </div>
        `;
        return;
      }

      if (mod === "frequency") {
        out.innerHTML = `
          <div class="row-between">
            <div><span class="badge badge-teal">${esc(res.note)}</span> <span class="badge">Energy retained: ${res.energy_retained_pct}%</span> <span class="badge mono">${res.latency_ms} ms</span></div>
            <button class="btn btn-secondary btn-sm" id="dl-${mod}">Download Filtered</button>
          </div>
          <div class="grid-2">
            <div class="stage-frame"><img src="${res.spectrum_image}" alt="FFT" /><span class="stage-caption">Log-Magnitude Spectrum</span></div>
            <div class="stage-frame"><img src="${res.filtered_spectrum_image}" alt="Filtered FFT" /><span class="stage-caption">Filtered Spectrum</span></div>
            <div class="stage-frame"><img src="${res.phase_image}" alt="Phase" /><span class="stage-caption">Phase Spectrum</span></div>
            <div class="stage-frame"><img src="${res.output_image}" alt="Reconstructed" /><span class="stage-caption right">Inverse FFT Output</span></div>
          </div>
          <div class="chart-box"><div class="small muted" style="margin-bottom:4px;">Radial Log-Magnitude Power Profile (DC → Nyquist)</div><canvas id="freqRadialCanvas"></canvas></div>
        `;
        drawLineChart(document.getElementById("freqRadialCanvas"), res.radial_profile.map((_, i) => i + 1), [{ label: "Mean log(1+|F|)", values: res.radial_profile, color: "#38bdf8" }]);
        document.getElementById(`dl-${mod}`).addEventListener("click", () => downloadDataUrl(res.output_image, `dip_${mod}.png`));
        return;
      }

      // Standard Before/After Slider + Extra Module-Specific Widgets
      let extrasHtml = "";
      const statEntries = Object.entries(res.stats || {}).filter(([_, v]) => typeof v !== "object");
      const metricEntries = Object.entries(res.metrics || {}).filter(([k]) => ["mae", "mse", "psnr", "ssim"].includes(k));

      if (statEntries.length || metricEntries.length) {
        extrasHtml += `<div class="stat-grid">
          ${statEntries.map(([k, v]) => `<div class="stat-box"><div class="lbl">${esc(k.replaceAll("_", " "))}</div><div class="val">${esc(v)}</div></div>`).join("")}
          ${metricEntries.map(([k, v]) => `<div class="stat-box"><div class="lbl">${esc(k.toUpperCase())}</div><div class="val">${esc(v)}</div></div>`).join("")}
        </div>`;
      }

      if (mod === "histogram") {
        extrasHtml += `<div class="grid-2"><div class="chart-box"><div class="small muted">Before Histogram + CDF (amber)</div><canvas id="histBeforeC"></canvas></div><div class="chart-box"><div class="small muted">After Histogram + CDF (amber)</div><canvas id="histAfterC"></canvas></div></div>`;
      }
      if (mod === "compression" && res.jpeg_curve) {
        extrasHtml += `<div class="chart-box"><div class="small muted">JPEG Quality vs PSNR (dB)</div><canvas id="compCurveC"></canvas></div>`;
      }
      const pal = res.stats?.palette || res.features?.dominant_palette;
      if (pal) {
        extrasHtml += `<div><div class="small muted" style="margin-bottom:5px;">Dominant Color Palette (K-Means)</div>
          <div class="palette-bar">${pal.map((p) => `<div style="width:${p.pct}%;background:${p.hex};" title="${p.hex} (${p.pct}%)"></div>`).join("")}</div>
          <div class="palette-legend">${pal.map((p) => `<span class="pal-chip"><span class="pal-dot" style="background:${p.hex}"></span>${p.hex} (${p.pct}%)</span>`).join("")}</div>
        </div>`;
      }
      if (mod === "features" && res.features) {
        const f = res.features;
        const g = f.glcm || {};
        extrasHtml += `
          <div class="grid-2">
            <div class="stat-grid">
              ${f.harris_corners != null ? `<div class="stat-box"><div class="lbl">Harris Corners</div><div class="val">${f.harris_corners}</div></div>` : ""}
              ${f.shi_tomasi_corners != null ? `<div class="stat-box"><div class="lbl">Shi-Tomasi</div><div class="val">${f.shi_tomasi_corners}</div></div>` : ""}
              ${f.orb_keypoints != null ? `<div class="stat-box"><div class="lbl">ORB Keypoints</div><div class="val">${f.orb_keypoints}</div></div>` : ""}
              <div class="stat-box"><div class="lbl">GLCM Contrast</div><div class="val">${g.contrast ?? "—"}</div></div>
              <div class="stat-box"><div class="lbl">Homogeneity</div><div class="val">${g.homogeneity ?? "—"}</div></div>
              <div class="stat-box"><div class="lbl">Energy</div><div class="val">${g.energy ?? "—"}</div></div>
              <div class="stat-box"><div class="lbl">Correlation</div><div class="val">${g.correlation ?? "—"}</div></div>
              <div class="stat-box"><div class="lbl">Entropy</div><div class="val">${f.entropy ?? "—"}</div></div>
            </div>
            ${f.hog ? `<div class="stage-frame" style="min-height:160px;"><img src="${f.hog.visualization}" alt="HOG" /><span class="stage-caption">HOG (${f.hog.vector_length} dims)</span></div>` : ""}
          </div>
          <div class="small muted mono">Log Hu Moments: [${(f.hu_moments_log || []).join(", ")}]</div>
        `;
      }

      out.innerHTML = `
        <div class="row-between">
          <div class="row"><span class="badge badge-teal">${esc(res.note)}</span><span class="badge mono">${res.latency_ms} ms</span></div>
          <div class="row">
            <button class="btn btn-secondary btn-sm" id="dl-${mod}">Download Output</button>
          </div>
        </div>
        <div id="cmp-${mod}"></div>
        <div class="grid-2">
          <div class="stage-frame" style="min-height:170px;"><img src="${res.input_image}" alt="Input" /><span class="stage-caption">Input</span></div>
          <div class="stage-frame" style="min-height:170px;"><img src="${res.output_image}" alt="Output" /><span class="stage-caption right">Processed</span></div>
        </div>
        ${extrasHtml}
      `;
      createCompareSlider(document.getElementById(`cmp-${mod}`), res.input_image, res.output_image, "Input", "Output");
      document.getElementById(`dl-${mod}`).addEventListener("click", () => downloadDataUrl(res.output_image, `dip_${mod}.png`));
      if (mod === "histogram") {
        drawHistogram(document.getElementById("histBeforeC"), res.before_hist, true);
        drawHistogram(document.getElementById("histAfterC"), res.after_hist, true);
      }
      if (mod === "compression" && res.jpeg_curve) {
        drawLineChart(
          document.getElementById("compCurveC"),
          res.jpeg_curve.map((p) => `Q${p.quality}`),
          [{ label: "PSNR (dB)", values: res.jpeg_curve.map((p) => p.psnr), color: "#2dd4bf" }],
          "dB"
        );
      }
    } catch (err) {
      toast(err.message, "err");
    }
  }

  // ---------------------------------------------------------------------------
  // 14. AI Image Colorization (Non-DL Classical ML & Optimization)
  // ---------------------------------------------------------------------------
  function renderColorizationView() {
    const el = document.getElementById("view-colorization");
    const swatches = ["#3b82f6", "#38bdf8", "#22c55e", "#15803d", "#d4a373", "#f59e0b", "#ef4444", "#ffffff", "#94a3b8", "#78350f"];
    el.innerHTML = `
      <div class="notice notice-info" style="margin-bottom:14px;">
        <span>ℹ️</span>
        <span><strong>Non-Deep-Learning Engine:</strong> Uses classical statistical ML &amp; optimization (zero neural networks): Spatial-Texture Exemplar KNN + Guided Filter, Multi-Scale Ridge Regression, Welsh (2002) Transfer, and Levin et al. (2004) sparse optimization colorization. Plausible colors are estimated — exact historical colors cannot be recovered from luminance alone.</span>
      </div>
      <div class="studio-layout">
        <div class="card stack">
          <div class="row">
            <button class="btn btn-secondary btn-sm" id="colUploadBtn" style="flex:1;">Upload Grayscale / RGB</button>
            <button class="btn btn-secondary btn-sm" id="colPickBtn" style="flex:1;">Pick Dataset</button>
          </div>
          <div class="field">
            <label class="field-label">Colorization Algorithm</label>
            <select class="input" id="colMethod">
              <option value="exemplar_knn">Exemplar KNN + Guided Filter (Best Auto)</option>
              <option value="ridge_ml">Multi-Scale Ridge Regression (Classical ML)</option>
              <option value="welsh_single">Single-Best Welsh Transfer (2002)</option>
              <option value="reference_transfer">Color Reference Transfer (Custom Ref)</option>
              <option value="scribble_opt">Optimization Scribbles (Levin 2004)</option>
            </select>
          </div>

          <div id="colKnnOpts" class="stack" style="gap:10px;">
            <div class="field"><label class="field-label"><span>Neighbors (K)</span><span class="field-val" id="colKVal">45</span></label><input type="range" id="colK" min="3" max="80" step="1" value="45" /></div>
            <div class="field"><label class="field-label"><span>Luminance σL</span><span class="field-val" id="colSigVal">16</span></label><input type="range" id="colSigL" min="6" max="50" step="1" value="16" /></div>
          </div>

          <div id="colRefOpts" class="stack hidden" style="gap:8px;">
            <label class="field-label">Color Reference Source</label>
            <div class="row">
              <button class="btn btn-secondary btn-sm" id="colPickRefBtn" style="flex:1;">Dataset Ref</button>
              <button class="btn btn-secondary btn-sm" id="colUploadRefBtn" style="flex:1;">Upload Ref</button>
              <input type="file" id="colRefFileInput" accept=".jpg,.jpeg,.png,.webp" class="hidden" />
            </div>
            <div class="small muted mono" id="colRefStatus">No color reference selected.</div>
          </div>

          <div id="colScribbleOpts" class="stack hidden" style="gap:8px;">
            <div class="field-label">Scribble Brush Color</div>
            <div class="row" style="gap:6px;" id="colSwatches">
              ${swatches.map((hex, i) => `<button type="button" class="swatch ${i === 0 ? "active" : ""}" data-hex="${hex}" style="background:${hex};" title="${hex}"></button>`).join("")}
              <input type="color" id="colCustomSwatch" value="#3b82f6" style="width:28px;height:24px;border:none;background:none;padding:0;cursor:pointer;" />
            </div>
            <div class="field"><label class="field-label"><span>Brush Size</span><span class="field-val" id="colBrushVal">7</span></label><input type="range" id="colBrush" min="2" max="24" step="1" value="7" /></div>
            <div class="row">
              <button class="btn btn-secondary btn-sm" id="colUndoScribble" style="flex:1;">Undo</button>
              <button class="btn btn-danger btn-sm" id="colClearScribble" style="flex:1;">Clear</button>
            </div>
          </div>

          <div class="field"><label class="field-label"><span>Saturation Boost</span><span class="field-val" id="colSatVal">1.15</span></label><input type="range" id="colSat" min="0.4" max="2.0" step="0.05" value="1.15" /></div>
          <div class="field"><label class="field-label"><span>Guided Filter Radius</span><span class="field-val" id="colRadVal">8</span></label><input type="range" id="colRad" min="0" max="18" step="1" value="8" /></div>

          <button class="btn btn-primary btn-block" id="colRunBtn">Colorize Image</button>
          <button class="btn btn-secondary btn-sm btn-block" id="colDownloadBtn" disabled>Download Colorized PNG</button>
        </div>

        <div class="card stack">
          <div id="colScribblePanel" class="hidden" style="text-align:center;">
            <div class="small muted" style="margin-bottom:6px;">Paint coarse color hints onto sky, foliage, water, or ground, then click <strong>Colorize Image</strong>:</div>
            <div class="painter-wrap"><img id="scribbleBaseImg" src="" alt="Grayscale canvas" /><canvas id="scribbleCanvas"></canvas></div>
          </div>

          <div id="colOutputArea">
            <div class="grid-2">
              <div class="stage-frame">
                <img id="colGrayPreviewImg" src="" alt="Grayscale input" class="hidden" />
                <div id="colPreviewHint" class="muted">Upload or select an image to preview grayscale input</div>
                <span class="stage-caption">Grayscale Input</span>
              </div>
              <div class="stage-frame">
                <div class="muted">Predicted color output will appear here</div>
                <span class="stage-caption right">Predicted Color</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    `;

    // Bind controls
    const bindRange = (id, lblId) => {
      const inp = document.getElementById(id);
      inp?.addEventListener("input", () => { document.getElementById(lblId).textContent = inp.value; });
    };
    bindRange("colK", "colKVal"); bindRange("colSigL", "colSigVal");
    bindRange("colSat", "colSatVal"); bindRange("colRad", "colRadVal");
    bindRange("colBrush", "colBrushVal");

    state.scribblePainter = setupPainter(document.getElementById("scribbleCanvas"), document.getElementById("scribbleBaseImg"), { color: "#3b82f6", radius: 7, opacity: 0.92 });
    document.getElementById("colBrush").addEventListener("input", (e) => state.scribblePainter.setRadius(e.target.value));
    document.getElementById("colUndoScribble").addEventListener("click", () => state.scribblePainter.undo());
    document.getElementById("colClearScribble").addEventListener("click", () => state.scribblePainter.clear());
    document.querySelectorAll("#colSwatches .swatch").forEach((sw) => {
      sw.addEventListener("click", () => {
        document.querySelectorAll("#colSwatches .swatch").forEach((s) => s.classList.remove("active"));
        sw.classList.add("active");
        state.scribblePainter.setColor(sw.dataset.hex);
        document.getElementById("colCustomSwatch").value = sw.dataset.hex;
      });
    });
    document.getElementById("colCustomSwatch").addEventListener("input", (e) => state.scribblePainter.setColor(e.target.value));

    const methodSel = document.getElementById("colMethod");
    const syncOpts = () => {
      const m = methodSel.value;
      document.getElementById("colKnnOpts").classList.toggle("hidden", m !== "exemplar_knn");
      document.getElementById("colRefOpts").classList.toggle("hidden", m !== "reference_transfer");
      document.getElementById("colScribbleOpts").classList.toggle("hidden", m !== "scribble_opt");
      document.getElementById("colScribblePanel").classList.toggle("hidden", m !== "scribble_opt");
      if (m === "scribble_opt" && state.activeImage) {
        document.getElementById("scribbleBaseImg").src = state.activeImage.gray_preview_url;
      }
    };
    methodSel.addEventListener("change", syncOpts);

    document.getElementById("colUploadBtn").addEventListener("click", () => document.getElementById("globalFileInput").click());
    document.getElementById("colPickBtn").addEventListener("click", () => openPickerModal("active"));
    document.getElementById("colPickRefBtn").addEventListener("click", () => openPickerModal("color_ref"));
    document.getElementById("colUploadRefBtn").addEventListener("click", () => document.getElementById("colRefFileInput").click());
    document.getElementById("colRefFileInput").addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      state.colorRefFile = f;
      state.colorRefDatasetFilename = null;
      document.getElementById("colRefStatus").textContent = `Ref file: ${f.name}`;
    });

    document.getElementById("colRunBtn").addEventListener("click", runColorization);
    document.getElementById("colDownloadBtn").addEventListener("click", () => {
      if (state.lastColorResult?.predicted_image) {
        downloadDataUrl(state.lastColorResult.predicted_image, `colorized_${state.lastColorResult.method}.png`);
      }
    });
  }

  async function runColorization() {
    try {
      const method = document.getElementById("colMethod").value;
      const params = sourcePayload({
        method,
        k: Number(document.getElementById("colK").value),
        sigma_l: Number(document.getElementById("colSigL").value),
        saturation: Number(document.getElementById("colSat").value),
        guided_radius: Number(document.getElementById("colRad").value),
      });

      let res;
      if (method === "reference_transfer" && state.colorRefFile) {
        const fd = new FormData();
        fd.append("params", JSON.stringify(params));
        fd.append("ref_file", state.colorRefFile);
        res = await apiFetch("/api/colorize", { method: "POST", body: fd });
      } else {
        if (method === "reference_transfer" && state.colorRefDatasetFilename) {
          params.ref_dataset_filename = state.colorRefDatasetFilename;
        }
        if (method === "scribble_opt") {
          if (state.scribblePainter.isEmpty()) {
            throw new Error("Paint at least one color scribble stroke on the grayscale canvas first.");
          }
          params.scribble_data_url = state.scribblePainter.toDataURL();
        }
        res = await apiFetch("/api/colorize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(params),
        });
      }

      state.lastColorResult = res;
      document.getElementById("colDownloadBtn").disabled = false;

      const out = document.getElementById("colOutputArea");
      const m = res.metrics;
      out.innerHTML = `
        <div class="row-between">
          <div class="row">
            <span class="badge badge-teal">${esc(res.method_label)}</span>
            <span class="badge mono">${res.inference_ms} ms</span>
            <span class="badge">${esc(res.split)}</span>
          </div>
          <div class="seg-group" id="colViewMode">
            <button class="seg-btn active" data-v="slider">Slider</button>
            <button class="seg-btn" data-v="side">Side-by-Side</button>
          </div>
        </div>
        <div id="colSliderWrap"></div>
        <div id="colSideWrap" class="grid-${res.has_ground_truth ? "3" : "2"} hidden">
          <div class="stage-frame"><img src="${res.grayscale_image}" alt="Grayscale" /><span class="stage-caption">Grayscale Input</span></div>
          <div class="stage-frame"><img src="${res.predicted_image}" alt="Predicted" /><span class="stage-caption right">Predicted Color</span></div>
          ${res.has_ground_truth ? `<div class="stage-frame"><img src="${res.ground_truth_image}" alt="Ground Truth" /><span class="stage-caption">Original Ground Truth</span></div>` : ""}
        </div>
        ${m ? `
          <div class="stat-grid">
            <div class="stat-box"><div class="lbl">MAE (0–255)</div><div class="val">${m.mae}</div></div>
            <div class="stat-box"><div class="lbl">MSE</div><div class="val">${m.mse}</div></div>
            <div class="stat-box"><div class="lbl">PSNR (dB)</div><div class="val" style="color:var(--accent);">${m.psnr}</div></div>
            <div class="stat-box"><div class="lbl">SSIM</div><div class="val">${m.ssim}</div></div>
            <div class="stat-box"><div class="lbl">CIE76 ΔE</div><div class="val">${m.delta_e}</div></div>
            <div class="stat-box"><div class="lbl">Inference</div><div class="val">${res.inference_ms} ms</div></div>
          </div>
        ` : `<div class="notice">No ground-truth color image available (grayscale-only input) — showing inference time only (${res.inference_ms} ms).</div>`}
        ${res.matches?.length ? `
          <div>
            <div class="small muted" style="margin-bottom:6px;">Top Retrieved Training Exemplars (Explainable Classical ML):</div>
            <div class="match-strip">${res.matches.map((mt) => `
              <div class="match-item">
                ${mt.thumb_url ? `<img src="${mt.thumb_url}" alt="${esc(mt.filename)}" />` : `<div style="aspect-ratio:1/1;display:grid;place-items:center;background:#0d1422;color:var(--text-muted);font-size:10px;padding:4px;">In model<br/>bank</div>`}
                <div class="mono">${esc(mt.filename)}<br/>sim ${mt.similarity}${mt.flipped ? " ⇄" : ""}</div>
              </div>`).join("")}</div>
          </div>` : ""}
        ${res.error_heatmap ? `<div class="grid-2"><div class="stage-frame" style="min-height:170px;"><img src="${res.ground_truth_image}" alt="GT" /><span class="stage-caption">Ground Truth Reference</span></div><div class="stage-frame" style="min-height:170px;"><img src="${res.error_heatmap}" alt="Error Heatmap" /><span class="stage-caption">ΔE Error Heatmap (Bright = Higher Error)</span></div></div>` : ""}
      `;

      createCompareSlider(document.getElementById("colSliderWrap"), res.grayscale_image, res.predicted_image, "Grayscale", "Predicted");
      document.querySelectorAll("#colViewMode .seg-btn").forEach((b) => {
        b.addEventListener("click", () => {
          document.querySelectorAll("#colViewMode .seg-btn").forEach((x) => x.classList.remove("active"));
          b.classList.add("active");
          const side = b.dataset.v === "side";
          document.getElementById("colSliderWrap").classList.toggle("hidden", side);
          document.getElementById("colSideWrap").classList.toggle("hidden", !side);
        });
      });
      toast(`Colorized in ${res.inference_ms} ms`, "ok");
    } catch (err) { toast(err.message, "err"); }
  }

  // ---------------------------------------------------------------------------
  // 15. Old Photo Restoration
  // ---------------------------------------------------------------------------
  function renderRestorationView() {
    const el = document.getElementById("view-restoration");
    el.innerHTML = `
      <div class="notice notice-warn" style="margin-bottom:14px;">
        <span>⚠</span>
        <span><strong>Restoration vs Colorization:</strong> Traditional restoration removes noise, scratches, blur, and fading from the luminance/tonal record. Missing historical color information <em>cannot</em> be recovered exactly — use the Combined Pipeline if you also want ML-predicted plausible colorization.</span>
      </div>
      <div class="studio-layout">
        <div class="card stack" style="gap:10px;">
          <div class="row">
            <button class="btn btn-secondary btn-sm" id="resUploadBtn" style="flex:1;">Upload Photo</button>
            <button class="btn btn-secondary btn-sm" id="resSimBtn" style="flex:1;">Simulate Damage</button>
          </div>
          <label class="toggle-row"><span>Auto-Detect Scratches &amp; Dust</span><input type="checkbox" id="rsAutoDefect" checked /></label>
          <label class="toggle-row"><span>Inpaint Detected / Drawn Mask</span><input type="checkbox" id="rsInpaint" checked /></label>
          <div class="field"><label class="field-label"><span>Defect Sensitivity</span><span class="field-val" id="rsSensVal">42</span></label><input type="range" id="rsSens" min="10" max="100" step="2" value="42" /></div>
          <div class="field"><label class="field-label">Inpainting Algorithm</label><select class="input" id="rsInpaintAlgo"><option value="telea">Telea Fast Marching</option><option value="ns">Navier-Stokes (NS)</option></select></div>
          <label class="toggle-row"><span>Median Filter (Salt &amp; Pepper)</span><input type="checkbox" id="rsMedian" /></label>
          <label class="toggle-row"><span>Gaussian Denoising</span><input type="checkbox" id="rsGauss" /></label>
          <label class="toggle-row"><span>Non-Local Means Denoising</span><input type="checkbox" id="rsNlm" checked /></label>
          <div class="field"><label class="field-label"><span>NLM Strength (h)</span><span class="field-val" id="rsNlmVal">9.0</span></label><input type="range" id="rsNlmH" min="1.5" max="20" step="0.5" value="9.0" /></div>
          <label class="toggle-row"><span>Gray-World White Balance</span><input type="checkbox" id="rsWb" checked /></label>
          <label class="toggle-row"><span>Auto-Levels (Faded Print)</span><input type="checkbox" id="rsLevels" checked /></label>
          <label class="toggle-row"><span>Histogram Equalization (Y)</span><input type="checkbox" id="rsHe" /></label>
          <label class="toggle-row"><span>CLAHE Contrast Enhancement</span><input type="checkbox" id="rsClahe" checked /></label>
          <div class="field"><label class="field-label"><span>CLAHE Clip Limit</span><span class="field-val" id="rsClaheVal">1.6</span></label><input type="range" id="rsClaheClip" min="0.5" max="6.0" step="0.1" value="1.6" /></div>
          <label class="toggle-row"><span>Regularized Wiener Deblur</span><input type="checkbox" id="rsDeblur" /></label>
          <label class="toggle-row"><span>Unsharp Mask Sharpening</span><input type="checkbox" id="rsUnsharp" checked /></label>
          <label class="toggle-row"><span>Output Restored Grayscale</span><input type="checkbox" id="rsOutGray" /></label>
          <button class="btn btn-primary btn-block" id="rsRunBtn">Restore Photograph</button>
          <button class="btn btn-secondary btn-sm btn-block" id="rsDownloadBtn" disabled>Download Restored PNG</button>
        </div>

        <div class="card stack">
          <div>
            <div class="row-between" style="margin-bottom:6px;">
              <div class="small muted">Optional: paint directly over scratches, cracks, or tears to add them to the inpainting mask</div>
              <div class="row">
                <span class="small muted">Brush</span>
                <input type="range" id="rsBrush" min="2" max="26" value="9" style="width:90px;" />
                <button class="btn btn-secondary btn-sm" id="rsUndoMask">Undo</button>
                <button class="btn btn-danger btn-sm" id="rsClearMask">Clear Mask</button>
              </div>
            </div>
            <div style="text-align:center;"><div class="painter-wrap"><img id="restoreMaskBaseImg" src="" alt="Paint scratch mask" /><canvas id="restoreMaskCanvas"></canvas></div></div>
          </div>
          <div id="rsOutputArea"><div class="empty-state">Configure restoration stages and click <strong>Restore Photograph</strong>.</div></div>
        </div>
      </div>
    `;

    state.maskPainter = setupPainter(document.getElementById("restoreMaskCanvas"), document.getElementById("restoreMaskBaseImg"), { color: "#fb7185", radius: 9, opacity: 0.72 });
    document.getElementById("rsBrush").addEventListener("input", (e) => state.maskPainter.setRadius(e.target.value));
    document.getElementById("rsUndoMask").addEventListener("click", () => state.maskPainter.undo());
    document.getElementById("rsClearMask").addEventListener("click", () => state.maskPainter.clear());
    [["rsSens", "rsSensVal"], ["rsNlmH", "rsNlmVal"], ["rsClaheClip", "rsClaheVal"]].forEach(([i, l]) => {
      document.getElementById(i).addEventListener("input", (e) => { document.getElementById(l).textContent = e.target.value; });
    });
    document.getElementById("resUploadBtn").addEventListener("click", () => document.getElementById("globalFileInput").click());
    document.getElementById("resSimBtn").addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/restore/simulate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(sourcePayload({ mode: "vintage_combo" })) });
        state.activeImage = { kind: "upload", image_id: res.image_id, name: res.metadata.filename, preview_url: res.preview_url, gray_preview_url: res.gray_preview_url, metadata: res.metadata, quality: res.quality };
        updateActiveChip();
        toast("Simulated faded, noisy & scratched photo — click Restore Photograph!", "ok");
      } catch (err) { toast(err.message, "err"); }
    });
    document.getElementById("rsRunBtn").addEventListener("click", runRestoration);
    document.getElementById("rsDownloadBtn").addEventListener("click", () => {
      if (state.lastRestoreResult?.restored_image) downloadDataUrl(state.lastRestoreResult.restored_image, "restored_photo.png");
    });
  }

  async function runRestoration() {
    try {
      const payload = sourcePayload({
        auto_detect_defects: document.getElementById("rsAutoDefect").checked,
        enable_inpaint: document.getElementById("rsInpaint").checked,
        defect_sensitivity: Number(document.getElementById("rsSens").value),
        inpaint_method: document.getElementById("rsInpaintAlgo").value,
        enable_median: document.getElementById("rsMedian").checked,
        enable_gaussian: document.getElementById("rsGauss").checked,
        enable_nlm: document.getElementById("rsNlm").checked,
        nlm_h: Number(document.getElementById("rsNlmH").value),
        enable_white_balance: document.getElementById("rsWb").checked,
        enable_auto_levels: document.getElementById("rsLevels").checked,
        enable_he: document.getElementById("rsHe").checked,
        enable_clahe: document.getElementById("rsClahe").checked,
        clahe_clip: Number(document.getElementById("rsClaheClip").value),
        enable_deblur: document.getElementById("rsDeblur").checked,
        enable_unsharp: document.getElementById("rsUnsharp").checked,
        output_grayscale: document.getElementById("rsOutGray").checked,
      });
      if (state.maskPainter && !state.maskPainter.isEmpty()) {
        payload.user_mask_data_url = state.maskPainter.toDataURL();
      }
      const res = await apiFetch("/api/restore", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      state.lastRestoreResult = res;
      document.getElementById("rsDownloadBtn").disabled = false;
      const d = res.diagnostics;
      document.getElementById("rsOutputArea").innerHTML = `
        <div class="row-between"><span class="badge badge-green">Restored (${res.applied_steps.length} stages)</span><span class="badge mono">${res.elapsed_ms} ms</span></div>
        <div id="rsCompareSlider"></div>
        <div class="grid-3">
          <div class="stage-frame" style="min-height:150px;"><img src="${res.input_image}" alt="Original" /><span class="stage-caption">Original</span></div>
          <div class="stage-frame" style="min-height:150px;"><img src="${res.defect_mask_image}" alt="Mask" /><span class="stage-caption">Defect Mask (${d.defect_percent}%)</span></div>
          <div class="stage-frame" style="min-height:150px;"><img src="${res.restored_image}" alt="Restored" /><span class="stage-caption right">Restored</span></div>
        </div>
        <div class="stat-grid">
          <div class="stat-box"><div class="lbl">Contrast STD</div><div class="val">${d.before_contrast_std} → ${d.after_contrast_std}</div></div>
          <div class="stat-box"><div class="lbl">Entropy</div><div class="val">${d.before_entropy} → ${d.after_entropy}</div></div>
          <div class="stat-box"><div class="lbl">Sharpness</div><div class="val">${d.before_sharpness} → ${d.after_sharpness}</div></div>
          <div class="stat-box"><div class="lbl">Inpainted px</div><div class="val">${d.defect_pixels}</div></div>
        </div>
        <div class="small muted"><strong>Applied:</strong> ${res.applied_steps.map(esc).join(" → ") || "None"}</div>
      `;
      createCompareSlider(document.getElementById("rsCompareSlider"), res.input_image, res.restored_image, "Original", "Restored");
      toast(`Restored in ${res.elapsed_ms} ms`, "ok");
    } catch (err) { toast(err.message, "err"); }
  }

  // ---------------------------------------------------------------------------
  // 16. Combined Restoration + Colorization Pipeline
  // ---------------------------------------------------------------------------
  function renderPipelineView() {
    const el = document.getElementById("view-pipeline");
    el.innerHTML = `
      <div class="studio-layout">
        <div class="card stack" style="gap:9px;">
          <h3 class="card-title">Pipeline Stages</h3>
          <label class="toggle-row"><span>1. Quality Analysis</span><input type="checkbox" id="ppAnalyze" checked /></label>
          <label class="toggle-row"><span>2. Noise Removal (NLM)</span><input type="checkbox" id="ppDenoise" checked /></label>
          <label class="toggle-row"><span>3. Scratch Reduction (Inpaint)</span><input type="checkbox" id="ppScratch" checked /></label>
          <label class="toggle-row"><span>4. Contrast Enhancement (CLAHE)</span><input type="checkbox" id="ppContrast" checked /></label>
          <label class="toggle-row"><span>5. Sharpening (Unsharp)</span><input type="checkbox" id="ppSharpen" checked /></label>
          <label class="toggle-row"><span>6. Grayscale Preview</span><input type="checkbox" id="ppGray" checked /></label>
          <label class="toggle-row"><span>7. Non-DL Colorization</span><input type="checkbox" id="ppColor" checked /></label>
          <div class="field"><label class="field-label">Colorizer Method</label><select class="input" id="ppColorMethod"><option value="exemplar_knn">Exemplar KNN + Guided Filter</option><option value="ridge_ml">Multi-Scale Ridge ML</option><option value="welsh_single">Welsh Single Exemplar (2002)</option></select></div>
          <div class="field"><label class="field-label"><span>Denoise Strength</span><span class="field-val" id="ppDnVal">4.5</span></label><input type="range" id="ppDn" min="1.5" max="18" step="0.5" value="4.5" /></div>
          <div class="field"><label class="field-label"><span>Color Saturation</span><span class="field-val" id="ppSatVal">1.15</span></label><input type="range" id="ppSat" min="0.4" max="2.0" step="0.05" value="1.15" /></div>
          <button class="btn btn-primary btn-block" id="ppRunBtn">Run Full Pipeline</button>
          <button class="btn btn-secondary btn-sm btn-block" id="ppDlFinal" disabled>Download Final Image</button>
          <button class="btn btn-secondary btn-sm btn-block" id="ppDlGray" disabled>Download Grayscale Restored</button>
        </div>
        <div class="card stack" id="ppOutputArea">
          <div class="empty-state">Toggle individual pipeline stages on the left and click <strong>Run Full Pipeline</strong>.</div>
        </div>
      </div>
    `;
    document.getElementById("ppDn").addEventListener("input", (e) => { document.getElementById("ppDnVal").textContent = e.target.value; });
    document.getElementById("ppSat").addEventListener("input", (e) => { document.getElementById("ppSatVal").textContent = e.target.value; });
    document.getElementById("ppRunBtn").addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/pipeline", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(sourcePayload({
            stage_analyze: document.getElementById("ppAnalyze").checked,
            stage_denoise: document.getElementById("ppDenoise").checked,
            stage_scratches: document.getElementById("ppScratch").checked,
            stage_contrast: document.getElementById("ppContrast").checked,
            stage_sharpen: document.getElementById("ppSharpen").checked,
            stage_gray_preview: document.getElementById("ppGray").checked,
            stage_colorize: document.getElementById("ppColor").checked,
            color_method: document.getElementById("ppColorMethod").value,
            denoise_strength: Number(document.getElementById("ppDn").value),
            saturation: Number(document.getElementById("ppSat").value),
          })),
        });
        state.lastPipelineResult = res;
        document.getElementById("ppDlFinal").disabled = false;
        document.getElementById("ppDlGray").disabled = false;
        document.getElementById("ppOutputArea").innerHTML = `
          <div class="row-between"><span class="badge badge-teal">Pipeline Complete</span><span class="badge mono">Total: ${res.total_ms} ms</span></div>
          <div id="ppCompare"></div>
          <div class="notice notice-info"><span>ℹ️</span><span>${esc(res.disclaimer)}</span></div>
          <div class="card-title">Stage-by-Stage Progression</div>
          <div class="pipeline-strip">
            ${res.stages.map((st) => `
              <div class="pipe-card ${st.enabled ? "" : "skipped"}">
                ${st.image ? `<img src="${st.image}" alt="${esc(st.title)}" />` : `<div style="aspect-ratio:1/1;display:grid;place-items:center;background:#0a0f18;border-radius:6px;font-size:11px;color:var(--text-muted);">${st.enabled ? "Diagnostics only" : "Stage disabled"}</div>`}
                <div class="pipe-title">${esc(st.title)}</div>
                <div class="pipe-note">${esc(st.note)} ${st.enabled ? `<span class="mono">(${st.latency_ms} ms)</span>` : ""}</div>
              </div>
            `).join("")}
          </div>
        `;
        createCompareSlider(document.getElementById("ppCompare"), res.input_image, res.final_image, "Uploaded Input", "Final Output");
        toast(`Pipeline finished in ${res.total_ms} ms`, "ok");
      } catch (err) { toast(err.message, "err"); }
    });
    document.getElementById("ppDlFinal").addEventListener("click", () => state.lastPipelineResult && downloadDataUrl(state.lastPipelineResult.final_image, "pipeline_final.png"));
    document.getElementById("ppDlGray").addEventListener("click", () => state.lastPipelineResult && downloadDataUrl(state.lastPipelineResult.restored_gray_image, "pipeline_restored_gray.png"));
  }

  // ---------------------------------------------------------------------------
  // 17. Evaluation & Dataset Gallery
  // ---------------------------------------------------------------------------
  function renderEvaluationShell() {
    document.getElementById("view-evaluation").innerHTML = `
      <div class="row-between" style="margin-bottom:14px;">
        <div class="seg-group" id="evalTabs">
          <button class="seg-btn active" data-tab="metrics">Model Evaluation (Unseen Test)</button>
          <button class="seg-btn" data-tab="gallery">Dataset Gallery &amp; Audit</button>
          <button class="seg-btn" data-tab="batch">Batch Colorization</button>
        </div>
      </div>
      <div id="evalTabMetrics" class="stack"></div>
      <div id="evalTabGallery" class="stack hidden"></div>
      <div id="evalTabBatch" class="stack hidden"></div>
    `;
    document.querySelectorAll("#evalTabs .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#evalTabs .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        const t = b.dataset.tab;
        document.getElementById("evalTabMetrics").classList.toggle("hidden", t !== "metrics");
        document.getElementById("evalTabGallery").classList.toggle("hidden", t !== "gallery");
        document.getElementById("evalTabBatch").classList.toggle("hidden", t !== "batch");
        if (t === "gallery") loadGalleryPage();
      });
    });
  }

  async function loadEvaluationDashboard() {
    try {
      const data = await apiFetch("/api/evaluation");
      state.evalLoaded = true;
      const ev = data.evaluation;
      const hist = data.training_history;
      const ds = data.dataset || {};

      const mEl = document.getElementById("evalTabMetrics");
      if (!ev || !ev.summary) {
        mEl.innerHTML = `<div class="notice notice-warn">Models have not been evaluated yet. Run <code>python training/train_colorizer.py</code> to fit and generate real unseen test metrics.</div>`;
        return;
      }

      const labelsMap = {
        zero_chroma_baseline: "Zero-Chroma Baseline (Gray)",
        ridge_ml: "Multi-Scale Ridge ML",
        exemplar_knn: "Exemplar KNN + Guided Filter",
        welsh_single: "Welsh (2002) Single Exemplar",
      };
      const order = ["exemplar_knn", "ridge_ml", "zero_chroma_baseline", "welsh_single"].filter((k) => ev.summary[k]);

      mEl.innerHTML = `
        <div class="notice notice-ok"><span>✓</span><span>All metrics below were computed live on the held-out unseen <strong>10% test split (${ev.test_split_total} images)</strong> with zero leakage from training exemplars. Non-deep-learning classical pipeline.</span></div>
        <div class="card">
          <div class="card-header"><div><h3 class="card-title">Unseen Test-Split Benchmark</h3><p class="card-desc">Evaluated ${esc(ev.evaluated_at)}</p></div></div>
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>Method</th><th>Images</th><th>MAE ↓</th><th>MSE ↓</th><th>PSNR ↑ (dB)</th><th>SSIM ↑</th><th>CIE76 ΔE ↓</th><th>ab MAE ↓</th><th>Time (ms) ↓</th></tr></thead>
              <tbody>
                ${order.map((k) => {
                  const s = ev.summary[k];
                  return `<tr class="${k === "exemplar_knn" ? "best-row" : ""}">
                    <td><strong>${esc(labelsMap[k] || k)}</strong></td>
                    <td class="num">${s.count}</td>
                    <td class="num">${s.mae}</td>
                    <td class="num">${s.mse}</td>
                    <td class="num" style="${k === "exemplar_knn" ? "color:var(--accent);font-weight:700;" : ""}">${s.psnr}</td>
                    <td class="num">${s.ssim}</td>
                    <td class="num">${s.delta_e}</td>
                    <td class="num">${s.ab_mae}</td>
                    <td class="num">${s.inference_ms}</td>
                  </tr>`;
                }).join("")}
              </tbody>
            </table>
          </div>
        </div>
        <div class="grid-2">
          <div class="card"><div class="card-title">PSNR Comparison (Higher is Better)</div><div class="chart-box mt-1"><canvas id="evPsnrBar"></canvas></div></div>
          <div class="card"><div class="card-title">MAE Comparison (Lower is Better)</div><div class="chart-box mt-1"><canvas id="evMaeBar"></canvas></div></div>
        </div>
        ${hist ? `
        <div class="grid-2">
          <div class="card"><div class="card-title">Exemplar KNN Validation Sweep (τ=${hist.exemplar_best.tau}, σL=${hist.exemplar_best.sigma_l})</div><div class="chart-box mt-1"><canvas id="evKCurve"></canvas></div></div>
          <div class="card"><div class="card-title">Ridge ML Regularization Curve (train vs val ab MAE)</div><div class="chart-box mt-1"><canvas id="evAlphaCurve"></canvas></div></div>
        </div>` : ""}
        <div class="card">
          <div class="row-between">
            <div><h3 class="card-title">Live Test Image Comparator</h3><p class="card-desc">Compare Original | Grayscale | Zero-Chroma | Ridge ML | Exemplar KNN | Welsh Transfer</p></div>
            <div class="row">
              <button class="btn btn-secondary btn-sm" id="evPickTestBtn">Choose Unseen Test Image</button>
              <button class="btn btn-primary btn-sm" id="evRunCmpBtn">Run Live Comparison</button>
            </div>
          </div>
          <div id="evLiveCompare" class="mt-2"><div class="empty-state">Click <strong>Run Live Comparison</strong> to inspect predictions side-by-side with ΔE heatmaps.</div></div>
        </div>
      `;

      drawBarChart(document.getElementById("evPsnrBar"), order.map((k) => k.replace("_baseline", "").replace("_", " ")), order.map((k) => ev.summary[k].psnr), ["#2dd4bf", "#38bdf8", "#64748b", "#f59e0b"], " dB");
      drawBarChart(document.getElementById("evMaeBar"), order.map((k) => k.replace("_baseline", "").replace("_", " ")), order.map((k) => ev.summary[k].mae), ["#2dd4bf", "#38bdf8", "#64748b", "#f59e0b"], "");

      if (hist) {
        const bestTau = hist.exemplar_best.tau;
        const bestSig = hist.exemplar_best.sigma_l;
        const kPts = hist.exemplar_sweep.filter((r) => r.tau === bestTau && r.sigma_l === bestSig);
        drawLineChart(document.getElementById("evKCurve"), kPts.map((r) => `K=${r.k}`), [{ label: "Val ab MAE", values: kPts.map((r) => r.val_ab_mae), color: "#2dd4bf" }], "ab MAE");
        drawLineChart(document.getElementById("evAlphaCurve"), hist.ridge_sweep.map((r) => `α=${r.alpha}`), [
          { label: "Train ab MAE", values: hist.ridge_sweep.map((r) => r.train_ab_mae), color: "#38bdf8" },
          { label: "Val ab MAE", values: hist.ridge_sweep.map((r) => r.val_ab_mae), color: "#f59e0b" },
        ], "ab MAE");
      }

      document.getElementById("evPickTestBtn").addEventListener("click", () => openPickerModal("eval_compare"));
      document.getElementById("evRunCmpBtn").addEventListener("click", () => runLiveEvalCompare(state.activeImage?.kind === "dataset" ? state.activeImage.dataset_filename : ""));

      // Populate Dataset Audit tab
      renderGalleryTab(ds);
      renderBatchTab();
    } catch (err) { toast(err.message, "err"); }
  }

  async function runLiveEvalCompare(filename = "") {
    try {
      const res = await apiFetch("/api/evaluation/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename }),
      });
      document.getElementById("evLiveCompare").innerHTML = `
        <div class="row" style="margin-bottom:10px;"><span class="badge badge-teal mono">${esc(res.filename)}</span><span class="badge">${esc(res.split)}</span></div>
        <div class="pipeline-strip">
          <div class="pipe-card"><img src="${res.original_image}" alt="Original" /><div class="pipe-title">Ground Truth Color</div><div class="pipe-note">Original dataset reference</div></div>
          <div class="pipe-card"><img src="${res.gray_image}" alt="Gray" /><div class="pipe-title">Grayscale Input</div><div class="pipe-note">Dynamically derived L</div></div>
          ${res.methods.map((m) => `
            <div class="pipe-card">
              <img src="${m.image}" alt="${esc(m.label)}" />
              <div class="pipe-title">${esc(m.label)}</div>
              <div class="pipe-note mono">PSNR ${m.metrics.psnr} dB • SSIM ${m.metrics.ssim}<br/>MAE ${m.metrics.mae} • ΔE ${m.metrics.delta_e} • ${m.metrics.inference_ms} ms</div>
            </div>
          `).join("")}
        </div>
      `;
    } catch (err) { toast(err.message, "err"); }
  }

  function renderGalleryTab(ds) {
    const gc = ds.gray_consistency || {};
    const c = ds.split_counts || {};
    document.getElementById("evalTabGallery").innerHTML = `
      <div class="grid-4">
        <div class="kpi"><div class="kpi-label">Color / Gray</div><div class="kpi-value">${ds.total_color_images ?? 0}</div><div class="kpi-sub">${ds.matching_pairs ?? 0} matched pairs (JPEG)</div></div>
        <div class="kpi accent"><div class="kpi-label">Train Split</div><div class="kpi-value">${c.train ?? 0}</div><div class="kpi-sub">80% unique images</div></div>
        <div class="kpi"><div class="kpi-label">Val Split</div><div class="kpi-value">${c.val ?? 0}</div><div class="kpi-sub">10% unique images</div></div>
        <div class="kpi emerald"><div class="kpi-label">Test Split (Unseen)</div><div class="kpi-value">${c.test ?? 0}</div><div class="kpi-sub">10% held out</div></div>
      </div>
      <div class="card">
        <div class="card-title">Read-Only Dataset Integrity Audit</div>
        <div class="stat-grid mt-2">
          <div class="stat-box"><div class="lbl">Corrupt Color</div><div class="val">${ds.corrupt_color_count ?? 0}</div></div>
          <div class="stat-box"><div class="lbl">Corrupt Gray</div><div class="val">${ds.corrupt_gray_count ?? 0}</div></div>
          <div class="stat-box"><div class="lbl">Size Mismatches</div><div class="val">${ds.size_mismatch_count ?? 0}</div></div>
          <div class="stat-box"><div class="lbl">Exact MD5 Dups</div><div class="val">${ds.duplicate_count ?? 0}</div></div>
          <div class="stat-box"><div class="lbl">Unique Sizes</div><div class="val">${ds.unique_resolutions ?? 0}</div></div>
          <div class="stat-box"><div class="lbl">Originals Altered</div><div class="val" style="color:var(--emerald);">NO</div></div>
        </div>
        <div class="notice notice-info mt-2"><span>ℹ️</span><span>${esc(gc.note || "")} (Checked ${gc.checked ?? 0} samples: MAE vs BT.601 = ${gc.mean_mae_vs_bt601_gray ?? "—"}, vs LAB L = ${gc.mean_mae_vs_lab_l ?? "—"}).</span></div>
      </div>
      <div class="card">
        <div class="modal-toolbar">
          <div class="seg-group" id="galSplitTabs">
            <button class="seg-btn active" data-split="test">Test</button>
            <button class="seg-btn" data-split="val">Val</button>
            <button class="seg-btn" data-split="train">Train</button>
            <button class="seg-btn" data-split="duplicates">Duplicates Excluded</button>
          </div>
          <input type="text" class="input" id="galSearch" placeholder="Search filename…" style="max-width:200px;" />
          <div class="pager">
            <button class="btn btn-secondary btn-sm" id="galPrev">←</button>
            <span class="mono muted" id="galPageInfo">1/1</span>
            <button class="btn btn-secondary btn-sm" id="galNext">→</button>
          </div>
        </div>
        <div class="picker-grid" id="galGrid" style="max-height:520px;"></div>
      </div>
    `;
    document.querySelectorAll("#galSplitTabs .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#galSplitTabs .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.gallerySplit = b.dataset.split; state.galleryPage = 1; loadGalleryPage();
      });
    });
    document.getElementById("galSearch").addEventListener("input", (e) => { state.gallerySearch = e.target.value; state.galleryPage = 1; loadGalleryPage(); });
    document.getElementById("galPrev").addEventListener("click", () => { state.galleryPage = Math.max(1, state.galleryPage - 1); loadGalleryPage(); });
    document.getElementById("galNext").addEventListener("click", () => { state.galleryPage += 1; loadGalleryPage(); });
  }

  async function loadGalleryPage() {
    const grid = document.getElementById("galGrid");
    if (!grid) return;
    const data = await apiFetch(`/api/dataset/list?split=${encodeURIComponent(state.gallerySplit)}&page=${state.galleryPage}&page_size=24&search=${encodeURIComponent(state.gallerySearch)}`);
    state.galleryPage = data.page;
    document.getElementById("galPageInfo").textContent = `${data.page}/${data.total_pages} (${data.total})`;
    grid.innerHTML = data.items.map((it) => `
      <button class="thumb-card" data-fn="${esc(it.filename)}">
        <div class="thumb-pair">
          <img src="${it.color_url}" loading="lazy" alt="${esc(it.filename)}" />
          <img src="${it.gray_url}" loading="lazy" alt="gray" />
        </div>
        <div class="thumb-meta"><span class="mono">${esc(it.filename)}</span><span class="muted">${esc(it.split)}</span></div>
      </button>
    `).join("");
    grid.querySelectorAll(".thumb-card").forEach((b) => b.addEventListener("click", () => selectDatasetImage(b.dataset.fn)));
  }

  function renderBatchTab() {
    document.getElementById("evalTabBatch").innerHTML = `
      <div class="card">
        <div class="row-between">
          <div><h3 class="card-title">Batch Unseen Test Processing</h3><p class="card-desc">Colorize a batch of dataset images and inspect real aggregate metrics (originals unchanged).</p></div>
          <div class="row">
            <select class="input" id="batchMethod" style="width:210px;"><option value="exemplar_knn">Exemplar KNN + Guided</option><option value="ridge_ml">Multi-Scale Ridge ML</option><option value="welsh_single">Welsh Single (2002)</option></select>
            <select class="input" id="batchCount" style="width:95px;"><option value="4">4 imgs</option><option value="8" selected>8 imgs</option><option value="12">12 imgs</option><option value="16">16 imgs</option></select>
            <button class="btn btn-primary" id="batchRunBtn">Run Batch</button>
          </div>
        </div>
        <div id="batchResults" class="mt-3"><div class="empty-state">Click <strong>Run Batch</strong> to colorize multiple unseen test images at once.</div></div>
      </div>
    `;
    document.getElementById("batchRunBtn").addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/colorize/batch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ method: document.getElementById("batchMethod").value, split: "test", limit: Number(document.getElementById("batchCount").value) }),
        });
        const a = res.aggregate;
        document.getElementById("batchResults").innerHTML = `
          <div class="stat-grid" style="margin-bottom:14px;">
            <div class="stat-box"><div class="lbl">Batch Size</div><div class="val">${res.count}</div></div>
            <div class="stat-box"><div class="lbl">Mean MAE</div><div class="val">${a.mae}</div></div>
            <div class="stat-box"><div class="lbl">Mean MSE</div><div class="val">${a.mse}</div></div>
            <div class="stat-box"><div class="lbl">Mean PSNR</div><div class="val" style="color:var(--accent);">${a.psnr} dB</div></div>
            <div class="stat-box"><div class="lbl">Mean SSIM</div><div class="val">${a.ssim}</div></div>
            <div class="stat-box"><div class="lbl">Mean Time</div><div class="val">${a.inference_ms} ms</div></div>
          </div>
          <div class="grid-2">
            ${res.results.map((r) => `
              <div class="card card-tight">
                <div class="row-between" style="margin-bottom:6px;"><span class="mono small">${esc(r.filename)}</span><span class="badge mono">PSNR ${r.metrics.psnr} • ${r.metrics.inference_ms} ms</span></div>
                <div class="grid-3" style="gap:6px;">
                  <img src="${r.gray_image}" style="width:100%;border-radius:6px;" alt="gray" />
                  <img src="${r.predicted_image}" style="width:100%;border-radius:6px;" alt="pred" />
                  <img src="${r.original_image}" style="width:100%;border-radius:6px;" alt="orig" />
                </div>
              </div>
            `).join("")}
          </div>
        `;
        toast(`Batch completed (${res.count} images)`, "ok");
      } catch (err) { toast(err.message, "err"); }
    });
  }

  // ---------------------------------------------------------------------------
  // 18. About Project
  // ---------------------------------------------------------------------------
  function renderAboutView() {
    const m = window.__PROJECT_META__;
    document.getElementById("view-about").innerHTML = `
      <div class="grid-2">
        <div class="card stack">
          <div>
            <span class="badge badge-teal">Academic Mini-Project</span>
            <h2 style="margin:8px 0 4px;">${esc(m.title)}</h2>
            <p class="muted"><strong>Author:</strong> ${esc(m.student)} • ${esc(m.program)}</p>
            <p class="muted"><strong>Course:</strong> ${esc(m.course)}</p>
            <p class="muted"><strong>Dataset:</strong> <a href="${esc(m.dataset_url)}" target="_blank" rel="noopener" style="color:var(--accent);">${esc(m.dataset_name)}</a></p>
          </div>
          <div class="notice notice-info"><span>ℹ️</span><span><strong>Colorization Paradigm:</strong> ${esc(m.colorization_paradigm)}. Strictly zero deep learning models, zero neural networks, zero GPU requirement.</span></div>
          <div>
            <h3 class="card-title">System Architecture</h3>
            <p class="muted mt-1">Single unified Flask backend serving 18 modular tools via REST APIs, backed by OpenCV, NumPy, SciPy (sparse linear solver &amp; KD-Tree), scikit-image, and Pillow. Production-ready with Gunicorn + Render free-tier YAML config (1 worker, 4 threads, ~25 MB model footprint).</p>
          </div>
        </div>
        <div class="card stack">
          <h3 class="card-title">Implemented Modules &amp; Methods</h3>
          <ul style="margin:0;padding-left:18px;color:var(--text-dim);display:flex;flex-direction:column;gap:5px;font-size:13px;">
            <li><strong>11 Classical DIP Modules:</strong> Enhancement, Histogram/CDF/CLAHE, Spatial Filtering, Sharpening, 2D FFT Frequency Filters, JPEG/WebP/PNG/SVD Compression, Threshold/K-Means/Watershed Segmentation, 6 Edge Operators, Morphology/Skeleton, HOG/Harris/ORB/GLCM/Hu Features, Intelligent Quality Analytics.</li>
            <li><strong>Grayscale Colorization (Zero DL):</strong> Spatial-Texture Exemplar KNN + Luminance-Weighted LAB Transfer + Guided Filter, Multi-Scale Closed-Form Ridge Regression, Welsh (2002) Single Exemplar &amp; Custom Reference Transfer, Levin et al. (2004) Sparse Linear Optimization Scribble Solver.</li>
            <li><strong>Old Photo Restoration:</strong> Top-Hat/Black-Hat Auto Scratch Detection, User Paint Mask, Telea/Navier-Stokes Inpainting, Median, Gaussian, Non-Local Means, Gray-World White Balance, Auto-Levels, HE/CLAHE, Regularized Wiener Deblur, Unsharp Masking.</li>
            <li><strong>Combined Pipeline:</strong> Stage-toggleable end-to-end flow with per-stage previews and timing.</li>
          </ul>
          <h3 class="card-title mt-1">Honest Academic Limitations</h3>
          <p class="muted">Classical non-DL colorization cannot perform deep semantic object recognition (e.g., distinguishing arbitrary clothing colors or rare species) and tends toward plausible landscape averages on unusual scenes. Similarly, old photo restoration improves tonal fidelity and physical defects but can never guarantee recovery of exact lost historical colors.</p>
        </div>
      </div>
    `;
  }

  // ---------------------------------------------------------------------------
  // Dataset Picker Modal
  // ---------------------------------------------------------------------------
  function openPickerModal(mode = "active") {
    state.pickerMode = mode;
    state.modalPage = 1;
    document.getElementById("datasetModalTitle").textContent =
      mode === "color_ref" ? "Choose Color Reference Image" :
      mode === "eval_compare" ? "Choose Unseen Test Image to Compare" :
      "Dataset Image Picker";
    document.getElementById("datasetModal").classList.remove("hidden");
    loadModalGrid();
  }

  async function loadModalGrid() {
    const grid = document.getElementById("modalPickerGrid");
    const data = await apiFetch(`/api/dataset/list?split=${encodeURIComponent(state.modalSplit)}&page=${state.modalPage}&page_size=24&search=${encodeURIComponent(state.modalSearch)}`);
    state.modalPage = data.page;
    document.getElementById("modalPageInfo").textContent = `Page ${data.page}/${data.total_pages} (${data.total})`;
    grid.innerHTML = data.items.map((it) => `
      <button class="thumb-card" data-fn="${esc(it.filename)}">
        <div class="thumb-pair">
          <img src="${it.color_url}" loading="lazy" alt="${esc(it.filename)}" />
          <img src="${it.gray_url}" loading="lazy" alt="gray" />
        </div>
        <div class="thumb-meta"><span class="mono">${esc(it.filename)}</span><span class="muted">${esc(it.split)}</span></div>
      </button>
    `).join("");
    grid.querySelectorAll(".thumb-card").forEach((b) => {
      b.addEventListener("click", async () => {
        const fn = b.dataset.fn;
        document.getElementById("datasetModal").classList.add("hidden");
        if (state.pickerMode === "color_ref") {
          state.colorRefDatasetFilename = fn;
          state.colorRefFile = null;
          document.getElementById("colRefStatus").textContent = `Dataset ref: ${fn}`;
          toast(`Color reference set to ${fn}`, "ok");
        } else if (state.pickerMode === "eval_compare") {
          runLiveEvalCompare(fn);
        } else {
          await selectDatasetImage(fn);
        }
      });
    });
  }

  // ---------------------------------------------------------------------------
  // Bootstrap
  // ---------------------------------------------------------------------------
  async function init() {
    // Wire sidebar
    document.querySelectorAll("#sidebarNav .nav-item").forEach((btn) => btn.addEventListener("click", () => navigate(btn.dataset.section)));
    document.getElementById("menuToggle").addEventListener("click", () => document.getElementById("sidebar").classList.add("open"));
    document.getElementById("sidebarClose").addEventListener("click", () => document.getElementById("sidebar").classList.remove("open"));

    // Wire topbar actions
    document.getElementById("quickPickDatasetBtn").addEventListener("click", () => openPickerModal("active"));
    document.getElementById("quickUploadBtn").addEventListener("click", () => document.getElementById("globalFileInput").click());
    document.getElementById("globalFileInput").addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (f) {
        try { await uploadFile(f); } catch (err) { toast(err.message, "err"); }
      }
      e.target.value = "";
    });

    // Wire modal
    document.getElementById("datasetModalClose").addEventListener("click", () => document.getElementById("datasetModal").classList.add("hidden"));
    document.getElementById("datasetModal").addEventListener("click", (e) => { if (e.target.id === "datasetModal") e.target.classList.add("hidden"); });
    document.querySelectorAll("#modalSplitTabs .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#modalSplitTabs .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.modalSplit = b.dataset.split; state.modalPage = 1; loadModalGrid();
      });
    });
    document.getElementById("modalSearchInput").addEventListener("input", (e) => { state.modalSearch = e.target.value; state.modalPage = 1; loadModalGrid(); });
    document.getElementById("modalPrevBtn").addEventListener("click", () => { state.modalPage = Math.max(1, state.modalPage - 1); loadModalGrid(); });
    document.getElementById("modalNextBtn").addEventListener("click", () => { state.modalPage += 1; loadModalGrid(); });

    // Build all static section skeletons
    renderUploadView();
    Object.keys(DIP_SPECS).forEach(renderDipView);
    renderColorizationView();
    renderRestorationView();
    renderPipelineView();
    renderEvaluationShell();
    renderAboutView();

    // Fetch live overview data
    try {
      state.overview = await apiFetch("/api/overview");
      const exReady = state.overview.models?.exemplar_knn?.fitted;
      const dot = document.querySelector("#modelStatusPill .pulse-dot");
      const txt = document.getElementById("modelStatusText");
      if (exReady) {
        dot.classList.add("ready");
        txt.textContent = "Classical ML Ready";
      } else {
        txt.textContent = "Models Not Fitted";
      }
      renderDashboard();
    } catch (err) {
      toast(`Failed to load overview: ${err.message}`, "err");
      renderDashboard();
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
