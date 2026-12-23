/* Reusable offline UI widgets: Before/After Slider, Canvas Charts, Paint Overlay */

window.DIPWidgets = (() => {
  function esc(str) {
    return String(str ?? "").replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[c]));
  }

  function toast(msg, kind = "info") {
    const stack = document.getElementById("toastStack");
    if (!stack) return;
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    stack.appendChild(el);
    setTimeout(() => el.remove(), 3800);
  }

  function downloadDataUrl(dataUrl, filename) {
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function createCompareSlider(container, beforeUrl, afterUrl, beforeLabel = "Before", afterLabel = "After") {
    container.innerHTML = `
      <div class="compare-slider" role="group" aria-label="Before and after comparison">
        <img src="${beforeUrl}" alt="${esc(beforeLabel)}" />
        <div class="compare-after-wrap" style="clip-path: inset(0 0 0 50%);">
          <img src="${afterUrl}" alt="${esc(afterLabel)}" />
        </div>
        <span class="stage-caption">${esc(beforeLabel)}</span>
        <span class="stage-caption right">${esc(afterLabel)}</span>
        <div class="compare-handle" style="left:50%;"><div class="compare-knob">↔</div></div>
      </div>
    `;
    const slider = container.querySelector(".compare-slider");
    const afterWrap = container.querySelector(".compare-after-wrap");
    const handle = container.querySelector(".compare-handle");
    let dragging = false;

    const setPos = (clientX) => {
      const rect = slider.getBoundingClientRect();
      const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / Math.max(1, rect.width)) * 100));
      afterWrap.style.clipPath = `inset(0 0 0 ${pct}%)`;
      handle.style.left = `${pct}%`;
    };

    slider.addEventListener("pointerdown", (e) => {
      dragging = true;
      slider.setPointerCapture(e.pointerId);
      setPos(e.clientX);
    });
    slider.addEventListener("pointermove", (e) => { if (dragging) setPos(e.clientX); });
    slider.addEventListener("pointerup", () => { dragging = false; });
    slider.addEventListener("pointercancel", () => { dragging = false; });
  }

  function setupPainter(canvas, imgEl, opts = {}) {
    const ctx = canvas.getContext("2d");
    const history = [];
    let drawing = false;
    let color = opts.color || "#38bdf8";
    let radius = opts.radius || 8;
    let opacity = opts.opacity ?? 0.92;

    const syncSize = () => {
      const nw = imgEl.naturalWidth || 320;
      const nh = imgEl.naturalHeight || 320;
      if (canvas.width !== nw || canvas.height !== nh) {
        const snap = canvas.width > 0 && canvas.height > 0 ? canvas.toDataURL() : null;
        canvas.width = nw;
        canvas.height = nh;
        if (snap) {
          const im = new Image();
          im.onload = () => ctx.drawImage(im, 0, 0, nw, nh);
          im.src = snap;
        }
      }
    };
    if (imgEl.complete) syncSize();
    imgEl.addEventListener("load", syncSize);

    const getPt = (e) => {
      const rect = canvas.getBoundingClientRect();
      return {
        x: (e.clientX - rect.left) * (canvas.width / Math.max(1, rect.width)),
        y: (e.clientY - rect.top) * (canvas.height / Math.max(1, rect.height)),
      };
    };

    const pushHistory = () => {
      if (history.length > 18) history.shift();
      history.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    };

    let lastPt = null;
    canvas.addEventListener("pointerdown", (e) => {
      syncSize();
      drawing = true;
      canvas.setPointerCapture(e.pointerId);
      pushHistory();
      lastPt = getPt(e);
      ctx.save();
      ctx.globalAlpha = opacity;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(lastPt.x, lastPt.y, radius * 0.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drawing || !lastPt) return;
      const pt = getPt(e);
      ctx.save();
      ctx.globalAlpha = opacity;
      ctx.strokeStyle = color;
      ctx.lineWidth = radius;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      ctx.moveTo(lastPt.x, lastPt.y);
      ctx.lineTo(pt.x, pt.y);
      ctx.stroke();
      ctx.restore();
      lastPt = pt;
    });
    const endDraw = () => { drawing = false; lastPt = null; };
    canvas.addEventListener("pointerup", endDraw);
    canvas.addEventListener("pointercancel", endDraw);

    return {
      setColor: (c) => { color = c; },
      setRadius: (r) => { radius = Number(r); },
      clear: () => { syncSize(); ctx.clearRect(0, 0, canvas.width, canvas.height); history.length = 0; },
      undo: () => {
        if (history.length) ctx.putImageData(history.pop(), 0, 0);
      },
      isEmpty: () => {
        const d = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
        for (let i = 3; i < d.length; i += 4) if (d[i] > 10) return false;
        return true;
      },
      toDataURL: () => canvas.toDataURL("image/png"),
    };
  }

  function _prepCanvas(canvas, height = 210) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(260, canvas.parentElement ? canvas.parentElement.clientWidth - 24 : 420);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, height);
    return { ctx, w, h: height };
  }

  function drawHistogram(canvas, hist, showRgb = true) {
    if (!canvas || !hist) return;
    const { ctx, w, h } = _prepCanvas(canvas, 195);
    const pad = { l: 36, r: 12, t: 18, b: 24 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const maxVal = Math.max(
      1,
      ...(hist.gray || [1]),
      ...(showRgb && hist.r ? hist.r : [0]),
      ...(showRgb && hist.g ? hist.g : [0]),
      ...(showRgb && hist.b ? hist.b : [0])
    );

    // Grid
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const y = pad.t + (ph * i) / 3;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    }

    const plotLine = (arr, color, fill) => {
      if (!arr || !arr.length) return;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = pad.l + (i / (arr.length - 1)) * pw;
        const y = pad.t + ph - (arr[i] / maxVal) * ph;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.stroke();
      if (fill) {
        ctx.lineTo(pad.l + pw, pad.t + ph);
        ctx.lineTo(pad.l, pad.t + ph);
        ctx.closePath();
        ctx.fillStyle = fill; ctx.fill();
      }
    };

    if (showRgb) {
      plotLine(hist.r, "rgba(251,113,133,0.85)");
      plotLine(hist.g, "rgba(52,211,153,0.8)");
      plotLine(hist.b, "rgba(56,189,248,0.85)");
    }
    plotLine(hist.gray, "rgba(230,237,247,0.92)", "rgba(230,237,247,0.08)");

    // CDF dashed overlay
    if (hist.cdf) {
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      hist.cdf.forEach((v, i) => {
        const x = pad.l + (i / (hist.cdf.length - 1)) * pw;
        const y = pad.t + ph - v * ph;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.4; ctx.stroke();
      ctx.restore();
    }

    ctx.fillStyle = "#6c7d97"; ctx.font = "10.5px ui-monospace, monospace";
    ctx.fillText("0", pad.l, h - 7);
    ctx.fillText("128", pad.l + pw / 2 - 10, h - 7);
    ctx.fillText("255", pad.l + pw - 20, h - 7);
    ctx.fillText(String(Math.round(maxVal)), 4, pad.t + 9);
  }

  function drawLineChart(canvas, labels, seriesList, yLabel = "") {
    if (!canvas || !labels || !labels.length) return;
    const { ctx, w, h } = _prepCanvas(canvas, 210);
    const pad = { l: 44, r: 16, t: 26, b: 28 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const allVals = seriesList.flatMap((s) => s.values);
    let minV = Math.min(...allVals);
    let maxV = Math.max(...allVals);
    if (Math.abs(maxV - minV) < 1e-6) { minV -= 1; maxV += 1; }
    const span = maxV - minV;
    minV -= span * 0.1; maxV += span * 0.1;

    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.lineWidth = 1;
    ctx.font = "10.5px ui-monospace, monospace";
    ctx.fillStyle = "#7c8ea8";
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (ph * i) / 4;
      const val = maxV - ((maxV - minV) * i) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      ctx.fillText(val.toFixed(val < 10 ? 2 : 1), 4, y + 4);
    }

    // Legend
    let lx = pad.l;
    seriesList.forEach((s) => {
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, 7, 10, 4);
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(s.label, lx + 14, 13);
      lx += ctx.measureText(s.label).width + 32;
    });
    if (yLabel) {
      ctx.fillStyle = "#6c7d97";
      ctx.fillText(yLabel, w - pad.r - ctx.measureText(yLabel).width, 13);
    }

    seriesList.forEach((s) => {
      ctx.beginPath();
      s.values.forEach((v, i) => {
        const x = pad.l + (labels.length === 1 ? pw / 2 : (i / (labels.length - 1)) * pw);
        const y = pad.t + ph - ((v - minV) / (maxV - minV)) * ph;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = s.color; ctx.lineWidth = 2.1; ctx.stroke();

      s.values.forEach((v, i) => {
        const x = pad.l + (labels.length === 1 ? pw / 2 : (i / (labels.length - 1)) * pw);
        const y = pad.t + ph - ((v - minV) / (maxV - minV)) * ph;
        ctx.fillStyle = s.color;
        ctx.beginPath(); ctx.arc(x, y, 3.2, 0, Math.PI * 2); ctx.fill();
      });
    });

    // X ticks (up to 8)
    const step = Math.max(1, Math.ceil(labels.length / 8));
    ctx.fillStyle = "#7c8ea8";
    labels.forEach((lb, i) => {
      if (i % step !== 0 && i !== labels.length - 1) return;
      const x = pad.l + (labels.length === 1 ? pw / 2 : (i / (labels.length - 1)) * pw);
      const t = String(lb);
      ctx.fillText(t, Math.max(pad.l - 6, Math.min(w - pad.r - ctx.measureText(t).width, x - ctx.measureText(t).width / 2)), h - 8);
    });
  }

  function drawBarChart(canvas, labels, values, color = "#2dd4bf", unit = "") {
    if (!canvas || !labels.length) return;
    const { ctx, w, h } = _prepCanvas(canvas, 200);
    const pad = { l: 44, r: 16, t: 22, b: 38 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const maxV = Math.max(1e-6, ...values) * 1.15;

    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    for (let i = 0; i <= 3; i++) {
      const y = pad.t + (ph * i) / 3;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    }

    const slot = pw / labels.length;
    const bw = Math.min(60, slot * 0.58);
    ctx.font = "11px ui-monospace, monospace";
    labels.forEach((lb, i) => {
      const v = values[i];
      const bh = (v / maxV) * ph;
      const x = pad.l + slot * i + (slot - bw) / 2;
      const y = pad.t + ph - bh;
      ctx.fillStyle = Array.isArray(color) ? color[i % color.length] : color;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(x, y, bw, bh, [5, 5, 0, 0]);
      else ctx.rect(x, y, bw, bh);
      ctx.fill();

      const valTxt = `${v.toFixed(v < 10 ? 2 : 1)}${unit}`;
      ctx.fillStyle = "#e6edf7";
      ctx.fillText(valTxt, x + bw / 2 - ctx.measureText(valTxt).width / 2, y - 6);

      ctx.fillStyle = "#9aa8be";
      const shortLb = String(lb).slice(0, 14);
      ctx.fillText(shortLb, x + bw / 2 - ctx.measureText(shortLb).width / 2, h - 14);
    });
  }

  return { esc, toast, downloadDataUrl, createCompareSlider, setupPainter, drawHistogram, drawLineChart, drawBarChart };
})();
