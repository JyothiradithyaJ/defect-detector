import { renderPatchHeatmapToCanvas } from "../colormap";
import type { TraceBundle } from "../types";

export interface StageState {
  step: number; // 0..5
  pcaLayer: "l20" | "l24";
  mapMode: "l20" | "l24" | "fused" | "wipe";
  opacity: number; // 0..1
  wipePos: number; // 0..1 (left={24}, right={20,24})
  hoverCell: number | null;
  revealTruth: boolean;
}

export const STEP_TITLES = [
  "1. Input & 40×40 Grid",
  "2. DINOv2 Features",
  "3. 4-Shot kNN & {24}→{20,24}",
  "4. DINO + CLIP Fusion",
  "5. Conformal Triage",
  "6. Operator Card",
];

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error(`Failed to load ${src}`));
    im.src = src;
  });
}

export async function renderPinnedCanvas(
  canvas: HTMLCanvasElement,
  trace: TraceBundle,
  baseUrl: string,
  state: StageState
): Promise<void> {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const size = 560;
  const grid = trace.patch_grid;
  const cellPx = size / grid;

  const [inputImg, pca20Img, pca24Img] = await Promise.all([
    loadImage(`${baseUrl}/${trace.image}`),
    loadImage(`${baseUrl}/${trace.pca.l20}`),
    loadImage(`${baseUrl}/${trace.pca.l24}`),
  ]);

  ctx.clearRect(0, 0, size, size);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(inputImg, 0, 0, size, size);

  if (state.step === 0) {
    ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
    ctx.lineWidth = 1;
    for (let i = 1; i < grid; i++) {
      const pos = Math.round(i * cellPx) + 0.5;
      ctx.beginPath();
      ctx.moveTo(pos, 0);
      ctx.lineTo(pos, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, pos);
      ctx.lineTo(size, pos);
      ctx.stroke();
    }
  } else if (state.step === 1) {
    const pcaImg = state.pcaLayer === "l20" ? pca20Img : pca24Img;
    ctx.save();
    ctx.globalAlpha = 0.88;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(pcaImg, 0, 0, size, size);
    ctx.restore();
  } else if (state.step >= 2) {
    const allVals = [...trace.maps.l24, ...trace.maps.fused];
    const vmin = Math.min(...allVals);
    const vmax = Math.max(...allVals);

    const heatCanvas = document.createElement("canvas");
    heatCanvas.width = size;
    heatCanvas.height = size;

    if (state.step === 2 && state.mapMode === "wipe") {
      const leftC = document.createElement("canvas");
      leftC.width = size;
      leftC.height = size;
      renderPatchHeatmapToCanvas(trace.maps.l24, grid, vmin, vmax, leftC);

      const rightC = document.createElement("canvas");
      rightC.width = size;
      rightC.height = size;
      renderPatchHeatmapToCanvas(trace.maps.fused, grid, vmin, vmax, rightC);

      const splitX = Math.round(state.wipePos * size);
      ctx.save();
      ctx.globalAlpha = state.opacity;
      ctx.drawImage(leftC, 0, 0, splitX, size, 0, 0, splitX, size);
      ctx.drawImage(rightC, splitX, 0, size - splitX, size, splitX, 0, size - splitX, size);
      ctx.restore();

      ctx.save();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(splitX, 0);
      ctx.lineTo(splitX, size);
      ctx.stroke();
      ctx.fillStyle = "rgba(11,15,23,0.82)";
      ctx.fillRect(10, 10, 104, 24);
      ctx.fillRect(size - 134, 10, 124, 24);
      ctx.fillStyle = "#e6edf7";
      ctx.font = "bold 12px sans-serif";
      ctx.fillText("{24} only", 18, 26);
      ctx.fillText("{20,24} fused", size - 124, 26);
      ctx.restore();
    } else {
      const vals =
        state.mapMode === "l20" ? trace.maps.l20 : state.mapMode === "l24" ? trace.maps.l24 : trace.maps.fused;
      renderPatchHeatmapToCanvas(vals, grid, vmin, vmax, heatCanvas);
      ctx.save();
      ctx.globalAlpha = state.opacity;
      ctx.drawImage(heatCanvas, 0, 0);
      ctx.restore();
    }

    // Highlight top-k (0.3% = 4) cells
    ctx.save();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    for (const tc of trace.topk_cells) {
      ctx.strokeRect(tc.col * cellPx + 1, tc.row * cellPx + 1, cellPx - 2, cellPx - 2);
    }
    ctx.restore();

    // Hover cell highlight
    if (state.hoverCell !== null && state.hoverCell >= 0 && state.hoverCell < grid * grid) {
      const r = Math.floor(state.hoverCell / grid);
      const c = state.hoverCell % grid;
      ctx.save();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 3;
      ctx.strokeRect(c * cellPx, r * cellPx, cellPx, cellPx);
      ctx.restore();
    }
  }
}

export function drawCalibrationHistogram(canvas: HTMLCanvasElement, trace: TraceBundle): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const scores = trace.decision.calib_scores;
  const tau = trace.decision.tau;
  const band = trace.decision.review_margin;
  const fused = trace.scores.fused;
  const all = [...scores, tau, fused];
  const minX = Math.min(...all) - 0.3;
  const maxX = Math.max(...all) + 0.3;
  const bins = 28;
  const counts = new Array<number>(bins).fill(0);
  const span = Math.max(maxX - minX, 1e-6);

  for (const s of scores) {
    const b = Math.min(bins - 1, Math.max(0, Math.floor(((s - minX) / span) * bins)));
    counts[b]++;
  }
  const maxC = Math.max(...counts, 1);
  const padL = 24;
  const padB = 26;
  const plotW = w - padL * 2;
  const plotH = h - padB - 18;
  const xOf = (v: number) => padL + ((v - minX) / span) * plotW;

  // REVIEW band
  const xLow = xOf(tau - band);
  const xHigh = xOf(tau + band);
  ctx.fillStyle = "rgba(245, 158, 11, 0.18)";
  ctx.fillRect(xLow, 14, Math.max(2, xHigh - xLow), plotH);

  // Histogram bars
  const bw = plotW / bins;
  ctx.fillStyle = "rgba(56, 189, 248, 0.55)";
  for (let i = 0; i < bins; i++) {
    const bh = (counts[i] / maxC) * (plotH - 6);
    ctx.fillRect(padL + i * bw + 1, 14 + plotH - bh, Math.max(1, bw - 2), bh);
  }

  // Tau threshold line
  const xTau = xOf(tau);
  ctx.strokeStyle = "#f59e0b";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(xTau, 10);
  ctx.lineTo(xTau, 14 + plotH);
  ctx.stroke();

  // Current image marker
  const xImg = xOf(fused);
  ctx.strokeStyle = trace.decision.verdict === "PASS" ? "#22c55e" : trace.decision.verdict === "REVIEW" ? "#f59e0b" : "#ef4444";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(xImg, 8);
  ctx.lineTo(xImg, 14 + plotH);
  ctx.stroke();

  ctx.fillStyle = "#93a4c3";
  ctx.font = "11px sans-serif";
  ctx.fillText(`tau=${tau.toFixed(2)}`, Math.min(w - 75, Math.max(4, xTau - 20)), h - 6);
  ctx.fillStyle = "#e6edf7";
  ctx.fillText(`score=${fused.toFixed(2)}`, Math.min(w - 80, Math.max(4, xImg - 24)), 12);
}

export async function drawTopCrops(
  container: HTMLElement,
  trace: TraceBundle,
  baseUrl: string
): Promise<void> {
  const img = await loadImage(`${baseUrl}/${trace.image}`);
  const cellPx = 560 / trace.patch_grid;
  container.innerHTML = "";
  for (const tc of trace.topk_cells.slice(0, 3)) {
    const box = document.createElement("div");
    box.className = "crop-box";
    const c = document.createElement("canvas");
    c.width = 96;
    c.height = 96;
    const cctx = c.getContext("2d");
    if (cctx) {
      const sx = Math.max(0, Math.min(560 - 56, tc.col * cellPx - 21));
      const sy = Math.max(0, Math.min(560 - 56, tc.row * cellPx - 21));
      cctx.drawImage(img, sx, sy, 56, 56, 0, 0, 96, 96);
    }
    const lbl = document.createElement("div");
    lbl.textContent = `Patch (${tc.row},${tc.col}) · ${tc.score.toFixed(2)}`;
    box.append(c, lbl);
    container.appendChild(box);
  }
}
