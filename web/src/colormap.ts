/** Perceptually uniform Turbo-inspired colormap for 40x40 patch heatmaps. */
export function turboColor(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  const r = Math.round(255 * Math.max(0, Math.min(1, 0.135 + x * (4.6 - x * (10.5 - x * (8.9 - 2.9 * x))))));
  const g = Math.round(255 * Math.max(0, Math.min(1, 0.09 + x * (2.6 + x * (1.2 - x * (5.9 - 2.1 * x))))));
  const b = Math.round(255 * Math.max(0, Math.min(1, 0.23 + x * (4.9 - x * (15.1 - x * (14.4 - 4.4 * x))))));
  return [r, g, b];
}

export function renderPatchHeatmapToCanvas(
  values: number[],
  grid: number,
  vmin: number,
  vmax: number,
  targetCanvas: HTMLCanvasElement
): void {
  const off = document.createElement("canvas");
  off.width = grid;
  off.height = grid;
  const octx = off.getContext("2d");
  if (!octx) return;
  const img = octx.createImageData(grid, grid);
  const span = Math.max(vmax - vmin, 1e-6);
  for (let i = 0; i < grid * grid; i++) {
    const t = (values[i] - vmin) / span;
    const [r, g, b] = turboColor(t);
    const p = i * 4;
    img.data[p] = r;
    img.data[p + 1] = g;
    img.data[p + 2] = b;
    img.data[p + 3] = 255;
  }
  octx.putImageData(img, 0, 0);

  const ctx = targetCanvas.getContext("2d");
  if (!ctx) return;
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
  ctx.drawImage(off, 0, 0, targetCanvas.width, targetCanvas.height);
}
