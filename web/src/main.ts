import "./styles.css";
import { STEP_TITLES, drawCalibrationHistogram, drawTopCrops, renderPinnedCanvas, type StageState } from "./components/PinnedStage";
import { renderEvidenceView } from "./components/EvidenceView";
import { LineSimulatorController } from "./components/LineSimulator";
import type { ResultsFinal, TraceBundle, TraceIndex } from "./types";

const BASE_TRACES = "./traces";

let indexData: TraceIndex | null = null;
let resultsData: ResultsFinal | null = null;
let activeTrace: TraceBundle | null = null;
let activeTab: "inspector" | "simulator" | "evidence" = "inspector";
let autoplayTimer: number | null = null;
const simController = new LineSimulatorController();

const state: StageState = {
  step: 0,
  pcaLayer: "l24",
  mapMode: "wipe",
  opacity: 0.65,
  wipePos: 0.5,
  hoverCell: null,
  revealTruth: false,
};

async function fetchJson<T>(url: string): Promise<T | null> {
  try {
    const res = await fetch(url);
    return res.ok ? ((await res.json()) as T) : null;
  } catch {
    return null;
  }
}

async function selectTrace(id: string): Promise<void> {
  const t = await fetchJson<TraceBundle>(`${BASE_TRACES}/${id}/trace.json`);
  if (t) {
    activeTrace = t;
    state.hoverCell = null;
    state.revealTruth = false;
    render();
  }
}

function toggleAutoplay(): void {
  if (autoplayTimer !== null) {
    window.clearInterval(autoplayTimer);
    autoplayTimer = null;
    render();
    return;
  }
  autoplayTimer = window.setInterval(() => {
    state.step = (state.step + 1) % STEP_TITLES.length;
    render();
  }, 2600);
  render();
}

function renderStepDetail(container: HTMLElement, trace: TraceBundle): void {
  const s = state.step;
  const baseUrl = `${BASE_TRACES}/${trace.id}`;
  const overrideKey = `override_${trace.id}`;
  const savedOverride = window.localStorage.getItem(overrideKey);

  if (s === 0) {
    container.innerHTML = `
      <div class="card">
        <h3>Step 1 · Input &amp; 40&times;40 Patch Grid</h3>
        <p>Original resolution <code>${trace.orig_size[0]}&times;${trace.orig_size[1]}</code> is resized to <code>560&times;560</code> and split into <strong>${trace.patch_grid}&times;${trace.patch_grid} = ${trace.patch_grid ** 2}</strong> patches (14 px each).</p>
        <p class="gallery-meta">Selection reason: ${trace.selection_reason}</p>
      </div>`;
  } else if (s === 1) {
    container.innerHTML = `
      <div class="card">
        <h3>Step 2 · DINOv2 ViT-L/14-reg Multi-Layer Features</h3>
        <p>PCA(3) projection of 1024-D patch tokens fitted on the 4 normal references. Layer 20 preserves fine traces; Layer 24 captures broader structure.</p>
        <div class="controls-row">
          <button id="pca-l20" class="${state.pcaLayer === "l20" ? "active" : ""}">Layer 20</button>
          <button id="pca-l24" class="${state.pcaLayer === "l24" ? "active" : ""}">Layer 24</button>
        </div>
      </div>`;
    container.querySelector("#pca-l20")?.addEventListener("click", () => { state.pcaLayer = "l20"; render(); });
    container.querySelector("#pca-l24")?.addEventListener("click", () => { state.pcaLayer = "l24"; render(); });
  } else if (s === 2) {
    const hoverInfo = state.hoverCell !== null
      ? (() => {
          const [ri, ci, dist] = trace.nn.l24[state.hoverCell] ?? [0, 0, 0];
          return `Cell #${state.hoverCell} &rarr; nearest Ref #${ri + 1} cell #${ci} (cosine dist <strong>${dist.toFixed(4)}</strong>)`;
        })()
      : "Hover over the board canvas to inspect nearest reference patch correspondence.";
    container.innerHTML = `
      <div class="card">
        <h3>Step 3 · 4-Shot Patch kNN &amp; {24} &rarr; {20,24} Gain</h3>
        <p>3&times;3 spatial aggregation (<code>agg_radius=1</code>) followed by top-4 patch mean (<code>topk_frac=0.003</code>). White boxes mark the top-4 patches.</p>
        <div class="controls-row" style="margin-bottom:10px">
          <button data-map="wipe" class="${state.mapMode === "wipe" ? "active" : ""}">Wipe {24} vs {20,24}</button>
          <button data-map="fused" class="${state.mapMode === "fused" ? "active" : ""}">{20,24} Combined</button>
          <button data-map="l24" class="${state.mapMode === "l24" ? "active" : ""}">Layer 24</button>
          <button data-map="l20" class="${state.mapMode === "l20" ? "active" : ""}">Layer 20</button>
        </div>
        <div class="controls-row">
          <label class="slider-group">Opacity <input id="op-slider" type="range" min="0.1" max="1" step="0.05" value="${state.opacity}"></label>
          ${state.mapMode === "wipe" ? `<label class="slider-group">Wipe <input id="wipe-slider" type="range" min="0.05" max="0.95" step="0.02" value="${state.wipePos}"></label>` : ""}
        </div>
        <div class="legend-bar"></div>
        <div class="gallery-meta">Low distance (normal) &harr; High distance (anomalous) · {24} fused=${trace.scores.fused_l24_only.toFixed(3)} vs {20,24} fused=${trace.scores.fused.toFixed(3)}</div>
      </div>
      <div class="card">
        <h3>4 Golden References (${trace.dataset})</h3>
        <div class="ref-grid">
          ${trace.refs.map((r, i) => {
            const hl = state.hoverCell !== null && trace.nn.l24[state.hoverCell]?.[0] === i;
            return `<div class="ref-thumb ${hl ? "highlight" : ""}"><img src="${baseUrl}/${r}" alt="Ref ${i + 1}" /></div>`;
          }).join("")}
        </div>
        <p class="gallery-meta" style="margin-top:8px">${hoverInfo}</p>
      </div>`;
    container.querySelectorAll<HTMLButtonElement>("[data-map]").forEach((btn) => {
      btn.addEventListener("click", () => { state.mapMode = btn.dataset.map as StageState["mapMode"]; render(); });
    });
    container.querySelector<HTMLInputElement>("#op-slider")?.addEventListener("input", (e) => {
      state.opacity = Number((e.target as HTMLInputElement).value);
      const c = document.querySelector<HTMLCanvasElement>("#pinned-canvas");
      if (c && activeTrace) void renderPinnedCanvas(c, activeTrace, `${BASE_TRACES}/${activeTrace.id}`, state);
    });
    container.querySelector<HTMLInputElement>("#wipe-slider")?.addEventListener("input", (e) => {
      state.wipePos = Number((e.target as HTMLInputElement).value);
      const c = document.querySelector<HTMLCanvasElement>("#pinned-canvas");
      if (c && activeTrace) void renderPinnedCanvas(c, activeTrace, `${BASE_TRACES}/${activeTrace.id}`, state);
    });
  } else if (s === 3) {
    const dw = Math.min(100, Math.max(5, 50 + trace.scores.dino_z * 12));
    const cw = Math.min(100, Math.max(5, 50 + trace.scores.clip_z * 12));
    const fw = Math.min(100, Math.max(5, 50 + trace.scores.fused * 12));
    container.innerHTML = `
      <div class="card">
        <h3>Step 4 · DINO + CLIP Robust Fusion</h3>
        <div class="bar-row"><span>DINO (0.7)</span><div class="bar-track"><div class="bar-fill" style="width:${dw}%"></div></div><strong>${trace.scores.dino_z.toFixed(3)}</strong></div>
        <div class="bar-row"><span>CLIP (0.3)</span><div class="bar-track"><div class="bar-fill" style="width:${cw}%"></div></div><strong>${trace.scores.clip_z.toFixed(3)}</strong></div>
        <div class="bar-row"><span>Fused</span><div class="bar-track"><div class="bar-fill" style="width:${fw}%"></div></div><strong>${trace.scores.fused.toFixed(3)}</strong></div>
        <p class="gallery-meta">CLIP category key: <code>${trace.prompts.category_used}</code> (raw=${trace.scores.clip_raw.toFixed(4)}). Note: once {20,24} is active, CLIP adds only +0.006 to +0.011 on VisA PCB1–4.</p>
      </div>`;
  } else if (s === 4) {
    container.innerHTML = `
      <div class="card">
        <h3>Step 5 · Split Conformal Triage (&alpha;=${trace.decision.alpha})</h3>
        <canvas id="hist-canvas" width="520" height="190" style="width:100%;height:auto"></canvas>
        <p>Fused score <strong>${trace.scores.fused.toFixed(4)}</strong> vs threshold <strong>&tau;=${trace.decision.tau.toFixed(4)}</strong> (margin=${trace.decision.margin >= 0 ? "+" : ""}${trace.decision.margin.toFixed(4)}).</p>
        <div class="verdict-stamp pill-${trace.decision.verdict}">${trace.decision.verdict}</div>
      </div>`;
    const hc = container.querySelector<HTMLCanvasElement>("#hist-canvas");
    if (hc) drawCalibrationHistogram(hc, trace);
  } else {
    container.innerHTML = `
      <div class="card">
        <h3>Step 6 · Operator Triage Card</h3>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">
          <div class="verdict-stamp pill-${trace.decision.verdict}">${trace.decision.verdict}</div>
          <button id="reveal-btn">${state.revealTruth ? `True label: ${trace.label === 1 ? `DEFECT (${trace.defect_type})` : "NORMAL"}` : "Reveal ground truth"}</button>
        </div>
        <p class="gallery-meta" style="margin-top:8px">Top-3 suspect patches (patch-level explanation; pixel localisation not evaluated):</p>
        <div id="crops-slot" class="crops-grid"></div>
      </div>
      <div class="card">
        <h3>Operator Decision (localStorage only, no retraining)</h3>
        <div class="controls-row">
          <button id="op-accept" class="${savedOverride === "ACCEPT" ? "active" : ""}">Accept verdict</button>
          <button id="op-override" class="${savedOverride === "OVERRIDE" ? "active" : ""}">Override verdict</button>
          <span class="gallery-meta">${savedOverride ? `Saved locally: ${savedOverride}` : "Not yet reviewed"}</span>
        </div>
      </div>`;
    const cropsSlot = container.querySelector<HTMLElement>("#crops-slot");
    if (cropsSlot) void drawTopCrops(cropsSlot, trace, baseUrl);
    container.querySelector("#reveal-btn")?.addEventListener("click", () => { state.revealTruth = !state.revealTruth; render(); });
    container.querySelector("#op-accept")?.addEventListener("click", () => { window.localStorage.setItem(overrideKey, "ACCEPT"); render(); });
    container.querySelector("#op-override")?.addEventListener("click", () => { window.localStorage.setItem(overrideKey, "OVERRIDE"); render(); });
  }
}

function render(): void {
  const app = document.querySelector<HTMLElement>("#app");
  if (!app) return;
  const theme = document.documentElement.getAttribute("data-theme") || "dark";

  app.innerHTML = `
    <div class="app-shell">
      <header class="topbar">
        <div class="brand">
          <div class="brand-dot"></div>
          <div>
            <h1>Few-Shot PCB Inspection Triage</h1>
            <span>DINOv2 {20,24} + CLIP ViT-L/14-336 · Split Conformal (&alpha;=0.05)</span>
          </div>
        </div>
        <div class="nav-controls">
          <button id="tab-insp" class="${activeTab === "inspector" ? "active" : ""}">Pipeline Inspector</button>
          <button id="tab-sim" class="${activeTab === "simulator" ? "active" : ""}">Line Simulator</button>
          <button id="tab-evid" class="${activeTab === "evidence" ? "active" : ""}">Evidence &amp; ROI</button>
          <button id="theme-btn">${theme === "dark" ? "Light theme" : "Dark theme"}</button>
        </div>
      </header>
      <main id="main-slot"></main>
      <footer class="footer-honesty">
        <strong>Honesty &amp; Licensing:</strong> Replay of public VisA test images (CC BY 4.0); no real camera. Maps are 40&times;40 patch-level explanations (localisation not evaluated).
        MVTec LOCO &amp; AutoVI: CC BY-NC-SA (not redistributed in repo).
      </footer>
    </div>`;

  app.querySelector("#tab-insp")?.addEventListener("click", () => { simController.stop(); activeTab = "inspector"; render(); });
  app.querySelector("#tab-sim")?.addEventListener("click", () => { activeTab = "simulator"; render(); });
  app.querySelector("#tab-evid")?.addEventListener("click", () => { simController.stop(); activeTab = "evidence"; render(); });
  app.querySelector("#theme-btn")?.addEventListener("click", () => {
    document.documentElement.setAttribute("data-theme", theme === "dark" ? "light" : "dark");
    render();
  });

  const main = app.querySelector<HTMLElement>("#main-slot")!;
  if (activeTab === "simulator") {
    simController.mount(main);
    return;
  }
  if (activeTab === "evidence") {
    renderEvidenceView(main, resultsData);
    return;
  }

  if (!indexData || !activeTrace) {
    main.innerHTML = `<div class="card"><h3>No exported traces found</h3><p>Run <code>python -m v3.export.trace --ids auto</code> to generate <code>web/public/traces/</code>.</p></div>`;
    return;
  }

  main.innerHTML = `
    <section class="gallery-strip">
      ${indexData.traces
        .map(
          (t) => `<button class="gallery-card ${t.id === activeTrace!.id ? "active" : ""}" data-tid="${t.id}">
            <div class="gallery-title"><span>${t.tag}</span><span class="pill pill-${t.verdict}">${t.verdict}</span></div>
            <div class="gallery-meta">${t.dataset} · fused=${t.fused.toFixed(2)} (&tau;=${t.tau.toFixed(2)})</div>
          </button>`
        )
        .join("")}
    </section>
    <section class="stepper-bar">
      <div class="step-pills">
        ${STEP_TITLES.map((title, idx) => `<button class="step-pill ${idx === state.step ? "active" : ""}" data-step="${idx}">${title}</button>`).join("")}
      </div>
      <div class="nav-controls">
        <button id="prev-btn">&larr; Prev</button>
        <button id="play-btn">${autoplayTimer !== null ? "Pause" : "Autoplay"}</button>
        <button id="next-btn">Next &rarr;</button>
      </div>
      <div class="progress-track"><div class="progress-fill" style="width:${((state.step + 1) / STEP_TITLES.length) * 100}%"></div></div>
    </section>
    <section class="inspector-grid">
      <div class="stage-panel">
        <div class="canvas-wrap">
          <canvas id="pinned-canvas" width="560" height="560"></canvas>
          <div class="scanline ${state.step === 0 ? "active" : ""}"></div>
        </div>
        <div class="stage-caption">
          <span>${activeTrace.id} · ${activeTrace.dataset} · seed=${activeTrace.seed}</span>
          <span>Patch-level explanation (localisation not evaluated)</span>
        </div>
      </div>
      <div id="detail-slot" class="detail-panel"></div>
    </section>`;

  main.querySelectorAll<HTMLButtonElement>("[data-tid]").forEach((b) => {
    b.addEventListener("click", () => void selectTrace(b.dataset.tid!));
  });
  main.querySelectorAll<HTMLButtonElement>("[data-step]").forEach((b) => {
    b.addEventListener("click", () => { state.step = Number(b.dataset.step); render(); });
  });
  main.querySelector("#prev-btn")?.addEventListener("click", () => { state.step = (state.step + STEP_TITLES.length - 1) % STEP_TITLES.length; render(); });
  main.querySelector("#next-btn")?.addEventListener("click", () => { state.step = (state.step + 1) % STEP_TITLES.length; render(); });
  main.querySelector("#play-btn")?.addEventListener("click", toggleAutoplay);

  const canvas = main.querySelector<HTMLCanvasElement>("#pinned-canvas");
  if (canvas) {
    void renderPinnedCanvas(canvas, activeTrace, `${BASE_TRACES}/${activeTrace.id}`, state);
    canvas.addEventListener("mousemove", (e) => {
      if (state.step !== 2 || !activeTrace) return;
      const rect = canvas.getBoundingClientRect();
      const col = Math.min(activeTrace.patch_grid - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * activeTrace.patch_grid)));
      const row = Math.min(activeTrace.patch_grid - 1, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * activeTrace.patch_grid)));
      const cell = row * activeTrace.patch_grid + col;
      if (state.hoverCell !== cell) {
        state.hoverCell = cell;
        void renderPinnedCanvas(canvas, activeTrace, `${BASE_TRACES}/${activeTrace.id}`, state);
      }
    });
  }
  const detailSlot = main.querySelector<HTMLElement>("#detail-slot");
  if (detailSlot) renderStepDetail(detailSlot, activeTrace);
}

window.addEventListener("keydown", (e) => {
  if (activeTab !== "inspector") return;
  if (e.key === "ArrowRight") { state.step = (state.step + 1) % STEP_TITLES.length; render(); }
  if (e.key === "ArrowLeft") { state.step = (state.step + STEP_TITLES.length - 1) % STEP_TITLES.length; render(); }
});

async function init(): Promise<void> {
  [indexData, resultsData] = await Promise.all([
    fetchJson<TraceIndex>(`${BASE_TRACES}/index.json`),
    fetchJson<ResultsFinal>("./results_final.json"),
  ]);
  await simController.init();
  if (indexData && indexData.traces.length > 0) {
    await selectTrace(indexData.traces[0].id);
  } else {
    render();
  }
}

void init();
