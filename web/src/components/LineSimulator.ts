import { renderPatchHeatmapToCanvas } from "../colormap";
import { DeterministicLineEngine, type AlphaKey, type SimBoardIndex, type SimItem } from "../sim/engine";

interface Recommendation {
  summary: string;
  issue_candidates: string[];
  check_steps: string[];
  urgency: string;
  disclaimer: string;
  source?: string;
}

interface SimMapData {
  map_fused: number[];
  topk_cells: Array<{ cell: number; row: number; col: number; score: number }>;
}

interface QueuedJob {
  jobId: string;
  kind: "sim" | "upload";
  name: string;
  imgSrc: string;
  simItem?: SimItem;
  base64?: string;
}

interface CompletedResult {
  jobId: string;
  name: string;
  imgSrc: string;
  verdict: string;
  fused: number;
  tau: number;
  label: number | null;
  defectType: string;
  mapData: SimMapData | null;
  timingsMs: { preprocess: number; dino: number; knn: number; clip: number; decision: number };
  recommendation: Recommendation | null;
  errorMsg?: string;
}

type BeltStage = "idle" | "entering" | "scanning" | "analyzing" | "routing";

export class LineSimulatorController {
  private boards: Partial<Record<"visa_pcb1" | "visa_pcb4", SimBoardIndex>> = {};
  private precomputedRecs: Record<string, Recommendation> = {};
  private activeBoard: "visa_pcb4" | "visa_pcb1" = "visa_pcb4";
  private alpha: AlphaKey = "0.05";
  private seed = 42;
  private fovMm = 120;
  private auditMode = false;
  private speedMs = 650;

  private engine: DeterministicLineEngine | null = null;
  private queue: QueuedJob[] = [];
  private results: CompletedResult[] = [];
  private selectedResult: CompletedResult | null = null;
  private activeJob: QueuedJob | null = null;
  private activeResult: CompletedResult | null = null;
  private stage: BeltStage = "idle";
  private running = false;
  private paused = false;
  private root: HTMLElement | null = null;

  async init(): Promise<void> {
    const [b4, b1, recs] = await Promise.all([
      this.fetchJson<SimBoardIndex>("./sim/visa_pcb4/index.json"),
      this.fetchJson<SimBoardIndex>("./sim/visa_pcb1/index.json"),
      this.fetchJson<Record<string, Recommendation>>("./recommendations.json"),
    ]);
    if (b4) this.boards.visa_pcb4 = b4;
    if (b1) this.boards.visa_pcb1 = b1;
    if (recs) this.precomputedRecs = recs;
    if (!this.boards.visa_pcb4 && this.boards.visa_pcb1) this.activeBoard = "visa_pcb1";
    this.resetEngine();
  }

  private async fetchJson<T>(url: string): Promise<T | null> {
    try {
      const r = await fetch(url);
      return r.ok ? ((await r.json()) as T) : null;
    } catch {
      return null;
    }
  }

  private resetEngine(): void {
    const idx = this.boards[this.activeBoard];
    this.engine = idx ? new DeterministicLineEngine(idx, this.alpha, 0.25, this.seed, 24) : null;
  }

  public stop(): void {
    this.paused = true;
    this.running = false;
  }

  public mount(root: HTMLElement): void {
    this.root = root;
    this.render();
  }

  private queueVisaBoards(count: number): void {
    if (!this.engine) return;
    for (let i = 0; i < count; i++) {
      const draw = this.engine.next();
      this.queue.push({
        jobId: `${draw.item.id}_${Date.now()}_${i}`,
        kind: "sim",
        name: draw.item.id,
        imgSrc: `./sim/${this.activeBoard}/${draw.item.image}`,
        simItem: draw.item,
      });
    }
    this.render();
    if (count === 1 && !this.running) void this.runQueue();
  }

  private async handleFilesUpload(files: FileList | null): Promise<void> {
    if (!files || files.length === 0) return;
    const list = Array.from(files);
    for (const file of list) {
      const b64 = await new Promise<string>((resolve) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ""));
        reader.readAsDataURL(file);
      });
      this.queue.push({
        jobId: `up_${file.name}_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        kind: "upload",
        name: file.name,
        imgSrc: b64,
        base64: b64,
      });
    }
    this.render();
    if (!this.running) void this.runQueue();
  }

  private async sleep(ms: number): Promise<void> {
    return new Promise((r) => window.setTimeout(r, ms));
  }

  private async runQueue(): Promise<void> {
    if (this.running) return;
    this.running = true;
    this.paused = false;

    while (this.queue.length > 0 && !this.paused) {
      const job = this.queue.shift()!;
      this.activeJob = job;
      this.activeResult = null;
      this.stage = "entering";
      this.render();
      await this.sleep(this.speedMs);
      if (this.paused) break;

      this.stage = "scanning";
      this.render();
      const resPromise = this.processJob(job);
      await this.sleep(this.speedMs);
      this.activeResult = await resPromise;
      if (this.paused) break;

      this.stage = "analyzing";
      this.render();
      await this.sleep(this.speedMs);
      if (this.paused) break;

      this.stage = "routing";
      this.render();
      await this.sleep(Math.round(this.speedMs * 0.85));

      this.results.unshift(this.activeResult);
      this.selectedResult = this.activeResult;
      this.activeJob = null;
      this.activeResult = null;
      this.stage = "idle";
      this.render();
    }
    this.running = false;
    this.stage = "idle";
    this.render();
  }

  private async processJob(job: QueuedJob): Promise<CompletedResult> {
    const idx = this.boards[this.activeBoard]!;
    const tau = idx.taus[this.alpha];

    if (job.kind === "sim" && job.simItem) {
      const item = job.simItem;
      const verdict = item.verdicts[this.alpha];
      const mapData = await this.fetchJson<SimMapData>(`./sim/${this.activeBoard}/${item.map_json}`);
      const rec = this.getRecForSim(item, verdict, tau, mapData);
      return {
        jobId: job.jobId,
        name: job.name,
        imgSrc: job.imgSrc,
        verdict,
        fused: item.scores.fused,
        tau,
        label: item.label,
        defectType: item.defect_type,
        mapData,
        timingsMs: item.timings_ms,
        recommendation: rec,
      };
    }

    // Uploaded custom image -> call local FastAPI /infer
    try {
      const res = await fetch("http://127.0.0.1:8000/infer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: job.name,
          image_base64: job.base64,
          board: this.activeBoard,
          alpha: this.alpha,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      return {
        jobId: job.jobId,
        name: job.name,
        imgSrc: job.imgSrc,
        verdict: data.verdict,
        fused: data.scores.fused,
        tau: data.tau,
        label: null,
        defectType: "uploaded",
        mapData: { map_fused: data.map_fused, topk_cells: data.topk_cells },
        timingsMs: data.timings_ms,
        recommendation: data.recommendation,
      };
    } catch {
      return {
        jobId: job.jobId,
        name: job.name,
        imgSrc: job.imgSrc,
        verdict: "REVIEW",
        fused: tau,
        tau,
        label: null,
        defectType: "uploaded",
        mapData: null,
        timingsMs: { preprocess: 0, dino: 0, knn: 0, clip: 0, decision: 0 },
        recommendation: {
          summary: "Local inference server (127.0.0.1:8000) is offline; start server/app.py to score custom uploads.",
          issue_candidates: ["other/unclear"],
          check_steps: ["Run: uvicorn server.app:app --host 127.0.0.1 --port 8000, then re-upload."],
          urgency: "medium",
          disclaimer: "AI suggestion, verify visually.",
          source: "offline_notice",
        },
        errorMsg: "Inference server offline",
      };
    }
  }

  private getRecForSim(item: SimItem, verdict: string, tau: number, mapData: SimMapData | null): Recommendation | null {
    if (verdict === "PASS") return null;
    const cached = this.precomputedRecs[item.id];
    if (cached) return cached;
    const top = mapData?.topk_cells?.[0];
    const loc = top ? `patch (${top.row}, ${top.col})` : "highest-scoring patch";
    return {
      summary: `${this.activeBoard} scored ${item.scores.fused.toFixed(3)} vs tau=${tau.toFixed(3)} (${verdict}).`,
      issue_candidates: verdict === "REVIEW" ? ["missing/shifted component", "other/unclear"] : ["missing/shifted component", "damage/scratch"],
      check_steps: [`Inspect ${loc} visually against the 4 golden references.`],
      urgency: verdict === "REVIEW" ? "medium" : "high",
      disclaimer: "AI suggestion, verify visually. Verdict is set solely by the calibrated inspection pipeline.",
      source: "rules_fallback",
    };
  }

  private render(): void {
    if (!this.root) return;
    const idx = this.boards[this.activeBoard];
    if (!idx) {
      this.root.innerHTML = `<div class="card"><h3>Line Simulator</h3><p>Run <code>python -m v3.export.trace --sim</code> first.</p></div>`;
      return;
    }

    const tau = idx.taus[this.alpha];
    const passCount = this.results.filter((r) => r.verdict === "PASS").length;
    const reviewCount = this.results.filter((r) => r.verdict === "REVIEW").length;
    const reworkCount = this.results.filter((r) => r.verdict === "REWORK" || r.verdict === "REJECT").length;
    const missed = this.results.filter((r) => r.label === 1 && r.verdict === "PASS").length;
    const falseAlarms = this.results.filter((r) => r.label === 0 && r.verdict !== "PASS").length;
    const boardLabel = this.activeBoard === "visa_pcb4" ? "PCB4" : "PCB1";

    const beltActive = this.stage === "entering" || this.stage === "routing";
    const boardLeftPct =
      this.stage === "entering" ? 14 :
      this.stage === "scanning" ? 37 :
      this.stage === "analyzing" ? 61 :
      this.stage === "routing" ? 86 : 6;
    const routeClass =
      this.stage === "routing" && this.activeResult
        ? this.activeResult.verdict === "PASS"
          ? "route-pass"
          : this.activeResult.verdict === "REVIEW"
          ? "route-review"
          : "route-rework"
        : "";
    const curVerdict = this.activeResult?.verdict ?? "IDLE";
    const mmPerPx = this.fovMm / 560;
    const patchMm = this.fovMm / 40;
    const detail = this.selectedResult;

    this.root.innerHTML = `
      <section class="card sim-controls">
        <div class="controls-row">
          <label class="slider-group">Reference Model
            <select id="sim-board">
              ${this.boards.visa_pcb4 ? `<option value="visa_pcb4" ${this.activeBoard === "visa_pcb4" ? "selected" : ""}>PCB4 (AUROC ${this.boards.visa_pcb4.auroc_fused.toFixed(4)})</option>` : ""}
              ${this.boards.visa_pcb1 ? `<option value="visa_pcb1" ${this.activeBoard === "visa_pcb1" ? "selected" : ""}>PCB1 (AUROC ${this.boards.visa_pcb1.auroc_fused.toFixed(4)})</option>` : ""}
            </select>
          </label>
          <label class="slider-group">&alpha;
            <select id="sim-alpha">
              <option value="0.02" ${this.alpha === "0.02" ? "selected" : ""}>0.02 (&tau;=${idx.taus["0.02"].toFixed(2)})</option>
              <option value="0.05" ${this.alpha === "0.05" ? "selected" : ""}>0.05 (&tau;=${idx.taus["0.05"].toFixed(2)})</option>
              <option value="0.10" ${this.alpha === "0.10" ? "selected" : ""}>0.10 (&tau;=${idx.taus["0.10"].toFixed(2)})</option>
            </select>
          </label>
          <label class="upload-btn btn">
            Upload 1 or Batch Images
            <input id="sim-upload" type="file" accept="image/*" multiple style="display:none">
          </label>
          <button id="q-one">+1 VisA Board</button>
          <button id="q-batch">+6 VisA Batch</button>
          <button id="q-start" class="active">${this.running ? "Pause Line" : `Start Line (${this.queue.length})`}</button>
          <button id="q-clear">Clear</button>
          <button id="sim-audit" class="${this.auditMode ? "active" : ""}">Audit Mode</button>
        </div>
      </section>

      <section class="cake-machine card">
        <div class="machine-header">
          <span><strong>Automated Inspection Line</strong> · Queue: ${this.queue.length} waiting</span>
          <div class="tower-light">
            <span class="tl tl-pass ${curVerdict === "PASS" ? "lit" : ""}">OK</span>
            <span class="tl tl-review ${curVerdict === "REVIEW" ? "lit" : ""}">REVIEW</span>
            <span class="tl tl-rework ${curVerdict === "REWORK" || curVerdict === "REJECT" ? "lit" : ""}">REWORK</span>
          </div>
        </div>

        <div class="belt-stage">
          <div class="station-hood hood-cam ${this.stage === "scanning" ? "active" : ""}">
            <div class="hood-label">1. Camera &amp; Laser Gate</div>
            <div class="hood-led ${this.stage === "scanning" ? "on" : ""}"></div>
          </div>
          <div class="station-hood hood-ai ${this.stage === "analyzing" ? "active" : ""}">
            <div class="hood-label">2. DINOv2 + CLIP Scan</div>
            <div class="hood-score">${this.activeResult ? `${this.activeResult.fused.toFixed(2)} / &tau;=${tau.toFixed(2)}` : "Ready"}</div>
          </div>

          <div class="conveyor-belt ${beltActive ? "rolling" : ""}">
            <div class="belt-treads"></div>
          </div>

          ${this.activeJob ? `
            <div class="moving-pcb ${routeClass}" style="left:${boardLeftPct}%">
              <img src="${this.activeJob.imgSrc}" alt="${this.activeJob.name}" />
              ${this.stage === "scanning" ? `<div class="laser-beam"></div>` : ""}
              ${(this.stage === "analyzing" || this.stage === "routing") && this.activeResult?.mapData ? `<canvas id="belt-heat" width="112" height="112"></canvas>` : ""}
              <span class="pcb-tag">${this.activeResult ? this.activeResult.verdict : this.stage.toUpperCase()}</span>
            </div>
          ` : ""}

          <div class="output-bins">
            <div class="bin bin-pass ${routeClass === "route-pass" ? "glow" : ""}"><strong>OK</strong><span>${passCount}</span></div>
            <div class="bin bin-review ${routeClass === "route-review" ? "glow" : ""}"><strong>REVIEW</strong><span>${reviewCount}</span></div>
            <div class="bin bin-rework ${routeClass === "route-rework" ? "glow" : ""}"><strong>REWORK</strong><span>${reworkCount}</span></div>
          </div>
        </div>

        ${this.queue.length > 0 ? `
          <div class="queue-strip">
            <span class="gallery-meta">In Queue:</span>
            ${this.queue.slice(0, 10).map((q) => `<img class="q-thumb" src="${q.imgSrc}" title="${q.name}" />`).join("")}
            ${this.queue.length > 10 ? `<span class="gallery-meta">+${this.queue.length - 10} more</span>` : ""}
          </div>
        ` : ""}
      </section>

      <section class="sim-kpi-strip card">
        <div class="kpi-caption">Batch Summary — <strong>this simulated run on ${boardLabel}</strong> (scanned=${this.results.length}, &alpha;=${this.alpha}):</div>
        <div class="kpi-cells">
          <div><span>Scanned</span><strong>${this.results.length}</strong></div>
          <div><span>PASS</span><strong>${passCount}</strong></div>
          <div><span>REVIEW</span><strong>${reviewCount}</strong></div>
          <div><span>REWORK</span><strong>${reworkCount}</strong></div>
          <div><span>FOV / Patch</span><strong>${patchMm.toFixed(2)} mm</strong></div>
          ${this.auditMode ? `<div><span>Missed Defects</span><strong>${missed}</strong></div><div><span>False Alarms</span><strong>${falseAlarms}</strong></div>` : ""}
        </div>
      </section>

      <section class="inspector-grid">
        <div class="card">
          <h3>Batch Results (${this.results.length})</h3>
          ${this.results.length === 0 ? `<p class="gallery-meta">Upload 1 or more images, or queue VisA boards above to start the line.</p>` : `
            <div class="batch-list">
              ${this.results.map((r) => `
                <button class="batch-row ${detail?.jobId === r.jobId ? "active" : ""}" data-rid="${r.jobId}">
                  <img src="${r.imgSrc}" alt="${r.name}" />
                  <div class="batch-row-info">
                    <strong>${r.name}</strong>
                    <span class="gallery-meta">fused=${r.fused.toFixed(3)} (&tau;=${r.tau.toFixed(3)})${this.auditMode && r.label !== null ? ` · true=${r.label === 1 ? "DEFECT" : "NORMAL"}` : ""}</span>
                  </div>
                  <span class="pill pill-${r.verdict}">${r.verdict}</span>
                </button>
              `).join("")}
            </div>
          `}
        </div>

        <div class="detail-panel">
          ${detail ? `
            <div class="card">
              <h3>Selected Board: ${detail.name}</h3>
              <div style="display:flex;gap:14px;align-items:flex-start;flex-wrap:wrap">
                <canvas id="detail-heat" width="224" height="224" style="border-radius:8px;border:1px solid var(--border)"></canvas>
                <div style="flex:1;min-width:190px">
                  <div class="verdict-stamp pill-${detail.verdict}">${detail.verdict}</div>
                  <p class="gallery-meta" style="margin-top:8px">Fused: <strong>${detail.fused.toFixed(4)}</strong> | &tau;: <strong>${detail.tau.toFixed(4)}</strong></p>
                  <p class="gallery-meta">Timings: DINO ${detail.timingsMs.dino} ms · kNN ${detail.timingsMs.knn} ms · CLIP ${detail.timingsMs.clip} ms</p>
                  <label class="slider-group">FOV ${this.fovMm}mm (${mmPerPx.toFixed(2)} mm/px)
                    <input id="sim-fov" type="range" min="50" max="240" step="10" value="${this.fovMm}">
                  </label>
                </div>
              </div>
            </div>
            <div class="card">
              <h3>Recommendation (${detail.verdict})</h3>
              ${detail.recommendation ? `
                <p style="margin:4px 0 8px">${detail.recommendation.summary}</p>
                <p class="gallery-meta"><strong>Candidates:</strong> ${detail.recommendation.issue_candidates.join(", ")} · <strong>Urgency:</strong> ${detail.recommendation.urgency}</p>
                <ul style="margin:6px 0 8px 18px;font-size:0.84rem">${detail.recommendation.check_steps.map((s) => `<li>${s}</li>`).join("")}</ul>
                <div class="gallery-meta"><em>${detail.recommendation.disclaimer}</em></div>
              ` : `<p class="gallery-meta">Board passed below &tau;; no rework or operator review needed.</p>`}
            </div>
          ` : `<div class="card"><h3>Board Details &amp; Recommendations</h3><p class="gallery-meta">Click any completed board in the Batch Results list to inspect its anomaly heatmap and recommendation.</p></div>`}
        </div>
      </section>
    `;

    this.bindEvents();
    this.drawCanvases();
  }

  private bindEvents(): void {
    if (!this.root) return;
    this.root.querySelector<HTMLSelectElement>("#sim-board")?.addEventListener("change", (e) => {
      this.activeBoard = (e.target as HTMLSelectElement).value as "visa_pcb1" | "visa_pcb4";
      this.resetEngine();
      this.render();
    });
    this.root.querySelector<HTMLSelectElement>("#sim-alpha")?.addEventListener("change", (e) => {
      this.alpha = (e.target as HTMLSelectElement).value as AlphaKey;
      this.resetEngine();
      this.render();
    });
    this.root.querySelector<HTMLInputElement>("#sim-upload")?.addEventListener("change", (e) => {
      void this.handleFilesUpload((e.target as HTMLInputElement).files);
    });
    this.root.querySelector("#q-one")?.addEventListener("click", () => this.queueVisaBoards(1));
    this.root.querySelector("#q-batch")?.addEventListener("click", () => this.queueVisaBoards(6));
    this.root.querySelector("#q-start")?.addEventListener("click", () => {
      if (this.running) {
        this.stop();
        this.render();
      } else {
        void this.runQueue();
      }
    });
    this.root.querySelector("#q-clear")?.addEventListener("click", () => {
      this.stop();
      this.queue = [];
      this.results = [];
      this.selectedResult = null;
      this.activeJob = null;
      this.activeResult = null;
      this.stage = "idle";
      this.render();
    });
    this.root.querySelector("#sim-audit")?.addEventListener("click", () => {
      this.auditMode = !this.auditMode;
      this.render();
    });
    this.root.querySelector<HTMLInputElement>("#sim-fov")?.addEventListener("input", (e) => {
      this.fovMm = Number((e.target as HTMLInputElement).value);
      this.render();
    });
    this.root.querySelectorAll<HTMLButtonElement>("[data-rid]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.selectedResult = this.results.find((r) => r.jobId === btn.dataset.rid) ?? null;
        this.render();
      });
    });
  }

  private drawCanvases(): void {
    const beltHeat = this.root?.querySelector<HTMLCanvasElement>("#belt-heat");
    if (beltHeat && this.activeResult?.mapData) {
      const v = this.activeResult.mapData.map_fused;
      renderPatchHeatmapToCanvas(v, 40, Math.min(...v), Math.max(...v), beltHeat);
    }
    const detailHeat = this.root?.querySelector<HTMLCanvasElement>("#detail-heat");
    if (detailHeat && this.selectedResult) {
      const ctx = detailHeat.getContext("2d");
      if (!ctx) return;
      const im = new Image();
      im.src = this.selectedResult.imgSrc;
      im.onload = () => {
        ctx.clearRect(0, 0, 224, 224);
        ctx.drawImage(im, 0, 0, 224, 224);
        if (this.selectedResult?.mapData) {
          const vals = this.selectedResult.mapData.map_fused;
          const h = document.createElement("canvas");
          h.width = 224;
          h.height = 224;
          renderPatchHeatmapToCanvas(vals, 40, Math.min(...vals), Math.max(...vals), h);
          ctx.save();
          ctx.globalAlpha = 0.5;
          ctx.drawImage(h, 0, 0);
          ctx.restore();
          const cp = 224 / 40;
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2;
          for (const tc of this.selectedResult.mapData.topk_cells) {
            ctx.strokeRect(tc.col * cp, tc.row * cp, cp, cp);
          }
        }
      };
    }
  }
}
