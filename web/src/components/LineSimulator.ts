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
  calibrated: boolean;
  label: number | null;
  defectType: string;
  mapData: SimMapData | null;
  timingsMs: { preprocess: number; dino: number; knn: number; clip: number; decision: number };
  recommendation: Recommendation | null;
}

type BeltStage = "idle" | "entering" | "scanning" | "analyzing" | "routing";
type BoardChoice = "visa_pcb4" | "visa_pcb1" | "custom";

function friendlyVerdict(v: string): string {
  if (v === "PASS") return "OK · Looks Normal";
  if (v === "REVIEW") return "Needs Review";
  if (v === "REWORK" || v === "REJECT") return "Defect Found";
  return v;
}

export class LineSimulatorController {
  private boards: Partial<Record<"visa_pcb1" | "visa_pcb4", SimBoardIndex>> = {};
  private precomputedRecs: Record<string, Recommendation> = {};
  private activeBoard: BoardChoice = "visa_pcb4";
  private customRefs: string[] = [];
  private alpha: AlphaKey = "0.05";
  private seed = 42;
  private speedMs = 600;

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
    const key = this.activeBoard === "custom" ? "visa_pcb4" : this.activeBoard;
    const idx = this.boards[key];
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
    if (!this.engine || this.activeBoard === "custom") return;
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
    if (!this.running) void this.runQueue();
  }

  private async readFilesAsBase64(files: FileList | null, maxFiles?: number): Promise<Array<{ name: string; b64: string }>> {
    if (!files || files.length === 0) return [];
    const list = maxFiles ? Array.from(files).slice(0, maxFiles) : Array.from(files);
    const out: Array<{ name: string; b64: string }> = [];
    for (const file of list) {
      const b64 = await new Promise<string>((resolve) => {
        const reader = new FileReader();
        reader.onload = () => {
          const im = new Image();
          im.onload = () => {
            const c = document.createElement("canvas");
            c.width = 560;
            c.height = 560;
            c.getContext("2d")?.drawImage(im, 0, 0, 560, 560);
            resolve(c.toDataURL("image/jpeg", 0.85));
          };
          im.onerror = () => resolve(String(reader.result || ""));
          im.src = String(reader.result || "");
        };
        reader.readAsDataURL(file);
      });
      out.push({ name: file.name, b64 });
    }
    return out;
  }

  private async handleRefsUpload(files: FileList | null): Promise<void> {
    const remaining = Math.max(0, 4 - this.customRefs.length);
    if (remaining === 0) return;
    const loaded = await this.readFilesAsBase64(files, remaining);
    if (loaded.length > 0) {
      this.customRefs = [...this.customRefs, ...loaded.map((x) => x.b64)].slice(0, 4);
      this.render();
    }
  }

  private async handleTestUpload(files: FileList | null): Promise<void> {
    const loaded = await this.readFilesAsBase64(files);
    if (loaded.length === 0) return;
    for (const f of loaded) {
      this.queue.push({
        jobId: `up_${f.name}_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        kind: "upload",
        name: f.name,
        imgSrc: f.b64,
        base64: f.b64,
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
      await this.sleep(Math.round(this.speedMs * 0.8));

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
    const refKey = this.activeBoard === "custom" ? "visa_pcb4" : this.activeBoard;
    const idx = this.boards[refKey]!;
    const tau = idx.taus[this.alpha];

    if (job.kind === "sim" && job.simItem) {
      const item = job.simItem;
      const verdict = item.verdicts[this.alpha];
      const mapData = await this.fetchJson<SimMapData>(`./sim/${refKey}/${item.map_json}`);
      return {
        jobId: job.jobId,
        name: job.name,
        imgSrc: job.imgSrc,
        verdict,
        fused: item.scores.fused,
        tau,
        calibrated: true,
        label: item.label,
        defectType: item.defect_type,
        mapData,
        timingsMs: item.timings_ms,
        recommendation: this.getRecForSim(item, verdict, tau, mapData),
      };
    }

    if (this.activeBoard === "custom" && this.customRefs.length === 0) {
      return {
        jobId: job.jobId,
        name: job.name,
        imgSrc: job.imgSrc,
        verdict: "REVIEW",
        fused: 0,
        tau: 2.0,
        calibrated: false,
        label: null,
        defectType: "uploaded",
        mapData: null,
        timingsMs: { preprocess: 0, dino: 0, knn: 0, clip: 0, decision: 0 },
        recommendation: {
          summary: "Please upload 1 to 4 normal reference photos of your board first.",
          issue_candidates: ["other/unclear"],
          check_steps: ["Click 'Upload 1–4 Normal Photos' above, then re-upload your test image."],
          urgency: "medium",
          disclaimer: "AI suggestion, verify visually.",
        },
      };
    }

    const envApi = (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_URL;
    const apiBase = envApi ?? ((window.location.port === "5173" || window.location.port === "4173") ? "http://127.0.0.1:8000" : "");

    try {
      const res = await fetch(`${apiBase}/infer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: job.name,
          image_base64: job.base64,
          board: this.activeBoard,
          alpha: this.alpha,
          refs_base64: this.activeBoard === "custom" ? this.customRefs : [],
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
        calibrated: Boolean(data.calibrated),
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
        calibrated: false,
        label: null,
        defectType: "uploaded",
        mapData: null,
        timingsMs: { preprocess: 0, dino: 0, knn: 0, clip: 0, decision: 0 },
        recommendation: {
          summary: "Inspection server unreachable or dataset unavailable; for cloud demos use 'My Own Board (1–4 Normals)'.",
          issue_candidates: ["other/unclear"],
          check_steps: ["Start local server or switch Board Type to 'My Own Board (1–4 Normals)' and upload 1–4 normal photos."],
          urgency: "medium",
          disclaimer: "AI suggestion, verify visually.",
        },
      };
    }
  }

  private getRecForSim(item: SimItem, verdict: string, tau: number, mapData: SimMapData | null): Recommendation | null {
    if (verdict === "PASS") return null;
    const cached = this.precomputedRecs[item.id];
    if (cached) return cached;
    const top = mapData?.topk_cells?.[0];
    const loc = top ? `patch (${top.row}, ${top.col})` : "highlighted region";
    return {
      summary: `Board flagged as ${friendlyVerdict(verdict)} near ${loc}.`,
      issue_candidates: verdict === "REVIEW" ? ["missing/shifted component", "other/unclear"] : ["missing/shifted component", "damage/scratch"],
      check_steps: [`Visually inspect the highlighted ${loc} against a normal board.`],
      urgency: verdict === "REVIEW" ? "medium" : "high",
      disclaimer: "AI suggestion, verify visually.",
    };
  }

  private render(): void {
    if (!this.root) return;
    const refKey = this.activeBoard === "custom" ? "visa_pcb4" : this.activeBoard;
    const idx = this.boards[refKey];
    if (!idx) {
      this.root.innerHTML = `<div class="card"><h3>Line Simulator</h3><p>Run <code>python -m v3.export.trace --sim</code> first.</p></div>`;
      return;
    }

    const passCount = this.results.filter((r) => r.verdict === "PASS").length;
    const reviewCount = this.results.filter((r) => r.verdict === "REVIEW").length;
    const reworkCount = this.results.filter((r) => r.verdict === "REWORK" || r.verdict === "REJECT").length;

    const beltActive = this.stage === "entering" || this.stage === "routing";
    const boardLeftPct =
      this.stage === "entering" ? 14 :
      this.stage === "scanning" ? 37 :
      this.stage === "analyzing" ? 61 :
      this.stage === "routing" ? 86 : 6;
    const routeClass =
      this.stage === "routing" && this.activeResult
        ? this.activeResult.verdict === "PASS" ? "route-pass" : this.activeResult.verdict === "REVIEW" ? "route-review" : "route-rework"
        : "";
    const curVerdict = this.activeResult?.verdict ?? "IDLE";
    const detail = this.selectedResult;

    this.root.innerHTML = `
      <section class="card sim-controls">
        <div class="controls-row">
          <label class="slider-group">Board Type
            <select id="sim-board">
              ${this.boards.visa_pcb4 ? `<option value="visa_pcb4" ${this.activeBoard === "visa_pcb4" ? "selected" : ""}>Sample PCB-A (PCB4)</option>` : ""}
              ${this.boards.visa_pcb1 ? `<option value="visa_pcb1" ${this.activeBoard === "visa_pcb1" ? "selected" : ""}>Sample PCB-B (PCB1)</option>` : ""}
              <option value="custom" ${this.activeBoard === "custom" ? "selected" : ""}>My Own Board (1–4 Normals)</option>
            </select>
          </label>
          ${this.activeBoard === "custom" ? `
            <label id="sim-refs-drop" class="upload-btn btn" title="Click or drag & drop 1–4 normal photos (adds to list)">
              1. + Normal Photos (${this.customRefs.length}/4)
              <input id="sim-refs" type="file" accept="image/*" multiple style="display:none">
            </label>
          ` : `
            <button id="q-one">+1 Sample Board</button>
            <button id="q-batch">Run 6-Board Demo</button>
          `}
          <label id="sim-test-drop" class="upload-btn btn" title="Click or drag & drop test images onto the conveyor">
            ${this.activeBoard === "custom" ? "2. + Test Image(s)" : "+ Upload / Drop Images"}
            <input id="sim-upload" type="file" accept="image/*" multiple style="display:none">
          </label>
          <button id="q-start" class="active">${this.running ? "Pause" : `Start (${this.queue.length})`}</button>
          <button id="q-clear">Clear</button>
        </div>

        ${this.activeBoard === "custom" ? `
          <div id="sim-refs-strip" class="queue-strip" style="border: 1px dashed rgba(100,116,139,0.5); padding: 6px 10px; border-radius: 8px;">
            <span class="gallery-meta">Normal Refs (${this.customRefs.length}/4 — drop or click + Normal Photos):</span>
            ${this.customRefs.map((r) => `<img class="q-thumb" src="${r}" />`).join("")}
            ${this.customRefs.length > 0 ? `<button id="q-clear-refs" style="margin-left:auto;padding:2px 8px;font-size:12px;">Clear Refs</button>` : ""}
          </div>
        ` : ""}
      </section>

      <section id="sim-conveyor-drop" class="cake-machine card" title="Drag & drop test images anywhere here to scan">
        <div class="machine-header">
          <span><strong>Inspection Conveyor</strong> · ${this.queue.length} in queue</span>
          <div class="tower-light">
            <span class="tl tl-pass ${curVerdict === "PASS" ? "lit" : ""}">OK</span>
            <span class="tl tl-review ${curVerdict === "REVIEW" ? "lit" : ""}">REVIEW</span>
            <span class="tl tl-rework ${curVerdict === "REWORK" || curVerdict === "REJECT" ? "lit" : ""}">DEFECT</span>
          </div>
        </div>

        <div class="belt-stage">
          <div class="station-hood hood-cam ${this.stage === "scanning" ? "active" : ""}">
            <div class="hood-label">1. Camera Scan</div>
            <div class="hood-led ${this.stage === "scanning" ? "on" : ""}"></div>
          </div>
          <div class="station-hood hood-ai ${this.stage === "analyzing" ? "active" : ""}">
            <div class="hood-label">2. AI Check</div>
            <div class="hood-score">${this.activeResult ? friendlyVerdict(this.activeResult.verdict) : "Ready"}</div>
          </div>

          <div class="conveyor-belt ${beltActive ? "rolling" : ""}">
            <div class="belt-treads"></div>
          </div>

          ${this.activeJob ? `
            <div class="moving-pcb ${routeClass}" style="left:${boardLeftPct}%">
              <img src="${this.activeJob.imgSrc}" alt="${this.activeJob.name}" />
              ${this.stage === "scanning" ? `<div class="laser-beam"></div>` : ""}
              ${(this.stage === "analyzing" || this.stage === "routing") && this.activeResult?.mapData ? `<canvas id="belt-heat" width="112" height="112"></canvas>` : ""}
              <span class="pcb-tag">${this.activeResult ? friendlyVerdict(this.activeResult.verdict) : this.stage.toUpperCase()}</span>
            </div>
          ` : ""}

          <div class="output-bins">
            <div class="bin bin-pass ${routeClass === "route-pass" ? "glow" : ""}"><strong>OK</strong><span>${passCount}</span></div>
            <div class="bin bin-review ${routeClass === "route-review" ? "glow" : ""}"><strong>Review</strong><span>${reviewCount}</span></div>
            <div class="bin bin-rework ${routeClass === "route-rework" ? "glow" : ""}"><strong>Defect</strong><span>${reworkCount}</span></div>
          </div>
        </div>

        ${this.queue.length > 0 ? `
          <div class="queue-strip">
            <span class="gallery-meta">Waiting in Queue:</span>
            ${this.queue.slice(0, 10).map((q) => `<img class="q-thumb" src="${q.imgSrc}" title="${q.name}" />`).join("")}
            ${this.queue.length > 10 ? `<span class="gallery-meta">+${this.queue.length - 10} more</span>` : ""}
          </div>
        ` : ""}
      </section>

      <section class="inspector-grid">
        <div class="card">
          <h3>Scanned Batch (${this.results.length}) · OK ${passCount} · Review ${reviewCount} · Defect ${reworkCount}</h3>
          ${this.results.length === 0 ? `<p class="gallery-meta">Upload 1 or more images, or click <strong>Run 6-Board Demo</strong> above.</p>` : `
            <div class="batch-list">
              ${this.results.map((r) => `
                <button class="batch-row ${detail?.jobId === r.jobId ? "active" : ""}" data-rid="${r.jobId}">
                  <img src="${r.imgSrc}" alt="${r.name}" />
                  <div class="batch-row-info">
                    <strong>${r.name}</strong>
                    <span class="gallery-meta">${friendlyVerdict(r.verdict)}${!r.calibrated ? " · Custom reference" : ""}</span>
                  </div>
                  <span class="pill pill-${r.verdict}">${friendlyVerdict(r.verdict)}</span>
                </button>
              `).join("")}
            </div>
          `}
        </div>

        <div class="detail-panel">
          ${detail ? `
            <div class="card">
              <h3>Result: ${detail.name}</h3>
              <div style="display:flex;gap:14px;align-items:flex-start;flex-wrap:wrap">
                <canvas id="detail-heat" width="224" height="224" style="border-radius:8px;border:1px solid var(--border)"></canvas>
                <div style="flex:1;min-width:190px">
                  <div class="verdict-stamp pill-${detail.verdict}">${friendlyVerdict(detail.verdict)}</div>
                  <p class="gallery-meta" style="margin-top:8px">Highlighted boxes show the top suspect regions on the board.</p>
                </div>
              </div>
            </div>
            <div class="card">
              <h3>Recommendation</h3>
              ${detail.recommendation ? `
                <p style="margin:4px 0 8px">${detail.recommendation.summary}</p>
                <p class="gallery-meta"><strong>Likely cause:</strong> ${detail.recommendation.issue_candidates.join(", ")}</p>
                <ul style="margin:6px 0 8px 18px;font-size:0.84rem">${detail.recommendation.check_steps.map((s) => `<li>${s}</li>`).join("")}</ul>
                <div class="gallery-meta"><em>${detail.recommendation.disclaimer}</em></div>
              ` : `<p class="gallery-meta">Board looks normal — no action needed.</p>`}
            </div>
          ` : `<div class="card"><h3>Inspection Output &amp; Recommendation</h3><p class="gallery-meta">Scan a board or select one from the list to see where the model looked and what to check.</p></div>`}
        </div>
      </section>
    `;

    this.bindEvents();
    this.drawCanvases();
  }

  private bindEvents(): void {
    if (!this.root) return;
    this.root.querySelector<HTMLSelectElement>("#sim-board")?.addEventListener("change", (e) => {
      this.activeBoard = (e.target as HTMLSelectElement).value as BoardChoice;
      this.resetEngine();
      this.render();
    });
    this.root.querySelector<HTMLInputElement>("#sim-refs")?.addEventListener("change", (e) => {
      const inp = e.target as HTMLInputElement;
      void this.handleRefsUpload(inp.files).then(() => { inp.value = ""; });
    });
    this.root.querySelector<HTMLInputElement>("#sim-upload")?.addEventListener("change", (e) => {
      const inp = e.target as HTMLInputElement;
      void this.handleTestUpload(inp.files).then(() => { inp.value = ""; });
    });
    this.root.querySelector("#q-clear-refs")?.addEventListener("click", () => {
      this.customRefs = [];
      this.render();
    });
    const wireDrop = (el: Element | null, handler: (files: FileList | null) => Promise<void>) => {
      if (!el) return;
      el.addEventListener("dragover", (e) => {
        e.preventDefault();
        (el as HTMLElement).style.outline = "2px dashed #38bdf8";
      });
      el.addEventListener("dragleave", () => {
        (el as HTMLElement).style.outline = "";
      });
      el.addEventListener("drop", (e) => {
        e.preventDefault();
        (el as HTMLElement).style.outline = "";
        const dt = (e as DragEvent).dataTransfer;
        if (dt?.files && dt.files.length > 0) void handler(dt.files);
      });
    };
    wireDrop(this.root.querySelector("#sim-refs-drop"), (f) => this.handleRefsUpload(f));
    wireDrop(this.root.querySelector("#sim-refs-strip"), (f) => this.handleRefsUpload(f));
    wireDrop(this.root.querySelector("#sim-test-drop"), (f) => this.handleTestUpload(f));
    wireDrop(this.root.querySelector("#sim-conveyor-drop"), (f) => this.handleTestUpload(f));
    this.root.querySelector("#q-one")?.addEventListener("click", () => this.queueVisaBoards(1));
    this.root.querySelector("#q-batch")?.addEventListener("click", () => this.queueVisaBoards(6));
    this.root.querySelector("#q-start")?.addEventListener("click", () => {
      if (this.running) { this.stop(); this.render(); } else { void this.runQueue(); }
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
