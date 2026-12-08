import { mulberry32, shuffleWithRng } from "./prng";

export type AlphaKey = "0.02" | "0.05" | "0.10";

export interface SimItem {
  id: string;
  idx: number;
  image: string;
  map_json: string;
  label: number;
  defect_type: string;
  scores: { dino_z: number; clip_z: number; fused: number };
  verdicts: Record<AlphaKey, string>;
  margins: Record<AlphaKey, number>;
  timings_ms: { preprocess: number; dino: number; knn: number; clip: number; decision: number };
}

export interface SimBoardIndex {
  board: string;
  auroc_fused: number;
  patch_grid: number;
  taus: Record<AlphaKey, number>;
  n: number;
  items: SimItem[];
}

export interface SimDraw {
  stepIndex: number;
  item: SimItem;
  repeat: boolean;
  verdict: string;
}

export interface SimKPIs {
  total: number;
  pass: number;
  review: number;
  rework: number;
  missedDefects: number;
  falseAlarms: number;
  avgModelMs: number;
  boardsPerHour: number;
}

/** Deterministic without-replacement sampler with reshuffle-on-exhaustion. */
export class DeterministicLineEngine {
  private rng: () => number;
  private normals: SimItem[];
  private defects: SimItem[];
  private normPool: SimItem[] = [];
  private defPool: SimItem[] = [];
  private normCycle = 0;
  private defCycle = 0;
  public readonly history: SimDraw[] = [];

  constructor(
    public readonly boardIndex: SimBoardIndex,
    public readonly alpha: AlphaKey,
    public readonly prevalence: number,
    public readonly seed: number,
    public readonly lineSpeedBpm: number = 24
  ) {
    this.rng = mulberry32(seed);
    this.normals = boardIndex.items.filter((x) => x.label === 0);
    this.defects = boardIndex.items.filter((x) => x.label === 1);
    this.refillNormals();
    this.refillDefects();
  }

  private refillNormals(): void {
    this.normPool = shuffleWithRng(this.normals, this.rng);
    this.normCycle++;
  }

  private refillDefects(): void {
    this.defPool = shuffleWithRng(this.defects, this.rng);
    this.defCycle++;
  }

  next(): SimDraw {
    const isDefect = this.rng() < this.prevalence && this.defects.length > 0;
    let item: SimItem;
    let repeat: boolean;
    if (isDefect) {
      if (this.defPool.length === 0) this.refillDefects();
      item = this.defPool.pop()!;
      repeat = this.defCycle > 1;
    } else {
      if (this.normPool.length === 0) this.refillNormals();
      item = this.normPool.pop()!;
      repeat = this.normCycle > 1;
    }
    const verdict = item.verdicts[this.alpha];
    const draw: SimDraw = { stepIndex: this.history.length + 1, item, repeat, verdict };
    this.history.push(draw);
    return draw;
  }

  getKPIs(): SimKPIs {
    const total = this.history.length;
    let pass = 0;
    let review = 0;
    let rework = 0;
    let missedDefects = 0;
    let falseAlarms = 0;
    let sumMs = 0;

    for (const d of this.history) {
      if (d.verdict === "PASS") pass++;
      else if (d.verdict === "REVIEW") review++;
      else rework++;

      if (d.item.label === 1 && d.verdict === "PASS") missedDefects++;
      if (d.item.label === 0 && d.verdict !== "PASS") falseAlarms++;

      const t = d.item.timings_ms;
      sumMs += t.preprocess + t.dino + t.knn + t.clip + t.decision;
    }

    return {
      total,
      pass,
      review,
      rework,
      missedDefects,
      falseAlarms,
      avgModelMs: total ? sumMs / total : 0,
      boardsPerHour: this.lineSpeedBpm * 60,
    };
  }
}
