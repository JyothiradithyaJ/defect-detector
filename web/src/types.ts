export type Verdict = "PASS" | "REVIEW" | "REWORK" | "REJECT";

export interface TopKCell {
  cell: number;
  row: number;
  col: number;
  score: number;
}

export interface TraceBundle {
  id: string;
  dataset: string;
  tag: string;
  selection_reason: string;
  label: number;
  defect_type: string;
  seed: number;
  config_hash: string;
  layers: number[];
  topk_frac: number;
  agg_radius: number;
  k: number;
  orig_size: [number, number];
  patch_grid: number;
  image: string;
  pca: { l20: string; l24: string };
  refs: string[];
  nn: {
    l20: [number, number, number][];
    l24: [number, number, number][];
  };
  maps: {
    l20: number[];
    l24: number[];
    fused: number[];
  };
  topk_cells: TopKCell[];
  scores: {
    dino_raw: number;
    dino_z: number;
    clip_raw: number;
    clip_z: number;
    fused: number;
    fused_l24_only: number;
  };
  prompts: {
    category_used: string;
    normal: string[];
    anomalous: string[];
  };
  decision: {
    tau: number;
    alpha: number;
    review_margin: number;
    margin: number;
    verdict: Verdict;
    calib_scores: number[];
  };
}

export interface TraceIndexEntry {
  id: string;
  dataset: string;
  tag: string;
  verdict: Verdict;
  label: number;
  fused: number;
  tau: number;
  reason: string;
}

export interface TraceIndex {
  git_commit: string;
  dump_files: string[];
  traces: TraceIndexEntry[];
}

export interface DeltaCI {
  delta: number;
  ci_low: number;
  ci_high: number;
}

export interface ResultsFinal {
  integrity: { passed: boolean; files_read: unknown[] };
  visa: {
    boards: Record<
      string,
      {
        mean_a: Record<string, number>;
        mean_b: Record<string, number>;
        dino_delta: DeltaCI;
        fused_delta: DeltaCI;
      }
    >;
    m1_pass: boolean;
    m1_hits: number;
  };
  mvtec_dev: { m2_pass: boolean };
  rotation: { r1_pass: boolean };
  external: {
    loco_sc: { subsets: Record<string, Record<string, Record<string, number>>> };
    autovi_ew: {
      overall: Record<string, number>;
      defect_types: Record<string, { count: number; dino: number; fused: number }>;
    };
  };
  decision: {
    per_board: Record<
      string,
      {
        rows: Array<{
          alpha: number;
          calibration_status: string;
          conformal: { threshold: number; frr: number; recall: number; error: number };
        }>;
      }
    >;
    pooled: {
      conformal: Array<{
        alpha: number;
        calibration_status: string;
        conformal: { threshold: number; frr: number; recall: number; error: number };
      }>;
      review_band: Array<{
        abstention_frac: number;
        margin_error: number;
        random_error_mean: number;
        error_reduction_vs_random: number;
        ci_low: number;
        ci_high: number;
      }>;
      h3: { margin_auroc: number; disagreement_auroc: number };
    };
  };
  contribution: {
    visa_fused_minus_dino: Record<string, { "24": DeltaCI; "20_24": DeltaCI }>;
    screw_fused_minus_clip: Record<string, DeltaCI>;
  };
  criteria: { M1: string; M2: string; R1: string; multi_layer_scope: string; ref_rot_90_enabled: boolean };
}
