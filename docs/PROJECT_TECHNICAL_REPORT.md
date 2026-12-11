# Technical Project Report: Few-Shot Industrial Defect Detection & Conformal Uncertainty Calibration

This document provides a line-verified technical specification of the `defect-detector` system (`v3/core/`, `v3/eval/`, `v3/station/`, `v3/ext/`, `v3/export/`, `server/`, and `web/`). Every symbol, hyperparameter, formula, and metric is cited directly from the repository.

---

## 1. System Overview & Execution Paths

The system performs **few-shot ($k=4$ normal references) zero-shot industrial anomaly detection and uncertainty-calibrated triage** (`PASS`, `REVIEW`, `REWORK`, `REJECT`, `RECAPTURE`), combining:
1. **Structural DINOv2 Patch kNN Branch** (`dinov2_vitl14_reg`, layers `{20, 24}`, `560×560` input $\to 40\times 40$ patch grid).
2. **Semantic OpenCLIP Prompt Branch** (`ViT-L-14-336`, `336×336` input $\to 24\times 24$ patch grid, `Phase2Scorer`).
3. **Robust Branch Fusion & Conformal Calibration** (`BranchFuser` median/MAD z-normalization with `w_d=0.7, w_c=0.3`, split-conformal $\tau$, and margin-based `REVIEW` routing).
4. **Interactive Serving & Conveyor Simulator** (FastAPI `server/app.py` with Gemini structured recommendations + `server/checklist.yaml` fallback, and Vite/TypeScript `web/` conveyor-belt UI).
5. **Pre-Registered Title-Extension Suite (`U1–U4`)** (`v3/ext/`, `docs/EXT_PREREG.md`, `RESULTS_EXT.md`) evaluating adaptive weighting, matched conformal uncertainty calibration, region-level CLIP prompting, and open-vocabulary defect naming.

---

## 2. Core Inference Pipeline (`v3/core/`)

### 2.1 DINOv2 Structural Branch (`v3/core/dino_multilayer.py`, `v3/core/bank.py`)
- **Backbone:** `dinov2_vitl14_reg` (ViT-L/14 with 4 registers; `timm_name: vit_large_patch14_reg4_dinov2.lvd142m`, `embed_dim=1024`; `v3/config/default.yaml:46-50`, `v3/config/frozen_settings.json:13`). Loaded locally from `D:/ml_cache/torch/facebookresearch_dinov2_main` when present (`v3/core/dino_multilayer.py:120-127`).
- **Preprocessing & Precision:** PIL `"RGB"` resized to `(560, 560)` via `Image.Resampling.BICUBIC`, scaled by `1/255.0`, normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]` (`v3/core/dino_multilayer.py:16, 174-176`). Runs in `fp16` on CUDA (`fp32` fallback on CPU) and caches `.npz` as `np.float16` (`L133-136, 178-179, 224`).
- **Layer Extraction:** 1-indexed layers `{20, 24}` map to 0-indexed blocks `[19, 23]` via `model.get_intermediate_layers(..., reshape=False, return_class_token=True, norm=True)` (`L181-190`). Patch and CLS tokens are L2-normalized in `float32` (`L195-196`), yielding a $40\times 40 \times 1024$ patch tensor per layer (`560 // 14 = 40`).
- **Reference Bank (`k=4`):**
  - Evaluation uses `k=4` normal references (`load_dataset` or `sample_references_and_calibration` with `ref_seed=seed`, `cal_seed=seed+42`; `v3/eval/ml_dump.py:57-65`).
  - `fit_features` builds the patch memory bank without photometric jitter (`v3/core/dino_multilayer.py:254`). Free-pose rotation (`generate_rotated_views`, `L22-60`, `v3/config/pose_classes.yaml`) is disabled (`rot=off`) in the frozen recipe per R1 (`RESULTS_FINAL.md:88`).

### 2.2 kNN Scoring & Layer Normalization (`v3/core/defect/knn.py`, `aggregate.py`)
- **Patch Distance:** `GlobalKNNScorer` (`v3/core/defect/knn.py:23-101`) computes $k=1$ nearest-neighbor cosine distance $1 - \max_j \langle q, b_j \rangle$ between L2-normalized query patches and the bank (CUDA `fp16` when bank size $M \ge 1000$, else chunked CPU `chunk_size=4096`).
- **Spatial Smoothing & Top-k Pooling (`v3/core/defect/aggregate.py:11-46`):**
  - `aggregate_patch_map`: $3\times 3$ uniform mean filter (`agg_radius=1`, `np.pad(..., mode="edge")`).
  - `topk_image_score`: mean of top $\lceil 1600 \times \text{topk\_frac} \rceil$ smoothed patches. Evaluation (`ml_dump.py:45, 251`, `MultiLayerKNNScorer:240`) uses `topk_frac=0.003` (5 patches on $40\times 40$); `default.yaml:51` and `StationRunner:111` default to `0.001` unless overridden.
- **Per-Layer Normalization & Averaging (`v3/core/dino_multilayer.py:256-290`):**
  - For each layer $l \in \{20, 24\}$, calibration normals yield `med_l = np.median(arr)` and `mad_l = max(np.median(|arr - med_l|), 1e-6)`.
  - Scalar layer scores are z-normalized `(s_l - med_l) / mad_l` and averaged across layers; raw smoothed patch maps are averaged and bilinearly upsampled.

### 2.3 OpenCLIP Semantic Branch (`v3/core/features.py`, `vocabulary.py`, `phase2_engine.py`)
- **Model & Weights:** `ViT-L-14-336` (`pretrained="openai"`, `input_size=336`, `embedding_dim=768`, `patch_grid=24`; `v3/core/features.py:50-57`). `resolve_local_checkpoint` (`L61-81`) enforces offline loading (`HF_HUB_OFFLINE=1`) from local `open_clip_model.safetensors` / `.bin` (`>100 MB`). `build_verified_clip_scorer` (`v3/eval/ml_clip_gate.py:58-103`) asserts local file weights exist and aborts if `open_clip` logs `"No pretrained weights loaded"`.
- **Scoring (`Phase2Scorer.score_sample`, `v3/eval/phase2_engine.py:87-202`):**
  - Encodes `DomainPromptBank` (`v3/core/vocabulary.py:219-291`) combining `NORMAL_TEMPLATES` (10), `DEFECT_TEMPLATES` (8), `GENERAL_DEFECT_TERMS` (11), and `PRODUCT_SPECIFIC_VOCABULARY` (15 categories), mean-pooled and L2-normalized.
  - Uses `original` + `FLIP_LEFT_RIGHT` views in `fp16` on CUDA.
  - Global logit: `s_global = dot(g_orig, def_emb) - dot(g_orig, norm_emb)`.
  - Patch logit (`polarity_mode="intermediate_inverted"`): uses intermediate layer-3 patch tokens (without `ln_post`), averages `0.5 * (map_orig + fliplr(map_flip))`, negates polarity (`avg_map = -avg_map`), and takes top-10% mean (`s_local`).
  - Final CLIP logit: `0.95 * s_global + 0.05 * s_local`.

### 2.4 Fusion, Conformal Calibration & Decision Rules
- **Fusion (`BranchFuser`, `v3/core/fusion.py:12-82`):** Fits `RobustNormalizer` (`med = median`, `mad = max(1.4826 * median(|x - med|), 1e-3)`) on calibration normals (`v3/core/qc.py:16-23`), then fuses `w_d * z_dino + w_c * z_clip` with frozen weights `w_d=0.7, w_c=0.3` (`v3/config/frozen_settings.json:17-20`).
- **Split-Conformal Threshold (`v3/core/conformal.py:27-75`):** Given $n$ calibration normal scores and target FRR $\alpha$, $k = \lceil (n+1)(1-\alpha) \rceil$, requiring $k \le n$ (`n >= 19` for $\alpha=0.05$, else `fit_conformal_tau` falls back to $\alpha=0.10$; `v3/station/run.py:85-88`). Threshold $\tau$ is the $k$-th smallest calibration score (`sorted_scores[k - 1]`).
- **`REVIEW` Margin Rule & Verdicts (`v3/core/decide_review.py:13-68`, `v3/station/run.py:159-178`):**
  - `margin = fused_score - tau`, `uncertainty = 1.0 / (1.0 + abs(margin))`, and `review_u = 1.0 / (1.0 + max(abs(tau) * 0.10, 0.10))`.
  - Verdict hierarchy (`v3/core/decide.py:104-142`): `"RECAPTURE"` (QC fail) $\to$ `"REJECT"` (hard mismatch) $\to$ `"REWORK"` (soft mismatch or `score > tau`) $\to$ `"REVIEW"` (when score-rule `PASS`/`REWORK` has `uncertainty > review_u`) $\to$ `"PASS"`.

### 2.5 Differences Between `v3/eval` and `v3/station`
1. **CLIP Branch:** `v3/eval/ml_dump.py` uses `Phase2Scorer` (`w_d=0.7, w_c=0.3`); `StationRunner` (`v3/station/run.py:108, 171, 188`) hardcodes `BranchFuser(w_d=1.0, w_c=0.0)` and `clip_score=0.0`.
2. **QC / Alignment / Stage A:** `TwoStagePipeline` (`v3/core/pipeline.py`) runs S0 QC, S1 alignment, and S2 Stage A ROIs; `ml_dump.py` and `StationRunner` bypass them for direct `GlobalKNNScorer`/`MultiLayerKNNScorer` scoring.
3. **Top-k & Rotation:** `ml_dump.py` uses `topk_frac=0.003` and optional `pose_classes.yaml` rotation; `StationRunner` defaults to `topk_frac=0.001` and `symmetry="none"`.
4. **Logistic Calibration & Review Loop:** `StationRunner` uses split-conformal $\tau$, `REVIEW` routing, and `review-apply`/`recalibrate` (`v3/station/run.py:205-241`) with unfitted `LogisticCalibrator` (`T=1.0, bias=0.0`), whereas `v3/eval` reports continuous AUROC/FRR/AURC metrics.

---

## 3. Benchmark Datasets (`v3/eval/proxy_datasets.py`, `RESULTS_FINAL.md`)

All 12 anomaly-detection benchmarks use $k=4$ normal references (`seed in {0, 1, 2}`) and disjoint calibration normals (`cal_seed = seed + 42`):

| Dataset Key | Split / Source | Ref N | Cal N | Test N (Normal / Anom) | Notes |
|---|---|---:|---:|---:|---|
| `visa_pcb1` | `split_csv/1cls.csv` | 4 | 450 | 200 (100 / 100) | VisA PCB1 |
| `visa_pcb2` | `split_csv/1cls.csv` | 4 | 448 | 200 (100 / 100) | VisA PCB2 |
| `visa_pcb3` | `split_csv/1cls.csv` | 4 | 450 | 201 (101 / 100) | VisA PCB3 |
| `visa_pcb4` | `split_csv/1cls.csv` | 4 | 450 | 201 (101 / 100) | VisA PCB4 |
| `loco_sc` | `train/good` + `test` | 4 | 178 | 312 (119 / 193) | 108 logical, 85 structural |
| `autovi_ew` | `train/good` + `test` | 4 | 140 | 547 (225 / 322) | 60 SHA-256 dups excluded |
| `carpet` | `discover_mvtec_samples` | 4 | 14 | 117 (28 / 89) | MVTec AD dev |
| `hazelnut` | `discover_mvtec_samples` | 4 | 14 | 110 (40 / 70) | MVTec AD dev |
| `metal_nut` | `discover_mvtec_samples` | 4 | 14 | 115 (22 / 93) | MVTec AD dev |
| `transistor` | `discover_mvtec_samples` | 4 | 14 | 100 (60 / 40) | MVTec AD dev |
| `wood` | `discover_mvtec_samples` | 4 | 14 | 79 (19 / 60) | MVTec AD dev |
| `screw` | `discover_mvtec_samples` | 4 | 14 | 160 (41 / 119) | MVTec AD held-out |

- **`pcb_defect_v2` (used only in U4):** 230 bare-board defective images, 2,506 GT bounding boxes, 6 defect classes, 0 normal templates (`RESULTS_EXT.md:54`, `v3/eval/proxy_datasets.py:273-295`).

---

## 4. Frozen Baseline Results & Integrity Gate (`RESULTS_FINAL.md`, `results_final.json`)

- **Integrity Gate (`v3/eval/final_report.py:173-191`, `final_report_stats.py:164-269`):** 78 `.npz` dumps read, **0 excluded**, status **PASS**. Every dump's `clip_scores` is verified `< 1e-3` against cache-free `Phase2Scorer` (`ml_clip_gate.py:271-342`), with MVTec dev arrays verified numerically under metadata waiver (`PASS (metadata missing, arrays verified)`).
- **M1 — VisA `{24}` $\to$ `{20, 24}`, `rot=off` (`PASS`):**
  - Rule: $\ge 3/4$ boards with DINO $\Delta \ge +0.02$ (`CI_low > 0`) and all 4 fused $\Delta \ge -0.01$.
  - Observed (`4/4` pass): `pcb1` DINO `0.8147→0.9086` / Fused `0.8310→0.9162` (`+0.0851`), `pcb2` `0.8044→0.8873` / `0.8270→0.8988` (`+0.0718`), `pcb3` `0.8189→0.9266` / `0.8401→0.9327` (`+0.0926`), `pcb4` `0.8317→0.9629` / `0.9079→0.9731` (`+0.0651`).
- **M2 — MVTec Dev Regression `{24}` $\to$ `{20, 24}` (`PASS`):**
  - Rule: all 5 dev sets fused $\Delta \ge -0.005$.
  - Observed Fused AUROC: `carpet` `1.0000→1.0000`, `hazelnut` `0.9952→0.9971`, `metal_nut` `0.9972→0.9995`, `transistor` `0.9935→0.9944`, `wood` `0.9997→1.0000`.
- **R1 — Rotation `off` $\to$ `90` on `{20, 24}` (`FAIL`):**
  - Rule: `screw` fused $\Delta \ge +0.05$ and `hazelnut`/`metal_nut` $\Delta \ge -0.01$.
  - Observed: `screw` DINO-only improved `+0.1078 [+0.0744, +0.1432]`, but CLIP-only (`0.8918`) capped fused gain at `+0.0264 [-0.0031, +0.0563]` (`0.8860→0.9125`). `ref_rot=90` remains disabled.
- **Pooled VisA Decision Layer (`n_normals=1206`, `{20, 24}` Fused):**
  - $\alpha=0.01$: FRR `0.0182`, Recall `0.4108` (`nominal met`).
  - $\alpha=0.02$: FRR `0.0390`, Recall `0.5083` (`nominal met`).
  - $\alpha=0.05$: FRR `0.0804`, Recall `0.6783` (`exceeds nominal` due to VisA `train→test` shift).
  - $\alpha=0.10$: FRR `0.1385`, Recall `0.8125` (`exceeds nominal`).
  - Selective `REVIEW` error reduction: `10%` band reduces error by `+0.0271 [+0.0217, +0.0323]`; `20%` band by `+0.0616 [+0.0535, +0.0696]`. H3 error-prediction AUROC: `margin=0.7941`, `disagreement=0.5259`.

---

## 5. Title-Extension Experiments (`U1–U4`, `v3/ext/`, `RESULTS_EXT.md`)

Pre-registered in `docs/EXT_PREREG.md` without modifying `v1-final`:

| Element | Experiment & Rule | Observed Results | Verdict | Allowed Claim Wording |
|---|---|---|---|---|
| **Adaptive** (`U1`, `u1_adaptive.py`) | Mann-Whitney unlabeled reliability $R_b = P(A > \text{cal}) + 0.5P(A=\text{cal})$, $r_b=\max(0, 2(R_b-0.5))$, $\lambda=0.5$ shrinkage toward `0.3`, 20×3 splits. Pass: mean $\Delta \ge 0$, min $\Delta \ge -0.005$, `autovi_ew`/`loco_sc` CI $>0$. | Primary: `mean=+0.00033`, `min=-0.00721` (`loco_sc`), `autovi_ew=+0.0156 [+0.0141, +0.0170]`. Pre-declared `conformal` exceedance sensitivity: `mean=+0.00260`, `min=-0.00077` (`autovi_ew=+0.0156`, `loco_sc=+0.0023`, `screw=+0.0134`). | **FAIL** | `fixed-weight fusion (0.7/0.3); drop 'adaptive'` |
| **Uncertainty** (`U2`, `u2_calibration.py`) | Matched 50/50 VisA `test` normal calibration (20 repeats), conformal $p$-values $(1+\#\{c \ge x\})/(n+1)$, pooled AURC. Pass: matched FRR within $\pm 0.02$ of $\alpha$ & margin/p-val beats random. | Matched FRR: `0.0341` at $\alpha=0.05$, `0.1028` at $\alpha=0.10$ (vs `train` `0.040–0.120` / `0.079–0.230`). AURC: `margin=0.0641`, `conformal_p=0.0888`, `disagree=0.1653`, `random=0.1553`; `rand-margin=+0.0912 [+0.0710, +0.1109]`. | **PASS** | `uncertainty calibration (matched conformal p-values and margin AURC)` |
| **Semantic Prompt** (`U3`, `u3_region_clip.py`) | Top-3 `5×5` DINO NMS windows (`min_dist=5`), cropped from original image, max-pooled with `Phase2Scorer` (batched `batch_size=32` fp16). Pass: region beats full CLIP on $\ge 8/12$ sets & no fused loss $> 0.005$. | Region CLIP wins `5/12` (`visa_pcb1 +0.0972`, `visa_pcb3 +0.0610`, `loco_sc +0.0920`, `autovi_ew +0.0843`, `hazelnut +0.0803`). `mean_clip_delta=-0.0345`, `mean_fused_delta=+0.0011`, `min_fused_delta=-0.0526` (`screw`). | **FAIL** | `auxiliary CLIP prompt branch (descriptive only)` |
| **Open-Vocabulary** (`U4`, `u4_open_vocab.py`, `ext_open_vocab.yaml`) | `pcb_defect_v2` GT-box crops (`0.25` context) across 6 classes + synonym shift; descriptive detect-then-name on 8 ref sets. Pass: `pcb_defect_v2` lower Wilson CI $\ge 0.2667$. | `pcb_defect_v2`: `top1=0.1947`, Wilson 95% CI `[0.1797, 0.2107]` (chance `0.1667`, majority `0.3312`; synonym shift `0.1053`, drop `+0.0894`). Descriptive detect-then-name: `wood=0.5167`, `autovi_ew=0.5062`, `hazelnut=0.5000`, `transistor=0.3250`. | **FAIL** | `closed anomaly triage; drop 'open-vocabulary'` |

---

## 6. Protocol Amendments (`A1–A10`)
- **`A1–A2` (`v3/docs/PROTOCOL_PROXY_V1.md:43-52`):** Top-k / scorer / normaliser sweep (`0.003 | knn_global | calib`, `review_band_q=0.10` frozen).
- **`S0-A1, S0-A3` (`PROTOCOL_STRONG_V1.md:52-58`):** Selected `{20, 24}` over `{16, 20, 24}` (`~2×` cheaper, `bottle` held-out).
- **`S0-A4` (`PROTOCOL_STRONG_V1.md:60-65`):** Quarantined round-1 `No pretrained weights loaded` artifacts (`proxy_invalid`, `proxy_ml_badclip`) and enforced round-2 CLIP/MVTec gates.
- **`S0-A5` (`PROTOCOL_STRONG_V1.md:67-69`):** Documented VisA `train→test` exchangeability shift and production `review-apply` + `recalibrate` remedy.
- **`A6` (`RESULTS_FINAL.md:7`, `final_report.py:283`):** Resolved non-square CLIP mismatch (`ml_dump` category string bug vs `to_step5_samples`), confirming `ViT-L-14-336` safetensors `fbc415c3d0d7b79f` and `autovi_ew=0.4515`.
- **`A7–A10` (`PROTOCOL_STRONG_V1.md:71-88`):** Recorded pre-registered `U1–U4` outcomes and allowed claim wording.

---

## 7. Production Serving, Exporter & Web Simulator (`server/`, `v3/export/`, `web/`)

### 7.1 FastAPI Service (`server/app.py`, `server/checklist.yaml`, `.env.example`)
- **Security & Limits:** Binds `127.0.0.1:8000` (`L473-475`), CORS restricted to `localhost:5173` / `127.0.0.1:5173` (`L250-255`), `MAX_BODY_BYTES = 25_000_000` (`25 MB`, `L31, 258-263`), reads `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_ALLOW_PRIVATE` from `.env` (`L20-24`).
- **Privacy Guard:** Gemini calls are blocked with HTTP `403` (in `/recommend`, `L223-226`) or bypassed to rule-based fallback (in `/infer`, `L445-458`) unless `dataset.startswith("visa_")` or `GEMINI_ALLOW_PRIVATE=1`.
- **Endpoints:**
  - `GET /health` (`L271-273`): returns `gemini_configured` status.
  - `POST /recommend` (`L338-341`): resolves trace metadata (`TRACE_ID_RE`), caches Gemini/fallback JSON in `server/cache/{trace_id}.json`.
  - `POST /infer` (`L344-470`): runs live DINO `{20, 24}` + CLIP `Phase2Scorer` on `visa_pcb1`/`visa_pcb4` (with `k=4` refs and `web/public/sim/{board}/index.json` conformal `taus`), or DINO-only LOO/default normalization (`tau=2.0`, `w_d=1.0`) for `"custom"` boards with `1–4` uploaded reference images. Calls Gemini (`temperature=0.2`, JSON schema constrained to `server/checklist.yaml` candidates) or falls back to `rules_fallback_recommendation` (`L79-122`).

### 7.2 Trace & Simulator Exporter (`v3/export/trace.py`)
- **`export_traces`:** Exports 6 gallery cases (`web/public/traces/`) with `560×560` inputs, `224×224` refs, 3-component PCA maps (`pca_l20.png`, `pca_l24.png`), and `1e-4` parity assertion against `proxy_ml` dumps (`L211-218`).
- **`export_sim_boards` (`--sim`):** Exports VisA boards (`visa_pcb1`, `visa_pcb4`) to `web/public/sim/` (`560×560` JPEG + `40×40` `map_fused` + `topk_cells` JSON) using an ephemeral `TemporaryDirectory` cache (`L333-337`), enforcing `< 40.0 MB` total bundle size (`L479-480`) and `0.02` parity against `results_final.json` / dumps (`L383-384, 421-422`).

### 7.3 Conveyor-Belt Web UI (`web/src/`)
- **Stack:** Vanilla TypeScript + Vite (`vite ^6.0.3`, `typescript ^5.7.2`, `playwright-core ^1.49.0`).
- **Deterministic Simulation (`web/src/sim/prng.ts`, `engine.ts`):** `mulberry32(seed)` + Fisher-Yates shuffle draws from `normals` and `defects` without replacement at configured prevalence (`0.25` default), tracking live KPIs (pass/review/rework, missed defects, false alarms, throughput).
- **Interactive Queue & Visualization (`web/src/components/LineSimulator.ts`, `colormap.ts`):** Supports single or multi-image upload (`560×560` JPEG `quality=0.85` $\to$ `POST /infer`) and pre-exported VisA batches across animated belt stages (`entering` $\to$ `scanning` $\to$ `analyzing` $\to$ `routing`), compositing `turboColor` $40\times 40$ heatmaps and top-$k$ bounding boxes onto `#belt-heat` (`112×112`) and `#detail-heat` (`224×224`).

### 7.4 CPU / GPU Compatibility
- `server/app.py`, `MultiLayerDINOExtractor`, and `CLIPFeatureExtractor` automatically select `"cuda" if torch.cuda.is_available() else "cpu"` and skip `.half()` (`fp16`) on CPU, running in `fp32` without code changes (trading `<1s` GPU latency for several seconds per image on CPU with ~4–6 GB RAM).
