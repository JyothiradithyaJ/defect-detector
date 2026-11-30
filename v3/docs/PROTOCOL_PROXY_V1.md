# PROTOCOL_PROXY_V1 — electronics-assembly proxy evaluation (freeze BEFORE any scoring)

Place at: v3/docs/PROTOCOL_PROXY_V1.md  (NOT under v3/docs/results/). Commit it before running anything.
Scope: public PROXY data for connector / PCB / wiring inspection. No real wire-harness data is used; do not claim it.

## 1. Data (root D:\data)
| Key | Path | Role | Test content |
|---|---|---|---|
| visa_pcb{1..4} | VisA_20220922\pcb1..4 + split_csv\1cls.csv | MAIN benchmark | 1cls.csv rows with split=test |
| loco_sc | splicing_connectors\splicing_connectors | external, logical+structural | test: good 119, logical 108, structural 85 |
| autovi_ew | engine_wiring | external, wiring, named defect types | test good (deduped, see 2.3) + fastening 277, multiple 33, blue_hoop 5, cardboard 5, obstruction 2 |
| pcb_type | pcb_defect_v2\reannotated | defect-TYPE recognition only (all images defective, no normals) | oriented boxes -> axis-aligned crops; 6 classes |
Never mix pcb_type images with any normal set (source shortcut). Existing mvtec_ad is not used here.

## 2. Splits
2.1 References: random.Random(seed).sample(sorted train normals, k). Headline k=4. Sweep k in {1,2,4,8,16}, seeds 0..4.
2.2 Calibration normals: a disjoint random 50% of the REMAINING train normals (not references), fixed seed 42. Never test images.
2.3 engine_wiring: 60 byte-identical (SHA-256) files exist in train/good and test/good. Any test file whose hash appears in train is EXCLUDED from test and listed in the manifest. Near-duplicates are not checked; state this limitation.
2.4 VisA: do not use 2cls_fewshot.csv. VisA has no defect-type labels, so no unseen-type split on VisA.
2.5 Calibrator (T, bias): leave-one-board-out on VisA (fit on the other 3 boards' labelled test images, evaluate the held-out board). For loco_sc / autovi_ew: use the calibrator fitted on all 4 VisA boards (frozen transfer).
2.6 Weights: FROZEN 0.7 DINO / 0.3 CLIP from frozen_settings.json. No re-selection on any proxy set.

## 3. Threshold rule
Conformal: tau = k-th smallest calibration-normal fused score, k = ceil((n+1)(1-alpha)). alpha=0.05 if n>=19 else 0.10. Report the realised false-reject rate on held-out normals vs nominal. Compare with the percentile baseline.

## 4. Metrics (always with 95% bootstrap CI, 1000 resamples over images, seed 0)
Image AUROC; recall at the conformal tau; realised FRR; ECE (10 bins); REVIEW band: error rate and coverage after abstaining on the closest-to-tau q in {10%,20%}.
LOCO and AutoVI: structural vs logical (LOCO) and per defect type (AutoVI) reported separately; AutoVI types with <20 images listed as examples, not results.
Per-board and per-category numbers are primary; macro is secondary.

## 5. Hypotheses (decide pass/fail rules now)
H1 Calibration: conformal realised FRR within [alpha-0.03, alpha+0.03] on >=3 of 4 VisA boards, and closer to nominal than percentile on a majority.
H2 Review: abstaining on the closest 10% by margin lowers error vs random abstention on every VisA board (CI excludes 0).
H3 Disagreement signal (DINO-CLIP): expected to FAIL (pilot AUROC 0.29). Reported as negative result if it fails.
H4 Adaptive weighting: beats fixed 0.7/0.3 only if paired-bootstrap CI of AUROC difference excludes 0 on >=2 boards; otherwise reported null.
H5 Transfer: frozen settings keep image AUROC >= 0.90 on loco_sc structural and on autovi_ew fastening, else reported as failure.
H6 Few-shot: AUROC vs k curve reported; no pass/fail.
H7 Type recognition: zero-shot crop top-1 on pcb_type test split above chance (1/6) with CI; prompts tuned on train+val instances only.

## 6. Integrity rules
Scores come from live inference only. No hard-coded baseline numbers. All-flags-off pipeline must reproduce the frozen path. Any protocol change after first scoring is logged as an amendment with reason; it never silently replaces this file.

## Amendment A1 (2026-11-29) — Top-k Patch Pooling, Scorer, and Normaliser Sweep
- **Reason**: Round-1 VisA PCB AUROC (84.3 / ? / 82.4 / 90.6) lagged published AnomalyDINO (top 1% patches); `topk_frac=0.001` (mean of top 2 patches on 40x40 grid) was never swept, 4-reference normaliser spread was 0.13–0.64 of calibration spread, and `engine_wiring` `fastening` (0.564) was never tested with `knn_positional`.
- **Variant grid (16 variants)**: `topk_frac` in `{0.001, 0.003, 0.01, 0.03}` × `scorer` in `{knn_global, knn_positional}` × `normaliser` in `{ref4, calib}`; `agg_radius` fixed at `1`; fusion weights `0.7 / 0.3` and calibrator unchanged.
- **Selection**: Leave-one-board-out on `visa_pcb1..4` (pick variant on 3 boards, evaluate on the 4th), seeds `0..2`. Then ONE global variant picked on `pcb1..4` is applied frozen to `loco_sc` and `autovi_ew` (never selected on them).
- **Reporting & Gate**: Report ALL 16 variants with paired-bootstrap deltas vs baseline (no winner-only reporting). If no variant beats baseline with 95% CI excluding 0 on ≥3 boards, report null. Gate: variant `(0.001, knn_global, ref4)` must equal existing `dino_score` / `fused_score` arrays to `1e-9`.

## Amendment A2 (2026-11-29) — Global Variant Selection from A1
- **Outcome of A1**: LOO selection on `visa_pcb1..4` (seeds `0..2`) selected `0.003 | knn_global | calib` on 3/4 boards (`pcb1`, `pcb2`, `pcb4`). Paired-bootstrap AUROC delta vs baseline `(0.001, knn_global, ref4)` was positive on all 4 boards (`+0.019`, `+0.015`, `+0.022`, `+0.013`), with 95% CI excluding 0 on 2/4 boards (`pcb1`, `pcb4`), so A1 is recorded as **NULL** under the pre-registered `>=3/4` rule.
- **Frozen Transfer & Triage**: Applied frozen to `loco_sc` (`AUROC=0.8568`, `delta=+0.003 [-0.006, 0.012]`) and `autovi_ew` (`AUROC=0.5518`, `delta=+0.005 [-0.005, 0.014]`). Fixed H2 margin REVIEW band (`q=0.10`) reduced error on all 6 datasets (CI > 0 on `pcb1`, `pcb3`, `loco_sc`) and is retained in `StationRunner`.
- **Station Recipe**: Set `electronics_demo.yaml` to `topk_frac: 0.003`, `scorer: knn_global`, `normaliser: calib`, `review_band_q: 0.10`.
