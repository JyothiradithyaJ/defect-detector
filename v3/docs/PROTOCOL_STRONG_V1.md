# PROTOCOL_STRONG_V1 — Multi-Layer DINO & Pose-Aware Training-Free Scoring (Addendum S0)

## 1. Scope and Justification
- **Context**: The existing few-shot baseline uses only the final transformer layer (layer 24 of ViT-L/14) at 560px resolution without reference augmentation.
- **Evidence Base**:
  - *DuoAD (arXiv:2407.23924 / 2607.23924)*: Multi-layer memory banks lift VisA 1-shot (83.0 -> 90.0) and MVTec (94.3 -> 95.6) by capturing multi-scale semantic and texture cues. Per-layer k-NN scores are normalized and averaged.
  - *SubspaceAD (arXiv:2602.23013)*: Averages intermediate blocks of ViT to preserve fine-grained structural anomalies.
  - *AnomalyDINO (arXiv:2405.14529)*: Reference rotation augmentation dramatically lifts isotropic objects (MVTec `screw` 65.6 -> 89.2) but degrades oriented objects (PCBs, transistors, macaroni, cables).
- **Core Principle**: Training-free scoring upgrade. No model weights or backbones are trained. Unchanged `GlobalKNNScorer` is reused on multi-layer patch representations.

## 2. Multi-Layer Extraction & Candidate Sets
- **Backbone**: `dinov2_vitl14_reg` (24 transformer blocks, 1024-dim, patch size 14, 560px grid).
- **Block Candidate Sets**:
  1. `{24}`: Baseline control (reproduces frozen single-layer pipeline).
  2. `{20, 24}`: Deep semantic + penultimate layer.
  3. `{16, 20, 24}`: Mid-to-deep layer combination.
  4. `{12, 16, 20, 24}`: Full 4-stage hierarchy (middle to final blocks).
- **Extraction Protocol**: Single forward pass via `model.get_intermediate_layers(..., norm=True, return_class_token=True)` returning L2-normalized patch tokens `[H_p, W_p, D]`.
- **Caching**: Multi-layer features cached deterministically by `sha256(f"{backbone}:{short_side}:{precision}:{layers_str}:{resize}:{img_sha}")`. The `layers_str` is mandatory in the key.

## 3. Pose Classification & Reference Rotation
- **Configuration**: `v3/config/pose_classes.yaml` categorizes every dataset object into `free_pose` vs `fixed_pose`.
- **Invariance Rule**:
  - `fixed_pose`: PCBs (`visa_pcb1..4`), wiring (`autovi_ew`, `cable`), connectors (`loco_sc`), directional electronic components (`transistor`, `zipper`), and directional textures (`carpet`, `grid`, `leather`, `tile`, `wood`). Rotation augmentation is **STRICTLY PROHIBITED** (`ref_rot` forced to `off`).
  - `free_pose`: Arbitrarily oriented/rotational objects (`screw`, `hazelnut`, `metal_nut`, `bottle`, `capsule`, `pill`, `toothbrush`). Allowed rotation angles:
    - `90`: 4 views (0°, 90°, 180°, 270°).
    - `45`: 8 views (0°, 45°, 90°, 135°, 180°, 225°, 270°, 315°).
- **Leakage Guard (LOO)**:
  - When evaluating leave-one-out reference scores on reference normal $i$, **ALL rotated views** of reference $i$ must be excluded from the reference memory bank. The unrotated view of reference $i$ is scored against references $j \neq i$ and their valid rotations.

## 4. Multi-Layer Score Aggregation
For each layer $l \in L$:
1. Fit `GlobalKNNScorer` independently on layer $l$'s reference patch bank.
2. Compute raw query patch distance and top-k patch score $s^{(l)}(x)$.
3. Compute raw calibration scores $c^{(l)}_j$ on calibration normals.
4. Normalize per layer using robust statistics of that layer's calibration normals:
   $$\text{med}^{(l)} = \text{median}(c^{(l)}), \quad \text{mad}^{(l)} = \max(\text{median}(|c^{(l)} - \text{med}^{(l)}|), 10^{-6})$$
   $$z^{(l)}(x) = \frac{s^{(l)}(x) - \text{med}^{(l)}}{\text{mad}^{(l)}}$$
5. Final multi-layer image score:
   $$s(x) = \frac{1}{|L|} \sum_{l \in L} z^{(l)}(x)$$

## 5. Pre-Registered Decision Rules
- **Multi-layer acceptance**:
  - Mean AUROC gain vs baseline is $\ge +0.02$ on $\ge 3/4$ VisA boards (`visa_pcb1..4`) with paired bootstrap 95% CI excluding 0.
  - No MVTec dev category loss $> 0.005$.
- **Rotation acceptance**:
  - MVTec `screw` gains $\ge +0.05$ AUROC vs `ref_rot: off`.
  - No free-pose category loses $> 0.01$ AUROC.
- **Baseline Equivalence Gate**:
  - Configuration `{24}` with `ref_rot: off` and `topk_frac: 0.001` must match existing baseline scores within $10^{-4}$ max absolute score / AUROC difference on both CPU and GPU.

## 6. Amendment S0-A1 (2026-11-29) — Layer Set Cost Selection & Scope Clarification
- **Layer Set Selection**: `{20, 24}` was selected on `visa_pcb1` for compute and cache-size efficiency; `{16, 20, 24}` yielded a further `+0.010` mean AUROC on `visa_pcb1` (`0.9191` vs `0.9086`) at ~2x extraction/cache cost and was not expanded to the remaining boards.
- **Current Scope**: All multi-layer results reported so far (`visa_pcb1..4`, `loco_sc`, `autovi_ew`) are **DINO-only** (`GlobalKNNScorer`). Paired bootstrap CIs, CLIP `0.7 / 0.3` fusion evaluation, MVTec dev regression (`carpet`, `hazelnut`, `metal_nut`, `transistor`, `wood`), and the held-out `screw` rotation check remain pending. `bottle` is held-out and must not be used as a dev check.


## 7. Amendment S0-A3 (2026-11-30) — Layer Set Selection Update
- **Layer Set Choice**: `{20, 24}` was selected for compute and cache-size efficiency on `visa_pcb1`; `{16, 20, 24}` achieved `+0.011` additional AUROC on `visa_pcb1` at roughly doubled feature extraction and cache storage cost.

## 8. Amendment S0-A4 (2026-11-30) — CLIP Pretrained-Weights Incident & Gate Verification
- **Incident**: An earlier round-1 CLIP run emitted `No pretrained weights loaded` (falling back to random CLIP initialization), which invalidated the T9 artifact `scores_visa_pcb1_k4_s0.npz` (Spearman correlation `0.08` against cache-free CLIP scores). That artifact is quarantined to `D:\defect_cache\proxy_invalid` and `proxy_ml` is renamed to `proxy_ml_badclip`.
- **Verified Round-2 CLIP Gate Targets**:
  - VisA CLIP-only AUROC targets: `0.6662` (`visa_pcb1`), `0.6911` (`visa_pcb3`), `0.8831` (`visa_pcb4`) (verified via `--clip-gate` against cache-free OpenCLIP `ViT-L-14-336`).
  - MVTec CLIP-only AUROC targets: `0.9079` and `0.8918` (verified via `--mvtec-gate`, matching Phase 1 / Phase 3 frozen OpenCLIP baselines).
- **Verified MVTec DINO Gate Targets**: `0.9952` and `0.7883` (verified via `--mvtec-gate` against Phase 1/2/3 frozen `dinov2_vitl14_reg` baseline logs).

## 9. Amendment S0-A5 (2026-11-30) — Conformal Exchangeability Limitation & Remedy
- **Limitation**: On VisA, conformal calibration normals are drawn from the `train` split while evaluation normals come from the `test` split. Distribution shift between `train` and `test` normals violates strict exchangeability, producing realised false reject rates (FRR) of `3.0%–9.2%` at nominal `alpha = 0.05` (`5%`).
- **Production Remedy**: Calibrate conformal threshold `tau` on recent production normals from the target line/lighting regime, and periodically run `review-apply` + `recalibrate` on human-verified `REVIEW` normals to restore exchangeability.
