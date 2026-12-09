# Pre-Registration: Title-Extension Experiments (U1–U4)

**Frozen Baseline:** `v1-final` (`v3/core/`, `D:\defect_cache\proxy_ml\`, `RESULTS_FINAL.md`, `results_final.json`) is read-only. No resolution, tiling, `k=4`, or `knn_positional` (already null in A1) changes. All new code lives under `v3/ext/`.

---

## U1. Adaptive Fusion (CPU-only, `proxy_ml` `{20,24}` `rot=off`, 3 seeds × 12 sets)
- **Primary Method (Threshold-Free Mann-Whitney Reliability):**
  - Split test set into 20 stratified 50/50 A/B halves (seed `0..19`); half A is **unlabeled** (`labels` never read).
  - For each branch $b \in \{\text{DINO}, \text{CLIP}\}$ using `calib_scores` / `calib_clip_scores`:
    $$R_b = \frac{1}{n_{\text{cal}} |A|} \sum_{c \in \text{cal}} \sum_{a \in A} \left(\mathbf{1}[a > c] + 0.5\,\mathbf{1}[a = c]\right)$$
    $$r_b = \max(0,\, 2(R_b - 0.5))$$
  - Adaptive CLIP weight: $w_{c,\text{ad}} = \frac{r_c}{r_d + r_c}$ (fallback $0.3$ if $r_d + r_c = 0$).
  - Final weights (shrinkage $\lambda = 0.5$ declared a priori): $w_c = 0.5 \cdot 0.3 + 0.5 \cdot w_{c,\text{ad}}$, $w_d = 1 - w_c$.
  - Score half B: $w_d z_d + w_c z_c$ using the branch normalizers from `calib`. Note: calibration/stream distribution shift can inflate $R_b$; per-set $(w_d, w_c)$ distributions are reported.
- **Pre-Declared Sensitivity Variants (No Selection):**
  - Shrinkage $\lambda \in \{0.0, 1.0\}$.
  - Conformal exceedance variant: $\tau_b$ at $\alpha=0.05$ for $n_{\text{cal}} \ge 19$, and $\alpha=0.10$ for $n_{\text{cal}} < 19$ (`n=14` MVTec); $r_b = \max(0, E_b - q_{\text{null}})$ where $q_{\text{null}} = \frac{n+1-k}{n+1}$ ($k = \lceil (n+1)(1-\alpha) \rceil$).
- **PASS Rule:** Mean AUROC delta (vs fixed `0.7/0.3` on half B) across 12 sets $\ge 0$, **no set loses $> 0.005$**, AND `autovi_ew` or `loco_sc` improves with paired 95% CI $> 0$. Otherwise **FAIL** (drop `"adaptive"`).

## U2. Uncertainty Calibration (CPU-only, `proxy_ml` `{20,24}` `rot=off`, `seed=0`)
- **(a) Matched Calibration:** On VisA `pcb1..4`, split **test normals** 50/50 (20 seeded repeats); calibrate conformal $\tau$ on half 1, measure realised FRR on half 2 at $\alpha \in \{0.05, 0.10\}$, vs `train`-split calibration.
- **(b) Conformal p-values:** $p(x) = \frac{1 + \#\{c \in \text{calib} : c \ge x\}}{n_{\text{cal}} + 1}$; report KS distance of test-normal p-values to $\text{Uniform}(0,1)$ under `train`-split vs matched calibration.
- **(c) Selective-Classification AURC:** Risk-coverage AURC (2,000-draw paired bootstrap 95% CI) on pooled VisA `pcb1..4` for: margin $|s - \tau|$, conformal $p$-value, branch disagreement $|z_d - z_c|$, and random abstention.
- **(d) Drift Alert (optional):** Two-sample KS test ($p < 0.05$) between held-out test normals and calibration normals; report false-alarm rate under matched vs train-split.
- **PASS Rule:** Matched-calibration mean realised FRR within $\pm 0.02$ of $\alpha$ across `pcb1..4` **AND** margin or conformal $p$-value beats random on AURC with 95% CI $> 0$.

## U3. Region-Level Semantic Prompt Fusion (GPU, light, all 12 sets × 3 seeds)
- **Method:** Top-3 non-overlapping `5×5` patch windows (NMS, minimum center distance 5 cells) from `{20,24}` DINO map mapped to original image coordinates, upscaled to `336×336`, scored with `Phase2Scorer` (same `reference_sample_category` path), max-pooled across 3 regions. Also compare `"named"` product prompts vs `"generic"` prompts selected by U1 reliability (no labels).
- **PASS Rule:** Region-CLIP-only AUROC $>$ full-image CLIP-only on $\ge 8/12$ sets (mean diff 95% CI $> 0$) **AND** fused-with-region $\ge$ fused-with-image on mean with no set losing $> 0.005$.

## U4. Open-Vocabulary Defect Naming (GPU, light)
- **(i) Pass/Fail Test (`pcb_defect_v2` bare-board defects, 230 images, 2,506 boxes, 6 classes, 0 normal templates):** Crop each GT box with `0.25` context margin, zero-shot top-1 accuracy over the 6 class names + 3 paraphrase templates; Wilson 95% CI vs chance ($1/6$) and majority class.
- **(ii) Descriptive Only (MVTec/LOCO/AutoVI where normal refs exist):** Detect-then-name using top-3 DINO regions; report GT-box/region hit rate and naming accuracy with 95% CI.
- **(iii–iv) Defect-type folders & vocabulary shift:** Top-1 accuracy over category defect-type folders and synonym-shifted vocabulary drop.
- **PASS Rule:** `pcb_defect_v2` GT-box top-1 lower Wilson 95% CI $\ge 1/6 + 0.10$ ($0.2667$). Otherwise **FAIL** (`"naming not reliable"`, drop `"open-vocabulary"`).
