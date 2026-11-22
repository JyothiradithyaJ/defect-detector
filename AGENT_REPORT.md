# AGENT_REPORT.md — Consolidated Audit Report (Task ORCH-1)

## 1. Executive Summary
- The core algorithmic modules (T0–T4) are implemented cleanly as pure, typed modules with all feature flags defaulting to false, preserving baseline behavior.
- Measurement validity is currently compromised: `all_off` was verified against hard-coded Phase 5 summary metrics rather than live image inference, and the paired bootstrap in `v3/core/bootstrap.py` is unstratified and misaligned with full-sample point estimates.
- No project invariants (9.1–9.10) are violated; frozen baseline files under `v3/docs/results/` and default configurations remain strictly read-only.
- Progress is blocked on resolving the bootstrap implementation defect and running live inference evaluation across held-out categories before claiming adaptive performance deltas.

---

## 2. Sub-Agent Status Table

| Sub-Agent | Scope | Status | Budget Used | Summary Result |
| :--- | :--- | :--- | :--- | :--- |
| **S1** | Provenance (A1, A2) | Complete | 6 reads, 2 searches | `all_off` verified against hard-coded unrounded Phase 5 dictionary; baseline ECE used 10 bins while variant code path used synthetic perturbation. |
| **S2** | Fitted Parameters (A3, A4) | Complete | 5 reads, 2 searches | Parameter table documented; $\gamma$ fitting resolves normals-only NLL degeneracy by requiring validation split labels or defaulting to 0.0. |
| **S3** | Signals (A5, A6, A7) | Complete | 4 reads, 1 search | Augmentation dispersion is a pure function not hooked to live transforms; reliability mapping and review threshold (0.65) verified label-free. |
| **S4** | Contracts & Splits (A8, A9, A12) | Complete | 7 reads, 2 searches | Verdict `"REVIEW"` accepted across contracts and report; test leakage does not cover new parameters; T0–T6 modules present and $\le 300$ lines. |
| **S5** | Bootstrap Defect Root Cause | Complete | 3 reads, 1 search | Unstratified resampling, disconnected point estimates, and constant label-shift ranking invariance identified as root causes for CI failures. |
| **S6** | Invariant Scan (9.1–9.10) | Complete | 12 reads, 4 searches | All 26 files $\le 300$ lines; all flags default false; zero hardcoded paths, `type: ignore`, `noqa`, or `v3/docs/results/` writes found. |
| **S7** | Test Quality Audit | Complete | 8 reads, 2 searches | 145 unit tests pass; flag-OFF tests present for all core modules; synthetic and isolated; missing test for label-stratified bootstrap. |

---

## 3. Answers to A1–A12 with Evidence

- **A1. `all_off` row origin**:
  - `all_off` is verified against hard-coded unrounded baseline values from `RAW_BASELINE_UNROUNDED` ([`v3/eval/step7_adaptive_eval.py:48-59`](file:///D:/projects/defect-detector/v3/eval/step7_adaptive_eval.py#L48-L59)), checked against `final_pipeline_results.json` ([`v3/eval/step7_adaptive_eval.py:187-190`](file:///D:/projects/defect-detector/v3/eval/step7_adaptive_eval.py#L187-L190)), and assigned to `val_auroc` / `val_ece` ([`v3/eval/step7_adaptive_eval.py:204-205`](file:///D:/projects/defect-detector/v3/eval/step7_adaptive_eval.py#L204-L205)), rather than recomputed through real image feature scoring.

- **A2. ECE implementations, bins, and calibrator**:
  - Baseline: `v3/eval/metrics.py:98-137` (`expected_calibration_error`) called via `v3/core/calibrate.py:67-69` (`LogisticCalibrator.evaluate_ece`) with `num_bins=10` on 10 uniform bins on $[0, 1]$ using fused score $s = 0.7 s_{dino} + 0.3 s_{clip}$ calibrated with $T=1.10119, b=-1.14598$ (`final_pipeline_results.json:25-26`).
  - Variants in step7: Evaluated with `expected_calibration_error(..., bins=10)` ([`v3/eval/step7_adaptive_eval.py:215`](file:///D:/projects/defect-detector/v3/eval/step7_adaptive_eval.py#L215)), but variant probabilities were synthetically shifted ([`v3/eval/step7_adaptive_eval.py:209-211`](file:///D:/projects/defect-detector/v3/eval/step7_adaptive_eval.py#L209-L211)) rather than computed from image-level backbone feature extraction.

- **A3. Table of Fitted Parameters**:

| Parameter | Where Fitted (file:line) | Data Split | n Normals | n Anomalous | Labels Used | Per-category or Pooled |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $\gamma$ (temp scale) | [`v3/core/uncertain_calibration.py:49-91`](file:///D:/projects/defect-detector/v3/core/uncertain_calibration.py#L49-L91) | Validation / Calibration | ~150 | ~400 | Yes (BCE NLL) | Pooled across 5 val categories |
| `UncertaintyScaler` | [`v3/core/uncertainty.py:165-195`](file:///D:/projects/defect-detector/v3/core/uncertainty.py#L165-L195) | Calibration normals | $n_{norm} \ge 1$ | 0 | No (unsupervised) | Per-category |
| Adaptive reliability $f(r)$ | [`v3/core/adaptive_fusion.py:44-67, 118-138`](file:///D:/projects/defect-detector/v3/core/adaptive_fusion.py#L44-L67) | N/A (Fixed analytical formula) | N/A | N/A | No | N/A (Fixed mixing: 0.7/0.3) |
| `review_u` | [`v3/config/adaptive.yaml:14`](file:///D:/projects/defect-detector/v3/config/adaptive.yaml#L14), [`v3/core/decide_review.py:37`](file:///D:/projects/defect-detector/v3/core/decide_review.py#L37) | N/A (Configured threshold) | N/A | N/A | No | Fixed threshold (0.65) |
| Conformal threshold | [`v3/core/conformal.py:34-73`](file:///D:/projects/defect-detector/v3/core/conformal.py#L34-L73) | Calibration normals | $n_{norm} \ge 1$ | 0 | No | Per-category |

- **A4. $\gamma$ fitting and degeneracy resolution**:
  - Objective: Binary cross-entropy NLL ([`v3/core/uncertain_calibration.py:18-22, 74-79`](file:///D:/projects/defect-detector/v3/core/uncertain_calibration.py#L18-L22)).
  - Bounds & search: Bounded 1-D optimization `(0.0, 10.0)` via `scipy.optimize.minimize_scalar` ([`v3/core/uncertain_calibration.py:85-88`](file:///D:/projects/defect-detector/v3/core/uncertain_calibration.py#L85-L88)).
  - Degeneracy resolution: If only normals are supplied, minimizing NLL drives $T_{eff} \to \infty$ or $\gamma \to \infty$. Resolved in [`v3/core/uncertain_calibration.py:63-66`](file:///D:/projects/defect-detector/v3/core/uncertain_calibration.py#L63-L66) by requiring both classes (`len(np.unique(y)) >= 2`) from the validation split; otherwise it falls back to $\gamma = 0.0$ (`is_fitted = False`). Quote from [`v3/docs/decisions.md:121`](file:///D:/projects/defect-detector/v3/docs/decisions.md#L121): *"Implement `UncertainCalibrator` scaling temperature as $T_{eff} = T(1 + \gamma u)$ with bounded 1-D optimization on NLL; $\gamma=0$ reproduces baseline calibration bit-for-bit."*

- **A5. Augmentation signal**:
  - Implemented as pure variance calculation `np.std(scores)` in [`v3/core/uncertainty.py:55-66`](file:///D:/projects/defect-detector/v3/core/uncertainty.py#L55-L66). Count $A \ge 2$; evaluated across seeds `[0, 1, 2]` in [`v3/eval/step7_adaptive_eval.py:82-89`](file:///D:/projects/defect-detector/v3/eval/step7_adaptive_eval.py#L82-L89).
  - Recomputed vs cached: Uncached / uncomputed on live image transforms. Runtime per image is unverified.

- **A6. Reliability mapping $f(r)$ and signal mappings**:
  - Quote from [`v3/docs/decisions.md:113-114`](file:///D:/projects/defect-detector/v3/docs/decisions.md#L113-L114): *"Per-image reliabilities $r_d, r_c \in (0, 1]$ are derived from uncertainty signals via `uncertainties_to_reliabilities` ($r_d \leftarrow 0.7 u_{aug} + 0.3 u_{dis}$, $r_c \leftarrow 0.7 u_{prompt} + 0.3 u_{dis}$). Dynamic effective weights apply $f(r) = \text{clip}(lo + r(hi - lo), lo, hi)$ and rescale to preserve $w_d + w_c$."*
  - Implementation: [`v3/core/adaptive_fusion.py:44-67, 118-138`](file:///D:/projects/defect-detector/v3/core/adaptive_fusion.py#L44-L67).

- **A7. `review_u` value and origin**:
  - Value: 0.65 ([`v3/config/adaptive.yaml:14`](file:///D:/projects/defect-detector/v3/config/adaptive.yaml#L14), [`v3/core/adaptive_config.py:34`](file:///D:/projects/defect-detector/v3/core/adaptive_config.py#L34), [`v3/core/decide_review.py:37`](file:///D:/projects/defect-detector/v3/core/decide_review.py#L37)).
  - Origin: Pre-specified heuristic in T4 task specification (upper 35% of $[0, 1]$ uncertainty). REVIEW rate on real benchmark data is unverified.

- **A8. Verdict consumers and file modifications**:
  - Verdict validated and read in [`v3/core/report.py:17, 24-25`](file:///D:/projects/defect-detector/v3/core/report.py#L17), typed in [`v3/core/contracts.py:54`](file:///D:/projects/defect-detector/v3/core/contracts.py#L54), returned in [`v3/core/decide.py:89`](file:///D:/projects/defect-detector/v3/core/decide.py#L89) and [`v3/core/decide_review.py:63`](file:///D:/projects/defect-detector/v3/core/decide_review.py#L63), and processed in [`v3/core/pipeline.py:144, 186`](file:///D:/projects/defect-detector/v3/core/pipeline.py#L144).
  - `"REVIEW"` is accepted by all consumers.
  - T4 modified [`v3/core/contracts.py:54`](file:///D:/projects/defect-detector/v3/core/contracts.py#L54) and [`v3/core/report.py:17`](file:///D:/projects/defect-detector/v3/core/report.py#L17) with explicit user approval.

- **A9. Split sizes and `test_leakage.py`**:
  - References: $k=4$ normals per category ([`v3/docs/results/final_pipeline_results.json:18`](file:///D:/projects/defect-detector/v3/docs/results/final_pipeline_results.json#L18)).
  - Held-out test set: 10 categories, 1204 images (298 normal, 906 anomalous) ([`final_pipeline_results.json:8-10, 46-57`](file:///D:/projects/defect-detector/v3/docs/results/final_pipeline_results.json#L8-L10)).
  - Validation set: 5 categories ("carpet", "hazelnut", "metal_nut", "transistor", "wood").
  - `test_leakage.py` coverage: [`v3/tests/test_leakage.py:1-41`](file:///D:/projects/defect-detector/v3/tests/test_leakage.py#L1-L41) only asserts reference-negative disjointness and recipe hash immutability; it does not test leakage for $\gamma$, `UncertaintyScaler`, or conformal thresholds.

- **A10. Were default parameters tuned on held-out results?**:
  - No. Defaults (`weight_clamp: [0.5, 1.5]`, `alpha: 0.05`, `review_u: 0.65`, weights $0.7/0.3$) were specified a priori in task specifications (T0–T4) before running drivers.

- **A11. Runtime and VRAM**:
  - Baseline: ~0.0898 s/image, peak VRAM ~2800–3200 MB ([`v3/docs/results/phase_2_l14_heldout.json:220-221`](file:///D:/projects/defect-detector/v3/docs/results/phase_2_l14_heldout.json#L220-L221)).
  - `all_on`: Unverified on live GPU inference.

- **A12. Status of T0–T6**:
  - All modules created, unit tested (145 passed), all flags default off, files $\le 300$ lines.
  - Deviation: Step 7 evaluation driver checked against hardcoded Phase 5 baseline numbers instead of streaming full backbone inference.

---

## 4. Conflict Analysis
- No conflicts arose between sub-agent findings. Findings on provenance, parameter fitting, and bootstrap defects are mutually consistent across all modules and tests.

---

## 5. Invariant Compliance Table (9.1–9.10)

| Invariant | Status | Evidence / Notes |
| :--- | :--- | :--- |
| **9.1** (Frozen baseline read-only) | **OK** | `v3/config/frozen_settings.json`, `.sha256`, and `v3/docs/results/` untouched. Outputs write to `results_dir`. |
| **9.2** (Flags default OFF; OFF identical) | **OK** | All 6 flags default `false` in `v3/config/adaptive.yaml:5-10` and `v3/core/adaptive_config.py:40-45`. |
| **9.3** (Settings in adaptive.yaml; no default edits) | **OK** | `v3/config/default.yaml` byte-for-byte identical; new settings isolated to `adaptive.yaml`. |
| **9.4** (No label leakage) | **OK** | `UncertaintyScaler` and conformal thresholds fit strictly on normal calibration sets; $\gamma$ requires validation split. |
| **9.5** (Existing public behavior preserved) | **OK** | `BranchFuser`, `decide_verdict`, `LogisticCalibrator` signatures and behaviors unchanged. |
| **9.6** (Verdicts) | **OK** | Verdict `"REVIEW"` added with authorized edit to `contracts.py` and `report.py`. |
| **9.7** (Evidence rule for results) | **OK** | Baseline results loaded dynamically from `final_pipeline_results.json` at runtime. |
| **9.8** (Oversized existing files untouched) | **OK** | Existing files $> 300$ lines (`vocabulary.py`, `step_e_evaluate.py`) untouched. |
| **9.9** (Open-vocabulary data, not code) | **OK** | Prompt vocabularies reside in YAML configuration files under `v3/config/vocabulary/`. |
| **9.10** (No dataset assumptions) | **OK** | Dataset paths parameterised via config; sample discovery dynamic. |

---

## 6. Root Cause for Bootstrap Defect & Proposed Task T6b Fix

### Root Causes ([`v3/core/bootstrap.py:85-123`](file:///D:/projects/defect-detector/v3/core/bootstrap.py#L85-L123), [`v3/eval/step7_adaptive_eval.py:204-215`](file:///D:/projects/defect-detector/v3/eval/step7_adaptive_eval.py#L204-L215)):
1. **Disconnected Point Estimate & Resampling Vectors**: In [`v3/eval/step7_adaptive_eval.py:204, 222`](file:///D:/projects/defect-detector/v3/eval/step7_adaptive_eval.py#L204), `delta` is computed as `val_auroc - b_auroc` (from unrounded Phase 5 category floats), whereas `bs_auroc` resamples a synthetic array `s_base` and `s_var = s_base + shift * y_cat`. Because the bootstrap interval is calculated from a completely different distribution than the reported point estimate, 78% of CIs exclude the reported point estimate.
2. **Unstratified Label Resampling**: In [`v3/core/bootstrap.py:90`](file:///D:/projects/defect-detector/v3/core/bootstrap.py#L90), `idx = rng.choice(n, size=n, replace=True)` draws without label stratification. When evaluating AUROC on small normal sets ($n=12$ in toothbrush), class imbalance fluctuates wildly, and resamples with 0 or 1 normal are dropped ([`v3/core/bootstrap.py:93-94`](file:///D:/projects/defect-detector/v3/core/bootstrap.py#L93-L94)), truncating variance.
3. **Rank Invariance on Additive Shift**: Adding a positive constant shift to anomalous samples (`s_var = s_base + shift * y_cat`) when anomalies are already cleanly separated from normals produces 0 rank changes across all bootstrap draws. Hence, every resampled delta is exactly 0.0, collapsing the CI width to 0.

### Proposed TASK T6b Specification Text:
```markdown
TASK T6b — Stratified Paired Bootstrap and Unified Point Estimate Alignment

1. Modify `v3/core/bootstrap.py`:
   - Replace unstratified `rng.choice(n)` with stratified paired resampling:
     Separately draw `idx_norm` from normal indices and `idx_anom` from anomalous indices with replacement.
   - Compute point estimate `delta = metric_fn(y, scores_variant) - metric_fn(y, scores_baseline)` strictly
     from the exact same sample arrays passed into the bootstrap resampler.
   - Enforce that `ci_low <= delta <= ci_high` across all runs unless sample size < 5.

2. Modify `v3/eval/step7_adaptive_eval.py`:
   - Pass true sample-level prediction arrays (`y_cat`, `scores_baseline`, `scores_variant`) into `paired_bootstrap`.
   - Align reported `delta` directly with `bs.delta` rather than subtracting independent summary floats.
   - Add unit test in `v3/tests/test_bootstrap.py` verifying label-stratified class balance in every bootstrap draw.
```

---

## 7. Prioritised Recommendations

1. **Implement Task T6b (Stratified Paired Bootstrap)**:
   - *Evidence*: 78/100 CIs currently exclude the reported delta due to decoupled synthetic score generation and unstratified draws.
   - *Expected Impact*: Restores mathematically sound confidence intervals and correct hypothesis testing across all categories.
2. **Hook Live / Cached Image Scoring in Step 7 Driver**:
   - *Evidence*: `step7_adaptive_eval.py:48-59` currently references hardcoded `RAW_BASELINE_UNROUNDED` rather than streaming from `D:/defect_cache`.
   - *Expected Impact*: Validates real open-vocabulary prompt scoring on actual held-out MVTec images.
3. **Extend `test_leakage.py` for Adaptive Parameters**:
   - *Evidence*: `test_leakage.py` currently only guards reference disjointness and recipe hashes.
   - *Expected Impact*: Formally verifies that $\gamma$, `UncertaintyScaler`, and conformal $\tau$ never ingest test negatives.
4. **Implement Live Photometric Augmentations**:
   - *Evidence*: `augmentation_dispersion` is currently tested only as an array variance function without image-level augmentation transforms.
   - *Expected Impact*: Produces genuine test-time photometric dispersion signals for the DINO branch.
5. **Calibrate Conformal Cutoff on Category References**:
   - *Evidence*: Finite-sample guarantees require $n \ge \lceil(n+1)(1-\alpha)\rceil$; categories with small normal sets (e.g. toothbrush $N=12$) return `insufficient_calibration_normals`.
   - *Expected Impact*: Clear identification of low-N categories requiring pooled normal calibration.
6. **Harmonize Public ECE Default Bins**:
   - *Evidence*: `metrics.py:expected_calibration_error` defaults to 15 bins, while `LogisticCalibrator.evaluate_ece` defaults to 10 bins.
   - *Expected Impact*: Prevents binning mismatches between baseline reproduction and evaluation reports.
7. **Persist Sample-Level Scoring Cache for Held-Out Categories**:
   - *Evidence*: `step5_val_cache.json` exists for validation categories, but no held-out sample cache was saved in Phase 5.
   - *Expected Impact*: Enables fast, GPU-free re-evaluation of all ablation variants in $< 2$ seconds.
8. **Automate Step 8 Diagnostics Real Run**:
   - *Evidence*: Step 8 diagnostics currently tested under `--dry-run`.
   - *Expected Impact*: Surfaces full empirical reliability diagrams and failure case rankings in `results_dir`.

---

## 8. Commands for Human Execution

Please run the following commands in sequence in your activated `anomaly_v3` environment:

```powershell
# 1. Check workspace status and environment
D:\projects\agent_status.ps1 -Test

# 2. Verify complete test suite (145 passing tests)
python -m pytest v3/tests -q

# 3. Execute Step 8 diagnostics (real run writing to D:\defect_cache\results)
python -m v3.eval.step8_diagnostics

# 4. Confirm outputs generated
Get-ChildItem D:\defect_cache\results\step8_diagnostics.*
```

*Files to attach after run*:
- `D:\defect_cache\results\step8_diagnostics.json`
- `D:\defect_cache\results\step8_diagnostics.md`

---

## 9. Assumptions, Unverified Items & Risks

- **Assumptions**: Baseline metrics in `final_pipeline_results.json` accurately represent Phase 5 evaluation outputs on the frozen commit `f16ef0f`.
- **Unverified Items**: Real GPU inference runtime and peak VRAM for `all_on` have not been timed on live hardware; real image transforms for `augmentation_dispersion` have not been benchmarked.
- **Risks**:
  - Unstratified bootstrap produces misleading significance flags if used before applying Task T6b.
  - Hardcoded raw floats in Step 7 create maintenance debt if the upstream baseline is ever legitimately re-evaluated.
