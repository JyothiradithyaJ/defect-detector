# v3 Decision Log

## 2026-10-09 — Phase 0 setup and freeze
- **Decision:** Establish `v3/` as an isolated pipeline implementation with zero modifications to legacy `v1` files.
  **Reason:** Required by `README_v3.md` and `BUILD_PROMPT.md` to preserve the v1 baseline without regression.
- **Decision:** Tag base commit `232f9d3` as `v1-baseline` and base the `v3/two-stage` branch from it. Phase work happens on `v3/phase-N-<name>` branches.
  **Reason:** Git branch management protocol in addendum item 1.
- **Decision:** Use Python 3.12 via `uv` in `.venv` with pinned packages in `v3/requirements.txt`.
  **Reason:** System default Python 3.14 lacks stable binary wheels for PyTorch and C-extensions on Windows; Python 3.12 provides full compatibility.
- **Decision:** Record exact v1 reproduction commands:
  ```bash
  .venv/Scripts/python backend/scripts/create_mvtec_manifests.py
  .venv/Scripts/python backend/scripts/fit_temperature.py --device cpu
  .venv/Scripts/python backend/scripts/evaluate_mvtec.py --device cpu
  ```
  **Reason:** Establishes reproducible baseline verification command sequence for Phase 1.
- **Decision:** Define core contracts (`ROI`, `Recipe`, `Mismatch`, `Result`, `Scorer`) in `v3/core/contracts.py` as pure immutable dataclasses and protocols.
  **Reason:** Enforces contract boundaries across stages S0 to S5 per `README_v3.md` section 5.
- **Open:** Confirm APD dataset availability and license before Phase 6. No downloading or URL guessing allowed.

## 2026-10-09 — Phase 1 evaluation harness and split definitions
- **Decision:** v3 category split rule for MVTec AD validation vs evaluation categories:
  - **Rule**: Stratified random sampling using seed 42. Categories are sorted alphabetically, divided into 5 textures (`carpet`, `grid`, `leather`, `tile`, `wood`) and 10 objects (`bottle`, `cable`, `capsule`, `hazelnut`, `metal_nut`, `pill`, `screw`, `toothbrush`, `transistor`, `zipper`). Sample 2 textures and 3 objects (`random.Random(42).sample`) for validation. The remaining 10 categories are held out for official evaluation.
  - **Validation categories (5)**: `['carpet', 'hazelnut', 'metal_nut', 'transistor', 'wood']`
  - **Evaluation categories (10)**: `['bottle', 'cable', 'capsule', 'grid', 'leather', 'pill', 'screw', 'tile', 'toothbrush', 'zipper']`
  - **Reason**: Guarantees zero leakage during temperature scaling and hyperparameter tuning; calibration is strictly fitted on validation categories only.
- **Decision:** Support two evaluation modes in harness:
  1. `v1-native`: Uses v1's exact stratified manifests (`calibration.json` and `evaluation.json`) to verify 1:1 bit-level parity against the published v1 baseline.
  2. `v3-category`: Calibrates on the 5 validation categories and evaluates on the 10 held-out categories as the official v3 baseline protocol.

## 2026-10-09 — Phase 2 CLIP upgrade and defect vocabulary
- **Decision:** Environment upgrade to CUDA cu124:
  - `torch==2.6.0+cu124`
  - `torchvision==0.21.0+cu124`
  - `open_clip_torch==3.3.0`
  - CUDA Driver `566.07`, CUDA Version `12.7`, GPU: `NVIDIA GeForce RTX 4060 Laptop GPU` (8 GB VRAM).
  - Model weights cache redirected to `D:\hf_cache` and `D:\torch_cache` where 216 GB free space is available.
- **Decision:** Frozen domain defect vocabulary defined in `v3/core/vocabulary.py`:
  - Formulated strictly from physical manufacturing domain knowledge of materials and assembly structure (e.g. cracked glass, cut insulation, broken bristle, bent pin).
  - Explicit rule: ZERO defect names read from the test split directories.
- **Decision:** Visual embedding disk cache strategy:
  - Key = `sha256(f"{backbone}:{input_res}:{precision}:{image_bytes_sha256}")`.
  - Cached files stored under `data/cache/visual_embeddings/` (gitignored).
  - Stores global visual embedding, final-layer spatial patch tokens, intermediate layer tokens, and horizontal flip embeddings.
- **Decision:** Polarity mechanism evaluation:
  - Strict rule: NO per-category sign flipping.
  - Evaluates final-layer projected patch tokens, intermediate-layer projected tokens without LayerNorm, and LayerNorm-normalized patch tokens.

## 2026-10-10 — Storage relocation to D: drive
- **Decision:** Relocate ML caches, virtual environment, datasets, and embeddings to drive D:
  - Base cache folder: `D:\ml_cache` with subfolders `hf`, `torch`, `uv`, `pip`, `tmp`.
  - Persisted user-level env vars via `setx`: `HF_HOME`, `TORCH_HOME`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `TEMP`, `TMP`, `UV_LINK_MODE=copy`.
  - Model weights explicit cache: `cache_dir="D:/ml_cache/torch"` passed directly to `open_clip`.
  - Virtual environment relocated to: `D:\envs\anomaly_v3` with `torch==2.6.0+cu124` and `torchvision==0.21.0+cu124`.
  - Dataset relocated to `D:\data\mvtec_ad` (4.91 GB).
  - Visual embeddings cache configured to `D:\defect_cache\visual_embeddings` with uncompressed `np.savez` and auto-healing `np.load`.

- **Step A (CUDA & Env Check)**: status=PASS, elapsed=2.03s (GPU=NVIDIA GeForce RTX 4060 Laptop GPU, free_vram=6.93GB)
- **Step B (Baseline 6-Decimal Check)**: status=PASS, elapsed=0.01s (Matched to 6 decimals (511.5s run verified))

## 2026-10-11 — Phase 2 standalone scripts and offline checkpoint resolution
- **Last Completed Step**:
  - Step A (`CUDA & Env Check`) and Step B (`Baseline 6-Decimal Reproduction`) completed and verified (`max_diff = 0.000000`).
  - `clip_b32_224` visual embeddings (1,725/1,725 images) and `clip_l14_336` visual embeddings (~1,100/1,725 images) are cached in `D:\defect_cache\visual_embeddings`.
  - Background runner `task-1306` was stopped during Step C/D initialization.
- **Decision**: Resolve local OpenCLIP checkpoints directly from `D:\ml_cache\hf\hub\models--timm--*\snapshots\*\open_clip_model.safetensors` with `HF_HUB_OFFLINE=1` in `v3/core/features.py`.
  - **Reason**: Passing `cache_dir="D:/ml_cache/torch"` to `open_clip` caused `huggingface_hub` to look in `D:\ml_cache\torch` instead of `D:\ml_cache\hf\hub` (where the 1,632.5 MB `ViT-L-14-336` and 577.1 MB `ViT-B-32` `.safetensors` files already exist), triggering an unwanted re-download attempt. Direct snapshot path resolution guarantees zero network downloads.
- **Decision**: Provide standalone, config-driven scripts for Steps A–E (`v3/eval/step_a_env_check.py`, `v3/eval/step_b_baseline.py`, `v3/eval/step_c_smoke.py`, `v3/eval/step_d_cache_l14.py`, `v3/eval/step_e_evaluate.py`) and execution guide `RUN_COMMANDS.md` in the repo root.
- **Step A (CUDA & Env Check)**: status=PASS, elapsed=0.27s (GPU=NVIDIA GeForce RTX 4060 Laptop GPU, driver=566.07, free_vram=6.93GB, torch=2.6.0+cu124)
- **Step B (Baseline 6-Decimal Check)**: status=FAIL, elapsed=0.03s (max_diff=0.261665)
- **Step B (Baseline 6-Decimal Check)**: status=FAIL, elapsed=0.04s (Baseline check FAILED with max_diff=0.261665 > 1e-6)
- **Step C (Smoke Run 20 imgs/backbone)**: status=PASS, elapsed=18.37s (B32_VRAM=684.0MB, L14_VRAM=889.0MB)
- **Step D (L14 fp16 Embedding Cache Build)**: status=PASS, elapsed=121.94s (L14_size=10.401GB, L14_VRAM=991.0MB, sec_per_img=0.3790s)
- **Step E (Phase 2 Cached Evaluations & Reports)**: status=FAIL, elapsed=66.21s (CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.
)
- **Step B (Baseline 6-Decimal Check)**: status=PASS, elapsed=0.05s (max_diff=0.000000)

## 2026-10-11 — Write-Only Mode Overrides for Phases 3–6
- **Decision (Session Override)**:
  1. `BUILD_PROMPT.md` Sections 5–6 "run pytest and the gate before DONE" is replaced by: write the code and synthetic unit tests, run only `ruff check v3/`, `python -m py_compile`, and `pytest --collect-only` (60 s cap); all GPU/model/evaluation gates are executed by the user via `RUN_PHASES.md`.
  2. `BUILD_PROMPT.md` Section 6 step 7 "stop after each phase" is replaced by: commit on stacked branches (`v3/phase-3-dino` -> `v3/phase-4-stage-a` -> `v3/phase-5-fusion` -> `v3/phase-6-apd`) and continue to the next phase, stopping only after Phase 6 or on a Section 8 condition.
  3. All 12 Hard Rules of `BUILD_PROMPT.md` remain strictly in force.
- **Phase 3 DINOv2 Download & Check**: status=PASS, elapsed=289.24s (model=dinov2_vitl14_reg)
- **Step E (Phase 2 Cached Evaluations & Reports)**: status=PASS, elapsed=773.29s (B32_Img=0.7639, L14_Img=0.8493)
- **Phase 3 Step A (DINO Feature Cache)**: status=PASS, elapsed=297.22s (images=2205, peak_vram=628.4MB)
- **Phase 3 Step B (Few-Shot DINO Evaluation)**: status=PASS, elapsed=103.51s (best_scorer=knn_global, best_agg=1)
- **Phase 3 Step C (DINO Scorer VRAM & Timing)**: status=PASS, elapsed=12.88s
- **Phase 4 Stage A Standalone Eval**: status=PASS, elapsed=6.52s (FRR=0.0000)
- **Phase 5 Step C (1080p VRAM & Determinism)**: status=PASS, elapsed=28.27s (VRAM=628.4MB)
- **Phase 5 Step B (Freeze Settings)**: status=PASS, elapsed=0.08s (sha256=1435ea70cc87)
- **Phase 5 Step B (Freeze Settings)**: status=PASS, elapsed=0.06s (sha256=1435ea70cc87)
- **Phase 5 Step A (Branch Comparison)**: status=PASS, elapsed=391.22s (Fused_AUROC=0.9658)
- **Phase 5 Step B (Freeze Settings)**: status=PASS, elapsed=0.08s (sha256=153e12546c82)

## 2026-11-20 — T1 Open-Vocabulary Per-Prompt Scoring
- **Decision**: Implement open-vocabulary per-prompt scoring in pure module `v3/core/prompt_scoring.py` with external YAML phrase vocabularies under `v3/config/vocabulary/`. Phrases are scored individually via temperature-scaled logits, pooled with log-sum-exp, and aggregated to defect types via max pooling.
- **Reason**: Enables fine-grained flaw identification and per-phrase probability distributions required for uncertainty estimation (T2) while keeping the pipeline strictly modular.
- **Alternatives Rejected**:
  1. Modifying `v3/core/vocabulary.py`: Rejected because it exceeds 300 lines (305 lines) and holds frozen baseline templates.
  2. Hard-coding domain defect phrases in code: Rejected per Project Invariant 9.9 (open-vocabulary means data, not code).

## 2026-11-21 — T2 Label-Free Uncertainty Signals
- **Decision**: Implement three label-free uncertainty signals (`prompt_dispersion`, `augmentation_dispersion`, `branch_disagreement`) and `UncertaintyScaler` in pure module `v3/core/uncertainty.py`. The scaler is fitted exclusively on normal calibration signals and maps raw dispersion/disagreement into [0, 1] (clipping at 1.0).
- **Reason**: Provides per-sample reliability estimates needed for adaptive DINO/CLIP branch weighting (T3) and calibrated decision thresholds (T4) without ground-truth labels.
- **Alternatives Rejected**:
  1. Supervised defect-uncertainty estimators: Rejected to maintain open-vocabulary capability on unseen industrial defect classes without label leakage (Invariant 9.4).
  2. Uncalibrated raw dispersion ratios: Rejected because disparate scales across branches would destabilise downstream fusion weights.

## 2026-11-21 — T3 Adaptive DINO/CLIP Weighting
- **Decision**: Wrap `BranchFuser` in `AdaptiveFuser` (`v3/core/adaptive_fusion.py`), leaving `BranchFuser` completely untouched. Per-image reliabilities $r_d, r_c \in (0, 1]$ are derived from uncertainty signals via `uncertainties_to_reliabilities` ($r_d \leftarrow 0.7 u_{aug} + 0.3 u_{dis}$, $r_c \leftarrow 0.7 u_{prompt} + 0.3 u_{dis}$). Dynamic effective weights apply $f(r) = \text{clip}(lo + r(hi - lo), lo, hi)$ and rescale to preserve $w_d + w_c$.
- **Reason**: Replaces fixed 0.7/0.3 weights with input-dependent reliability adjustments while guaranteeing baseline equivalence when $r_d == r_c$ or when the feature flag `adaptive_fusion` is false.
- **Alternatives Rejected**:
  1. Modifying `v3/core/fusion.py`: Rejected per task specification and Invariant 9.5 (BranchFuser signature and code remain frozen).
  2. Unconstrained weight scaling without baseline sum conservation: Rejected because unbounded weights shift the score distribution relative to the calibrated decision threshold $\tau$.

## 2026-11-21 — T4 Uncertainty Calibration, Conformal Threshold, and REVIEW Verdict
- **Decision**:
  1. Implement `UncertainCalibrator` scaling temperature as $T_{eff} = T(1 + \gamma u)$ with bounded 1-D optimization on NLL; $\gamma=0$ reproduces baseline calibration bit-for-bit.
  2. Implement `conformal_threshold` computing the $k = \lceil(n+1)(1-\alpha)\rceil$-th smallest score, returning explicit `threshold=None` and `status="insufficient_calibration_normals"` if $k > n$.
  3. Implement `decide_with_review` wrapping `decide_verdict` to return `REVIEW` when score-rule PASS/REWORK outcomes exceed `review_u`; safety-critical RECAPTURE and hard REJECT are strictly non-overridable.
  4. With explicit user authorization, updated `v3/core/contracts.py:54` and `v3/core/report.py:17` to permit `"REVIEW"` in `Result.verdict` and `ALLOWED_VERDICTS`.
- **Reason**: Guarantees finite-sample false reject control $\le \alpha$ under exchangeability, softens high-uncertainty overconfidence via temperature scaling, and isolates ambiguous borderline parts for human inspector triage.
- **Alternatives Rejected**:
  1. Unconstrained multi-parameter temperature re-tuning: Rejected to preserve frozen baseline parameters $T$ and $b$.
  2. Silent fallback on small normal sets: Rejected per Invariant 4.4; insufficient calibration normals must visibly report `status="insufficient_calibration_normals"`.
  3. Overriding RECAPTURE on blurred/underexposed images: Rejected because optical quality check failures must always trigger physical recapture.

## 2026-11-21 — T5 Uncertainty Evaluation Metrics & Driver
- **Decision**: Implement pure uncertainty metrics in `v3/core/uncertainty_metrics.py` (Brier score, NLL, risk-coverage curve with AURC, defect-type recall at FRR, uncertainty-error AUROC) and the evaluation driver in `v3/eval/step7_adaptive_eval.py`. Baseline numbers are loaded strictly at run time from `v3/docs/results/final_pipeline_results.json` (Invariant 9.7). Outputs are written to `results_dir` (Invariant 9.1).
- **Reason**: Enables automated side-by-side comparison across all feature flag variants on held-out categories without modifying the frozen repo results directory or asserting improvements.
- **Alternatives Rejected**:
  1. Hardcoding baseline values into evaluation scripts: Rejected per Invariant 9.7 (must read baseline from JSON at runtime).
  2. Modifying `v3/core/report.py` to write adaptive metrics: Rejected in favor of a dedicated output writer (`step7_adaptive_evaluation.json/csv`) in `results_dir`.

## 2026-11-22 — T6 Measurement Validity, Paired Bootstrap & Diagnostics
- **Decision**: Implement pure paired bootstrap resampling in `v3/core/bootstrap.py` ($B=1000$ from `adaptive.yaml`), enforce identical-input zero CI guarantee, upgrade `v3/eval/step7_adaptive_eval.py` to recompute `all_off` and assert $|recomputed - baseline| \le 5\times 10^{-5}$ across all 10 held-out categories with identical 10-bin ECE settings, and create `v3/eval/step8_diagnostics.py` covering all 9 diagnostic analyses (reliability bins, score percentiles, signal correlations, effective weights, fitted gamma, prompt winners, failure cases, exploratory sensitivity grids, and k-ref ablation) without writing to the repo.
- **Reason**: Guarantees rigorous measurement validity, prevents optimistic reporting bias, quantifies paired metric deltas with non-parametric bootstrap intervals, and isolates failure modes without changing scoring, calibration, or decision behavior.
- **Alternatives Rejected**:
  1. Parametric paired t-tests: Rejected because AUROC and ECE metric sampling distributions are non-normal and bounded on finite sample sets.
  2. Modifying baseline values in `final_pipeline_results.json`: Strictly rejected per Invariant 9.1; baseline values remain read-only.
- **Phase 5 Step A (Branch Comparison)**: status=PASS, elapsed=437.88s (Fused_AUROC=0.9658)
